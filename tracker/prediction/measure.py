"""Measurement front end for a person and a face: detector box -> target angle and its variance.

The latency compensation methods (pred_img/pred_ang × EMA/α-β/Kalman, TA-IMM-FF) are designed for
a point target: the measurement is the box center, the noise is constant. This holds for a drone, but for a person and
a face at close range it does not (live runs, docs/BOX_PREDICTOR.md, docs/REAL_CAMERA.md):
  * the box is clipped by the frame edge -- the box center is the middle of the VISIBLE part and moves with the camera;
  * the box "breathes" by 5–15 % of its size -- the larger the target, the larger the center noise;
  * while the camera turns, the inaccurate alignment of the frame to the camera angle (camera latency,
    exposure) gives an angle error σ_τ·θ̇;
  * a standing person is not a still point: the filter takes the box jitter for motion.
Without taking this into account, a filter with velocity sees a velocity of 20–65 °/s in the box noise, and
the latency compensation makes the camera oscillate (on the replay of live runs Kalman -- 2000 °/min).

Here MEASUREMENT (this module) and PREDICTION (the filters and TA-IMM-FF) are separated: the latency
compensation method receives not the raw box center, but
  phi -- the angle of the aim point in absolute angles (along an axis it may be None -- both edges
         are clipped, the target is larger than the frame, there is no information about the position);
  var -- an additional measurement variance per axis, °²: (r0 + r_rel·size)² --
         the box "breathing", plus the error of reconstructing the center from one edge and the known
         size, plus (σ_τ·θ̇)²;
and, optionally, holding (HoldStage) at the output: the camera stands still while a standing person stays
within a part of their box. This way the same latency compensation methods work both on a drone
(front end disabled -- behavior as before) and on a person and a face; comparisons of
the modes (reactive / pred_img / pred_ang / taimm) on people differ only in the prediction.

The box processing is the same as in the box predictor (tracker/prediction/box.py), but without
its own motion model: the target size is tracked separately (EMA in log over the frames where both edges
are visible), and the aim point along an axis with one clipped edge is the visible edge ∓ the size.
"""

import math
from dataclasses import dataclass, replace
from typing import Optional, Tuple

from .. import config
from ..geometry import absolute_angles, pan_scale

PAN, TILT = 0, 1
PEOPLE_LABELS = ("person", "face")


def is_people(detection) -> bool:
    return detection is not None and detection.label in PEOPLE_LABELS


@dataclass
class AimMeasurement:
    """Measurement of the aim point in absolute servo angles."""

    phi: Tuple[Optional[float], Optional[float]]  # angle per axis; None -- no information along the axis
    var: Tuple[float, float]  # additional measurement variance, °²
    size: Tuple[float, float]  # estimated half-size of the target per axis, °
    clip: Tuple[bool, bool, bool, bool]  # pan lo/hi, tilt lo/hi clipped by the frame edge
    people: bool  # front end for a person/face (False -- a point target, as before)

    @property
    def complete(self):
        return self.phi[0] is not None and self.phi[1] is not None


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class TargetMeasure:
    """Box -> AimMeasurement. One instance per predictor (remembers the target size).

    mode       -- "auto": the front end for label person/face, for the rest -- the box center without
                  additional noise (as before); "on" -- for all; "off" -- for none;
    aim_frac   -- vertical aim point, fraction of the height from the top (None: 0.3 for
                  person, 0.5 for face and others -- BOX_AIM_FRAC_PERSON / BOX_AIM_FRAC);
    sigma_tau  -- uncertainty of the capture moment, s (None -- BOX_SIGMA_TAU_S; 0 -- do not add,
                  if the predictor accounts for it itself, like TA-IMM-FF).
    The rest -- as in the box predictor (BOX_*).
    """

    def __init__(self, mode="auto", clip_margin=None, aim_frac=None, aim_max_fov=None, r0=None,
                 r_rel=None, sigma_tau=None, size_alpha=0.2, size_memory_s=None):
        if mode not in ("auto", "on", "off"):
            raise ValueError("people must be auto | on | off")
        self.mode = mode
        self.clip_margin = config.BOX_CLIP_MARGIN if clip_margin is None else float(clip_margin)
        self.aim_frac = None if aim_frac is None else float(aim_frac)
        self.aim_max_fov = config.BOX_AIM_MAX_FOV if aim_max_fov is None else float(aim_max_fov)
        self.r0 = config.BOX_R0_DEG if r0 is None else float(r0)
        self.r_rel = config.BOX_R_REL if r_rel is None else float(r_rel)
        self.sigma_tau = config.BOX_SIGMA_TAU_S if sigma_tau is None else float(sigma_tau)
        self.size_alpha = float(size_alpha)
        self.size_memory_s = config.BOX_SIZE_MEMORY_S if size_memory_s is None else float(size_memory_s)
        self._size = [None, None]  # (half-size, °; moment) from frames where both edges are visible

    def reset(self):
        """New track: the size is remembered (size_memory_s) -- it is the same person."""

    def active(self, detection):
        if self.mode == "off" or detection is None:
            return False
        return self.mode == "on" or is_people(detection)

    def aim_frac_for(self, detection):
        if self.aim_frac is not None:
            return self.aim_frac
        return config.BOX_AIM_FRAC_PERSON if detection.label == "person" else config.BOX_AIM_FRAC

    def measure(self, detection, theta, frame_size, t, theta_rate=(0.0, 0.0)) -> AimMeasurement:
        """Detection, camera angle at the moment of capture θ, frame size, moment t -> AimMeasurement."""
        w, h = frame_size
        if not self.active(detection):
            u, v = detection.center
            phi = absolute_angles(u, v, theta, frame_size)
            return AimMeasurement((phi[0], phi[1]), (0.0, 0.0), (0.0, 0.0), (False,) * 4, False)

        mx, my = self.clip_margin * w, self.clip_margin * h
        x1, x2, y1, y2 = detection.x, detection.x + detection.w, detection.y, detection.y + detection.h
        cx, cy = w / 2, h / 2
        sign_t = 1.0 if config.TILT_DIR > 0 else -1.0
        half_vfov = (h / 2) * config.DEG_PER_PX_Y
        kp = abs(pan_scale(theta[1]))
        phis, vars_, sizes, clips = [None, None], [0.0, 0.0], [0.0, 0.0], []
        for axis, (a, b, ca, cb) in ((PAN, (x1, x2, x1 <= mx, x2 >= w - mx)),
                                     (TILT, (y1, y2, y1 <= my, y2 >= h - my))):
            pa = absolute_angles(a if axis == PAN else cx, cy if axis == PAN else a, theta, frame_size)[axis]
            pb = absolute_angles(b if axis == PAN else cx, cy if axis == PAN else b, theta, frame_size)[axis]
            # For tilt the "top" of the box is y1 (pa); for pan the order does not matter.
            lo, hi, clo, chi = (pa, pb, ca, cb) if pa <= pb else (pb, pa, cb, ca)
            clips += [clo, chi]
            s_vis = (hi - lo) / 2
            mem = self._size[axis]
            fresh = mem is not None and t - mem[1] <= self.size_memory_s
            if not clo and not chi:
                s = s_vis
                s_mem = s_vis if not fresh else math.exp(
                    (1 - self.size_alpha) * math.log(max(mem[0], 1e-3)) + self.size_alpha * math.log(max(s_vis, 1e-3)))
                self._size[axis] = (s_mem, t)
                var_s = 0.0
            else:
                s = max(s_vis, mem[0]) if fresh else s_vis
                var_s = (0.3 * s) ** 2 if fresh else (0.5 * s) ** 2
            sizes[axis] = s
            sig_edge = self.r0 * (kp if axis == PAN else 1.0) + self.r_rel * 2 * s
            if clo and chi:
                continue  # the target is larger than the frame along this axis -- the position is not visible
            if clo:
                c, var = hi - s, sig_edge ** 2 + var_s
            elif chi:
                c, var = lo + s, sig_edge ** 2 + var_s
            else:
                c, var = (lo + hi) / 2, sig_edge ** 2 / 2
            if axis == TILT:
                # Aim point -- aim_frac of the height from the top (a person's chest, the face center).
                f = self.aim_frac_for(detection)
                lim = self.aim_max_fov * half_vfov
                c += _clamp(sign_t * (2 * f - 1) * s, -lim, lim)
            var += (self.sigma_tau * theta_rate[axis]) ** 2
            phis[axis], vars_[axis] = c, var
        return AimMeasurement((phis[0], phis[1]), (vars_[0], vars_[1]), (sizes[0], sizes[1]),
                              tuple(clips), True)


class HoldStage:
    """Holding with hysteresis at the predictor output (for a standing person).

    Per axis: the axis stands still while |aim point − commanded position| ≤ e_out =
    clamp(hold_frac·half-size, hold_min_deg, hold_max_fov·half field of view); it starts moving when
    it goes beyond e_out or the target really moves (|ω| > release_omega); the motion -- down to
    settle_frac·e_out. The same parameters as in the box predictor (BOX_HOLD_*).
    apply() returns (aim point per axis, which axes are moving).
    """

    def __init__(self, enabled=None, hold_frac=None, hold_min_deg=None, hold_max_fov=None,
                 settle_frac=None, release_omega=None):
        self.enabled = config.BOX_HOLD if enabled is None else _flag(enabled)
        self.hold_frac = config.BOX_HOLD_FRAC if hold_frac is None else float(hold_frac)
        self.hold_min_deg = config.BOX_HOLD_MIN_DEG if hold_min_deg is None else float(hold_min_deg)
        self.hold_max_fov = config.BOX_HOLD_MAX_FOV if hold_max_fov is None else float(hold_max_fov)
        self.settle_frac = config.BOX_SETTLE_FRAC if settle_frac is None else float(settle_frac)
        self.release_omega = config.BOX_RELEASE_OMEGA if release_omega is None else float(release_omega)
        self.moving = [False, False]

    def reset(self):
        self.moving = [False, False]

    def apply(self, phi, theta, ref, size, omega, frame_size):
        """phi -- aim point, theta -- camera angle of the frame, ref -- commanded position (cmd or θ),
        size -- half-size of the target, omega -- estimate of the target velocity (or None) per axis.
        Returns (output per axis: phi or θ -- "stand still", moving axes)."""
        if not self.enabled:
            self.moving = [True, True]
            return tuple(phi), (True, True)
        w, h = frame_size
        half = ((w / 2) * config.DEG_PER_PX_X * abs(pan_scale(theta[1])), (h / 2) * config.DEG_PER_PX_Y)
        out = []
        for axis in (PAN, TILT):
            e_out = _clamp(self.hold_frac * size[axis], self.hold_min_deg, self.hold_max_fov * half[axis])
            err = phi[axis] - ref[axis]
            fast = omega is not None and abs(omega[axis]) > self.release_omega
            if self.moving[axis]:
                if abs(err) < self.settle_frac * e_out and not fast:
                    self.moving[axis] = False
            elif abs(err) > e_out or (fast and abs(err) > self.settle_frac * e_out):
                self.moving[axis] = True
            out.append(phi[axis] if self.moving[axis] else theta[axis])
        return tuple(out), tuple(self.moving)


    def apply_target(self, target, theta, ref, size, omega, frame_size):
        """Holding for a ready Target (pixels of this frame relative to theta): a standing axis
        gets the frame center (the controller does not move it) and no velocity feedforward."""
        if target is None or not self.enabled:
            return target
        phi = absolute_angles(target.x, target.y, theta, frame_size)
        _, moving = self.apply(phi, theta, ref, size, omega, frame_size)
        if all(moving):
            return target
        w, h = frame_size
        return replace(target,
                       x=target.x if moving[0] else w / 2, y=target.y if moving[1] else h / 2,
                       vx=target.vx if moving[0] else 0.0, vy=target.vy if moving[1] else 0.0,
                       omega_p=target.omega_p if moving[0] else None,
                       omega_t=target.omega_t if moving[1] else None)


def _flag(v):
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)
