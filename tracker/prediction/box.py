"""Box predictor box: a target partially in the frame or in close-up (primarily a person).

Why the camera "runs" after a person (seen in the live_* runs with yolox_person):
1. The box is clipped by the frame edge (a person closer than 2–3 m: the head or legs are outside the frame,
   in live runs the top was clipped in 50–100 % of frames, the bottom -- in 30–100 %). The center
   of such a box is the middle of the VISIBLE part, not of the person: the camera turns, the visible
   part shifts with it, and the center is again not in the center of the frame. Vertically this is
   a diverging process: aiming at the center of the visible part lowers the camera until the head
   leaves the top of the frame, then the box is clipped on both sides and jumps.
2. The neural network box "breathes" (arms, leaning) by 5–15 % of its size. For a person
   in close-up this is 3–10° -- a filter with velocity (kalman, taimm) sees in it a
   velocity of 20–60 °/s.
3. A detection is often missing (40–60 % of frames), there are few frames (≈ 7 fps on the CPU), and
   coasting by this false velocity (PRED_MAX_MISSED -- in frames, i.e.
   1.4 s at 7 fps) carries the camera 60–75° to the pan limit.

Method (in detail -- docs/BOX_PREDICTOR.md):
* Box edges, not the center. For each axis separately a Kalman filter with the state
  (c, ω, s) -- center, angular velocity, half-size of the target -- in absolute angles
  φ = θ + (α, β) (as in pred_ang: camera rotation is not target motion). Measurements --
  the angles of the edges: lo = c − s, hi = c + s.
* A clipped edge (closer than clip_margin to the frame edge) is not measured: the real
  edge is somewhere outside the frame. Then the center is determined by the opposite edge and the estimated size s,
  and s is no smaller than half the visible part and is remembered from the moments when the box
  was fully visible (and from the previous track -- size_memory_s). Both edges
  clipped (target larger than the frame) -- only the center is measured with the variance
  (s − s_vis)²/3 (uniform within the possible shift), the velocity decays.
* The vertical aim point is not the center but aim_frac of the height from the top of the target
  (for a person 0.3 -- chest/shoulders). If the bottom is clipped and the size is unknown, the point
  lies at aim_frac of the visible height from the top -- the fixed point of the loop then
  keeps the head ≈ 0.2 of the frame height below the top, not outside the frame. The shift from the target
  center is limited by aim_max_fov of the half field of view: in close-up the camera does not tilt up
  to the head so much that the rest of the body (and the detection) disappears.
* Edge noise R = (r0 + r_rel·2s)²: the larger the box, the less we trust it. An edge with
  an innovation > gate_sigma·σ is rejected (an arm, merging with a neighbor); if all edges
  are rejected for longer than reinit_s -- a new track (another object or a jump).
* Holding with hysteresis: an axis stands still while the aim point deviates from
  the commanded position by no more than e_out ∝ the target size (close-up -- a large
  zone, a distant person -- a small one), and starts moving only when it leaves it; the motion continues down to
  settle_frac·e_out; the holding is released immediately if the target really started moving
  (|ω| > release_omega and significant). The box jitter of a standing person does not move the camera.
* Without a detection -- the estimate is held for coast_s seconds (time, not frames), the velocity
  decays with vel_tau_s, i.e. the camera stands still rather than driving on a false velocity. After
  an abrupt lighting change (ctx.light_t, tracker/lighting.py) -- light_hold_s seconds:
  auto exposure adapts, and the person has not gone anywhere.
* Prediction over the horizon (ctx.horizon_s) -- only if the velocity is significant
  (|ω| > lead_sigma·σ_ω), and no more than lead_frac of the target half-size.

For logging: omega = (ω_p, ω_t), phi_pred = (φ_p, φ_t) of the predicted aim
point (before holding), diag -- clipped edges, holding, sizes.
"""

import math
from typing import Optional

import numpy as np

from .. import config
from ..geometry import absolute_angles, absolute_to_pixel, pan_scale
from ..models import Target
from .base import PREDICTORS, Predictor

PAN, TILT = 0, 1


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


class _BoxAxis:
    """Kalman filter of one axis: state (c, ω, s) -- center, velocity, half-size, °."""

    H_LO = np.array([1.0, 0.0, -1.0])
    H_HI = np.array([1.0, 0.0, 1.0])
    H_C = np.array([1.0, 0.0, 0.0])

    def __init__(self, q, size_q, v0, max_omega, vel_tau_s, gate_sigma):
        self.q, self.size_q, self.v0 = q, size_q, v0
        self.max_omega, self.vel_tau_s, self.gate_sigma = max_omega, vel_tau_s, gate_sigma
        self.x = None
        self.P = None
        self.t = None
        self.full_s = None  # half-size when the target was last fully visible

    @property
    def initialized(self):
        return self.x is not None

    @property
    def c(self):
        return self.x[0]

    @property
    def omega(self):
        return self.x[1]

    @property
    def s(self):
        return self.x[2]

    def init(self, m, t, sigma, s_prior=None):
        """Initial state from the measurement m (dict: lo, hi, clip_lo, clip_hi)."""
        lo, hi = m["lo"], m["hi"]
        s_vis = max((hi - lo) / 2, 1e-3)
        clipped = m["clip_lo"] or m["clip_hi"]
        s = max(s_vis, s_prior) if (clipped and s_prior) else s_vis
        se2 = sigma(s) ** 2
        var_s = se2 if not clipped else max((0.5 * s) ** 2, se2)
        P = np.diag([se2, self.v0 ** 2, var_s])
        if m["clip_lo"] and not m["clip_hi"]:
            c = hi - s  # only the upper edge is known: c = hi − s
            P[0, 0], P[0, 2] = se2 + var_s, -var_s
        elif m["clip_hi"] and not m["clip_lo"]:
            c = lo + s
            P[0, 0], P[0, 2] = se2 + var_s, var_s
        else:
            c = (lo + hi) / 2
            if clipped:  # both edges outside the frame: the center is somewhere within ±(s − s_vis)
                P[0, 0] = se2 + (s - s_vis) ** 2 / 3
        P[2, 0] = P[0, 2]
        self.x = np.array([c, 0.0, s])
        self.P = P
        self.t = t
        if not clipped:
            self.full_s = s

    def predict(self, t, decay=False):
        """Propagates the state to moment t; decay -- the velocity decays (no motion visible)."""
        dt = t - self.t
        if dt <= 0:
            return
        F = np.array([[1.0, dt, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        Q = np.zeros((3, 3))
        Q[0, 0] = self.q * dt ** 3 / 3
        Q[0, 1] = Q[1, 0] = self.q * dt ** 2 / 2
        Q[1, 1] = self.q * dt
        Q[2, 2] = (self.size_q * self.x[2]) ** 2 * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        if decay and self.vel_tau_s > 0:
            k = math.exp(-dt / self.vel_tau_s)
            self.x[1] *= k
            self.P[1, :] *= k
            self.P[:, 1] *= k
        self.t = t

    def _row(self, h, z, r):
        """Scalar update with outlier rejection. True -- the measurement is accepted."""
        y = z - h @ self.x
        Ph = self.P @ h
        S = h @ Ph + r
        if y * y > (self.gate_sigma ** 2) * S:
            return False
        K = Ph / S
        self.x = self.x + K * y
        self.P = self.P - np.outer(K, Ph)
        self.P = (self.P + self.P.T) / 2
        return True

    def update(self, m, sigma):
        """Update by the box edges. Returns (accepted, total) measurements."""
        lo, hi = m["lo"], m["hi"]
        s_vis = (hi - lo) / 2
        se2 = sigma(self.s) ** 2
        rows = []
        if not m["clip_lo"]:
            rows.append((self.H_LO, lo, se2))
        if not m["clip_hi"]:
            rows.append((self.H_HI, hi, se2))
        if not rows:
            # The target is wider than the frame: its center is within ±(s − s_vis) of the center of the visible part.
            rows.append((self.H_C, (lo + hi) / 2, se2 + max(self.s - s_vis, 0.0) ** 2 / 3))
        accepted = sum(self._row(h, z, r) for h, z, r in rows)
        self.x[1] = _clamp(self.x[1], -self.max_omega, self.max_omega)
        if m["clip_lo"] or m["clip_hi"]:
            # The target is no smaller than its visible part.
            self.x[2] = max(self.x[2], s_vis)
        elif accepted == len(rows):
            self.full_s = self.x[2]
        self.x[2] = max(self.x[2], 1e-3)
        return accepted, len(rows)


@PREDICTORS.register(
    "box", mode="pred_ang", filter="box",
    title="Box with clipped edges + holding (person)",
    tip="For a person partially in the frame or in close-up: a Kalman filter of the box edges in absolute angles, "
        "edges clipped by the frame edge are not used, the target size is remembered, aiming at the chest "
        "(aim_frac), the camera stands still while the aim point is within a part of the box (hysteresis), without "
        "a detection -- it stands still rather than driving on the velocity.")
class BoxAwarePredictor(Predictor):
    """Box predictor (default parameters -- the BOX_* group in config.py).

    clip_margin   -- fraction of the frame: a box edge closer to the frame edge is considered clipped;
    aim_frac      -- vertical aim point, fraction of the target height from the top; None --
                     BOX_AIM_FRAC_PERSON for label="person", otherwise BOX_AIM_FRAC;
    aim_max_fov   -- shift of the aim point from the target center ≤ this fraction of the half vertical field of view;
    q             -- center acceleration noise, °²/s³ (--filter-q);
    size_q        -- relative rate of size change, 1/√s;
    r0, r_rel     -- edge std: r0 + r_rel·size, ° (--filter-r sets r0² -- as a variance);
    v0            -- std of the initial velocity, °/s;
    gate_sigma    -- edge rejection threshold, σ;
    reinit_s      -- after this many seconds of rejecting all edges the track starts over;
    coast_s       -- hold the estimate without a detection, s;
    light_hold_s  -- the same during LIGHT_HOLD_S after an abrupt lighting change (ctx.light_t), s;
    vel_tau_s     -- velocity decay time constant without motion information, s;
    size_memory_s -- for how many seconds the size of the old track is the prior for a new one;
    max_omega     -- velocity limit, °/s;
    lead_frac, lead_sigma -- limits of the prediction over the horizon;
    sigma_tau     -- uncertainty of the capture moment, s: measurement noise += (σ_τ·θ̇)² (BOX_SIGMA_TAU_S);
    hold, hold_frac, hold_min_deg, hold_max_fov, settle_frac, release_omega -- holding (see config);
    max_horizon_s -- the largest horizon; camera_delay_s -- frame latency (CAMERA_DELAY_S).
    """

    event_listener = None  # callable(type, details) -- events into events.csv

    def __init__(self, clip_margin=config.BOX_CLIP_MARGIN, aim_frac=None, aim_max_fov=config.BOX_AIM_MAX_FOV,
                 q=config.BOX_Q,
                 size_q=config.BOX_SIZE_Q, r0=config.BOX_R0_DEG, r_rel=config.BOX_R_REL, r=None,
                 v0=config.BOX_V0, gate_sigma=config.BOX_GATE_SIGMA, reinit_s=config.BOX_REINIT_S,
                 coast_s=config.BOX_COAST_S, vel_tau_s=config.BOX_VEL_TAU_S,
                 size_memory_s=config.BOX_SIZE_MEMORY_S, max_omega=config.BOX_MAX_OMEGA,
                 lead_frac=config.BOX_LEAD_FRAC, lead_sigma=config.BOX_LEAD_SIGMA,
                 hold=config.BOX_HOLD, hold_frac=config.BOX_HOLD_FRAC, hold_min_deg=config.BOX_HOLD_MIN_DEG,
                 hold_max_fov=config.BOX_HOLD_MAX_FOV, settle_frac=config.BOX_SETTLE_FRAC,
                 release_omega=config.BOX_RELEASE_OMEGA, light_hold_s=config.LIGHT_HOLD_S,
                 sigma_tau=config.BOX_SIGMA_TAU_S, max_horizon_s=config.PRED_MAX_HORIZON_S, camera_delay_s=None):
        self.clip_margin = float(clip_margin)
        self.aim_frac = None if aim_frac is None else float(aim_frac)
        self.aim_max_fov = float(aim_max_fov)
        self.r0 = math.sqrt(float(r)) if r is not None else float(r0)
        self.r_rel = float(r_rel)
        self.reinit_s = float(reinit_s)
        self.coast_s = float(coast_s)
        self.size_memory_s = float(size_memory_s)
        self.lead_frac, self.lead_sigma = float(lead_frac), float(lead_sigma)
        self.hold = bool(hold) if not isinstance(hold, str) else hold.lower() in ("1", "true", "yes")
        self.hold_frac, self.hold_min_deg = float(hold_frac), float(hold_min_deg)
        self.hold_max_fov, self.settle_frac = float(hold_max_fov), float(settle_frac)
        self.release_omega = float(release_omega)
        self.light_hold_s = float(light_hold_s)
        self.sigma_tau = float(sigma_tau)
        self._rate = (0.0, 0.0)  # camera velocity θ̇ at the moment of capture, °/s
        self.max_horizon_s = float(max_horizon_s)
        self.camera_delay_s = config.CAMERA_DELAY_S if camera_delay_s is None else float(camera_delay_s)
        self._axis_args = (float(q), float(size_q), float(v0), float(max_omega), float(vel_tau_s),
                           float(gate_sigma))
        self._axes = None
        self._size_prior = [None, None]  # (s, t) -- half-size of the previous track
        self._moving = [False, False]
        self._track_id = None
        self._t_det = None  # the last detection
        self._t_ok = None  # the last accepted measurement
        self._label = None
        self.omega = None
        self.phi_pred = None
        self.diag = {}
        self.reset()

    # ---- helpers ----

    def _event(self, type_, details):
        if self.event_listener is not None:
            self.event_listener(type_, details)

    def _sigma(self, axis, tilt):
        """Box edge std as a function of the half-size s (on the axis servo scale).

        r0 + r_rel·size -- the "breathing" of the detector box; σ_τ·θ̇ -- the error of aligning the frame
        to the camera angle while the camera turns (BOX_SIGMA_TAU_S).
        """
        k = abs(pan_scale(tilt)) if axis == PAN else 1.0
        motion = self.sigma_tau * self._rate[axis]
        return lambda s: math.hypot(self.r0 * k + self.r_rel * 2 * s, motion)

    def _measure(self, det, size, theta):
        """Detection -> for each axis dict(lo, hi, clip_lo, clip_hi) in servo angles."""
        w, h = size
        mx, my = self.clip_margin * w, self.clip_margin * h
        x1, x2, y1, y2 = det.x, det.x + det.w, det.y, det.y + det.h
        cx, cy = w / 2, h / 2
        out = []
        for axis, (a, b, ca, cb) in ((PAN, (x1, x2, x1 <= mx, x2 >= w - mx)),
                                     (TILT, (y1, y2, y1 <= my, y2 >= h - my))):
            pa = absolute_angles(a if axis == PAN else cx, cy if axis == PAN else a, theta, size)[axis]
            pb = absolute_angles(b if axis == PAN else cx, cy if axis == PAN else b, theta, size)[axis]
            if pa <= pb:
                out.append({"lo": pa, "hi": pb, "clip_lo": ca, "clip_hi": cb})
            else:
                out.append({"lo": pb, "hi": pa, "clip_lo": cb, "clip_hi": ca})
        return out

    def _init_axes(self, meas, t, tilt, now):
        self._axes = [_BoxAxis(*self._axis_args) for _ in (PAN, TILT)]
        for axis, m in enumerate(meas):
            prior = self._size_prior[axis]
            s_prior = prior[0] if prior and now - prior[1] <= self.size_memory_s else None
            self._axes[axis].init(m, t, self._sigma(axis, tilt), s_prior)
        self._moving = [False, False]
        self._t_ok = now

    def _forget(self, now):
        """Resets the track, but remembers the target size for the next one."""
        if self._axes is not None:
            for axis, ax in enumerate(self._axes):
                s = ax.full_s if ax.full_s is not None else ax.s
                self._size_prior[axis] = (s, now)
        self._axes = None
        self._moving = [False, False]
        self._track_id = None
        self._t_det = self._t_ok = None
        self._clip = [False, False, False, False]
        self.omega = self.phi_pred = None

    def _aim_frac(self):
        if self.aim_frac is not None:
            return self.aim_frac
        return config.BOX_AIM_FRAC_PERSON if self._label == "person" else config.BOX_AIM_FRAC

    # ---- Predictor interface ----

    def update(self, detection, timestamp, ctx=None) -> Optional[Target]:
        size = (config.FRAME_WIDTH, config.FRAME_HEIGHT)
        theta = cmd = None
        horizon = 0.0
        if ctx is not None:
            size = ctx.frame_size or size
            theta, cmd, horizon = ctx.angles, ctx.cmd, ctx.horizon_s or 0.0
        if theta is None:
            theta = (config.PAN_FORWARD_DEG, config.TILT_LEVEL_DEG)
        t_meas = timestamp - self.camera_delay_s
        self._rate = (0.0, 0.0)
        theta_at = getattr(ctx, "theta_at", None) if ctx is not None else None
        if theta_at is not None and self.sigma_tau > 0:
            a, b = theta_at(t_meas - 0.03), theta_at(t_meas + 0.03)
            if a is not None and b is not None:
                self._rate = (abs(b[0] - a[0]) / 0.06, abs(b[1] - a[1]) / 0.06)

        if detection is None:
            if self._axes is None:
                return self._none()
            # After an abrupt lighting change the camera adapts the exposure, and the detector
            # temporarily does not see the person -- hold the estimate longer (the camera stands still).
            limit = self.coast_s
            if ctx is not None and ctx.light_recent(timestamp, self.light_hold_s):
                limit = max(limit, self.light_hold_s)
            if timestamp - self._t_det > limit:
                self._event("pred_reset", f"target not found for {timestamp - self._t_det:.2f} s")
                self._forget(timestamp)
                return self._none()
            for ax in self._axes:
                ax.predict(t_meas, decay=True)
        else:
            self._label = detection.label
            if (detection.track_id is not None and self._track_id is not None
                    and detection.track_id != self._track_id and self._axes is not None):
                self._event("track_reinit", f"track_id {self._track_id} -> {detection.track_id}")
                self._forget(timestamp)
            self._track_id = detection.track_id
            meas = self._measure(detection, size, theta)
            # Clipped edges of the last detection -- they also act on frames without it (coasting).
            self._clip = [meas[PAN]["clip_lo"], meas[PAN]["clip_hi"], meas[TILT]["clip_lo"], meas[TILT]["clip_hi"]]
            if self._axes is None:
                self._init_axes(meas, t_meas, theta[1], timestamp)
            else:
                accepted = 0
                for axis, (ax, m) in enumerate(zip(self._axes, meas)):
                    ax.predict(t_meas, decay=m["clip_lo"] and m["clip_hi"])
                    accepted += ax.update(m, self._sigma(axis, theta[1]))[0]
                if accepted:
                    self._t_ok = timestamp
                elif timestamp - self._t_ok > self.reinit_s:
                    self._event("track_reinit", f"all box edges outside the gate for {timestamp - self._t_ok:.2f} s")
                    self._forget(timestamp)
                    self._init_axes(meas, t_meas, theta[1], timestamp)
                    self._track_id = detection.track_id
            self._t_det = timestamp

        return self._output(timestamp, theta, cmd, size, horizon, self._clip)

    def _output(self, timestamp, theta, cmd, size, horizon, clip):
        h = _clamp(horizon, 0.0, self.max_horizon_s)
        f = self._aim_frac()
        sign_t = 1.0 if config.TILT_DIR > 0 else -1.0
        ref = cmd if cmd is not None else theta
        half_fov = ((size[0] / 2) * config.DEG_PER_PX_X * abs(pan_scale(theta[1])),
                    (size[1] / 2) * config.DEG_PER_PX_Y)
        limits = ((config.PAN_MIN, config.PAN_MAX), (config.TILT_MIN, config.TILT_MAX))
        pred, out, e_outs = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
        for axis, ax in enumerate(self._axes):
            # The target is larger than the frame along this axis (both edges clipped): where exactly the chest is, is not visible,
            # and the shift of the aim point from the center would push the camera step by step (a "ratchet").
            # Then aim at the center estimate -- the axis stands still until one edge appears.
            covered = clip[2 * axis] and clip[2 * axis + 1]
            shift = 0.0
            if axis == TILT and not covered:
                lim = self.aim_max_fov * half_fov[TILT]
                shift = _clamp(sign_t * (2 * f - 1) * ax.s, -lim, lim)
            aim = ax.c + shift
            # Velocity in the prediction -- only a significant one, and the shift is no more than a fraction of the target size.
            significant = abs(ax.omega) > self.lead_sigma * math.sqrt(max(ax.P[1, 1], 0.0))
            w = ax.omega if significant else 0.0
            m = self.lead_frac * ax.s
            p = _clamp(aim + _clamp(w * h, -m, m), *limits[axis])
            pred[axis] = p
            # Holding with hysteresis: the axis starts moving when the aim point goes beyond e_out from
            # the commanded position, and stops when it comes within settle_frac·e_out.
            e_out = _clamp(self.hold_frac * ax.s, self.hold_min_deg, self.hold_max_fov * half_fov[axis])
            e_outs[axis] = e_out
            err = p - ref[axis]
            if not self.hold:
                self._moving[axis] = True
            elif self._moving[axis]:
                if abs(err) < self.settle_frac * e_out:
                    self._moving[axis] = False
            elif abs(err) > e_out or (significant and abs(ax.omega) > self.release_omega
                                      and abs(err) > self.settle_frac * e_out):
                # Left the zone or really started moving (the person walked away) -- the axis moves.
                self._moving[axis] = True
            # Standing still -- the point is in the center of the frame (the controller does not move the axis).
            out[axis] = p if self._moving[axis] else theta[axis]
        self.phi_pred = (pred[0], pred[1])
        self.omega = (self._axes[PAN].omega, self._axes[TILT].omega)
        self.diag = {"clip": clip, "moving": tuple(self._moving), "s": (self._axes[PAN].s, self._axes[TILT].s),
                     "e_out": tuple(e_outs), "aim_frac": f}
        u, v = absolute_to_pixel(out, theta, size)
        vx = self.omega[0] / (config.PAN_DIR * config.DEG_PER_PX_X * pan_scale(theta[1]))
        vy = self.omega[1] / (config.TILT_DIR * config.DEG_PER_PX_Y)
        return Target(u, v, timestamp, vx, vy)

    def _none(self):
        self.omega = self.phi_pred = None
        return None

    def reset(self):
        self._axes = None
        self._size_prior = [None, None]
        self._moving = [False, False]
        self._track_id = None
        self._t_det = self._t_ok = None
        self._clip = [False, False, False, False]
        self.omega = self.phi_pred = None
