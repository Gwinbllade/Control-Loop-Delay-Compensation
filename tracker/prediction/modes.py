"""Prediction modes pred_img and pred_ang: a state filter (filters/) in different spaces.

A prediction mode predictor = the space in which the target motion is estimated (mode)
× the state filter (tracker/prediction/filters). Each pair is registered in
PREDICTORS automatically under the name <mode>_<filter> (pred_img_kalman,
pred_ang_ab, ...) with meta mode, filter, title, tip -- so a new file in
filters/ immediately gives new items in main.py (--mode/--filter), the GUI and
experiments.py. A new mode -- a subclass of FilteredPredictor with the methods
_measure and _output and a call register_mode(...) in its module.

Time alignment. The frame is received at t_cap, but taken earlier by
CAMERA_DELAY_S; the camera angle ctx.theta is also taken at t_cap − CAMERA_DELAY_S.
So the measurement is fed to the filter with the moment t_meas = t_cap − CAMERA_DELAY_S,
and the prediction is made for t_cap + h, where h = ctx.horizon_s. Hence, with h = 0
the predictor compensates only the camera latency, and h -- the rest of the loop latency
from receiving the frame to the servo response. The pred_err_rms metric evaluates the prediction
in the same way: φ_pred(t_cap) is compared with φ_ref(t_cap + h).
"""

from typing import Optional

from .. import config
from ..geometry import absolute_angles, absolute_to_pixel, pan_scale
from ..models import Target
from .base import PREDICTORS, Predictor
from .filters import FILTERS
from .measure import HoldStage, TargetMeasure


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


class _Frame:
    """What the mode needs from FrameContext, with fallback values if there is no ctx."""

    __slots__ = ("size", "angles", "horizon", "cmd", "theta_at")

    def __init__(self, ctx):
        if ctx is None:
            self.size = (config.FRAME_WIDTH, config.FRAME_HEIGHT)
            self.angles, self.horizon, self.cmd, self.theta_at = None, 0.0, None, None
        else:
            self.size = ctx.frame_size or (config.FRAME_WIDTH, config.FRAME_HEIGHT)
            self.angles, self.horizon = ctx.angles, ctx.horizon_s or 0.0
            self.cmd, self.theta_at = ctx.cmd, ctx.theta_at
        if self.angles is None:
            # The camera orientation is unknown: assume it looks forward at the horizon.
            self.angles = (config.PAN_FORWARD_DEG, config.TILT_LEVEL_DEG)


class FilteredPredictor(Predictor):
    """Common logic of the prediction modes: filter, coasting, gating, limits.

    Constructor parameters (the rest are filter parameters, e.g. q=, r=, alpha=):
      max_missed     -- how many frames in a row without a detection to follow the target by
                        prediction (coast); after that the state is reset, None is returned;
      max_coast_s    -- the same, but in seconds (PRED_MAX_COAST_S): at a low frame
                        rate max_missed frames is too long to drive blindly;
      max_horizon_s  -- a horizon larger than this is clipped;
      max_shift_deg  -- |prediction − current estimate| per axis is no more than this, °;
      gate_deg       -- a measurement farther than this from the prediction restarts the filter;
      camera_delay_s -- how much earlier the frame was taken than t_cap (default CAMERA_DELAY_S);
      people         -- the measurement front end for a person/face (measure.TargetMeasure):
                        "auto" (for label person/face), "on", "off" (the box center, as before);
      hold           -- holding of a standing person (measure.HoldStage; None -- BOX_HOLD);
      sigma_tau      -- uncertainty of the capture moment for the front end, s (BOX_SIGMA_TAU_S);
      meas_r_rel     -- box edge noise of the front end, fraction of the size (None -- BOX_R_REL = 0.04).
    For a drone (label None) the front end and holding do not act -- behavior as before.

    After each update() the attributes for logging (frames.csv) are set:
    omega = (ω_p, ω_t), °/s and phi_pred = (φ_p, φ_t), ° on the servo scale
    (or None if there is no target).
    """

    MODE = None  # mode name in PREDICTORS (meta mode)
    FILTER = None  # filter name in FILTERS; set by the generated subclass
    event_listener = None  # callable(type, details) -- events into events.csv (start_run_logging)

    def __init__(self, max_missed=config.PRED_MAX_MISSED, max_horizon_s=config.PRED_MAX_HORIZON_S,
                 max_shift_deg=config.PRED_MAX_SHIFT_DEG, gate_deg=config.PRED_GATE_DEG,
                 camera_delay_s=None, max_coast_s=config.PRED_MAX_COAST_S, people="auto", hold=None,
                 sigma_tau=None, meas_r_rel=None, **filter_params):
        self.filter = FILTERS.create(self.FILTER, **filter_params)
        self.meas = TargetMeasure(people, sigma_tau=sigma_tau, r_rel=meas_r_rel)
        self.hold = HoldStage(hold)
        self._last_meas = None  # the last AimMeasurement (target size for holding)
        self.max_missed = max_missed
        self.max_coast_s = float(max_coast_s)
        self._t_det = None  # the last detection (for max_coast_s)
        self.max_horizon_s = max_horizon_s
        self.max_shift_deg = max_shift_deg
        self.gate_deg = gate_deg
        self.camera_delay_s = config.CAMERA_DELAY_S if camera_delay_s is None else camera_delay_s
        self._missed = 0
        self._track_id = None
        self.omega = None
        self.phi_pred = None

    # ---- what defines the mode ----

    def _measure(self, detection, fr, t_meas, rate):
        """Detection -> (z, r_scale): measurement in the filter space (z[i] = None -- none along the axis)."""
        raise NotImplementedError

    def _fill(self, z, fr):
        """The first measurement of a track without one axis: its value is the camera direction."""
        return z

    def _r_ref(self):
        """Base measurement variance of the filter, °² (the additional variance of the front end -- in its fractions)."""
        return getattr(self.filter, "r", None) or config.PRED_KALMAN_R

    @staticmethod
    def _theta_rate(fr, t_meas):
        """|θ̇| of the camera at the moment of capture, °/s (for the σ_τ·θ̇ noise of the front end)."""
        if fr.theta_at is None:
            return 0.0, 0.0
        a, b = fr.theta_at(t_meas - 0.03), fr.theta_at(t_meas + 0.03)
        if a is None or b is None:
            return 0.0, 0.0
        return abs(b[0] - a[0]) / 0.06, abs(b[1] - a[1]) / 0.06

    def _output(self, z_pred, velocity, fr, timestamp):
        """Prediction in the filter space -> (Target, phi_pred, omega)."""
        raise NotImplementedError

    def _limit(self, z_pred, fr):
        """Limiting the prediction by the bounds of the space (servo angles / frame)."""
        return z_pred

    # ---- common ----

    def update(self, detection, timestamp, ctx=None) -> Optional[Target]:
        fr = _Frame(ctx)
        t_meas = timestamp - self.camera_delay_s
        flt = self.filter

        if detection is None:
            if not flt.initialized:
                return self._none()
            self._missed += 1
            blind = None if self._t_det is None else timestamp - self._t_det
            if self._missed > self.max_missed or (blind is not None and blind > self.max_coast_s):
                self._event("pred_reset", f"target not found for {self._missed} frames in a row ({blind or 0:.2f} s)")
                self.reset()
                return self._none()
            flt.coast(t_meas)  # coasting: the state is propagated by the motion model
        else:
            if (detection.track_id is not None and self._track_id is not None
                    and detection.track_id != self._track_id and flt.initialized):
                self._event("pred_reset", f"track_id {self._track_id} -> {detection.track_id}")
                flt.reset()
            self._track_id = detection.track_id
            z, r_scale = self._measure(detection, fr, t_meas, self._theta_rate(fr, t_meas))
            if flt.initialized and self.gate_deg:
                zp = flt.predict(t_meas)
                jump = max((abs(z[i] - zp[i]) for i in (0, 1) if z[i] is not None), default=0.0)
                if jump > self.gate_deg:
                    self._event("pred_reset", f"gating: jump {jump:.1f}° > {self.gate_deg:g}°")
                    flt.reset()
            if not flt.initialized:
                z = self._fill(z, fr)
            flt.update(z, t_meas, r_scale)
            self._missed = 0
            self._t_det = timestamp

        h = _clamp(fr.horizon, 0.0, self.max_horizon_s)
        z_now = flt.position
        z_pred = flt.predict(timestamp + h)
        m = self.max_shift_deg
        z_pred = (z_now[0] + _clamp(z_pred[0] - z_now[0], -m, m),
                  z_now[1] + _clamp(z_pred[1] - z_now[1], -m, m))
        z_pred = self._limit(z_pred, fr)
        target, self.phi_pred, self.omega = self._output(z_pred, flt.velocity, fr, timestamp)
        m = self._last_meas
        if m is not None and m.people and fr.angles is not None:
            # A standing person: the camera does not jerk after the box jitter (measure.HoldStage).
            target = self.hold.apply_target(target, fr.angles, fr.cmd or fr.angles, m.size,
                                            self.omega, fr.size)
        return target

    def _none(self):
        self.omega = self.phi_pred = None
        return None

    def _event(self, type_, details):
        if self.event_listener is not None:
            self.event_listener(type_, details)

    def reset(self):
        self.filter.reset()
        self.hold.reset()
        self._last_meas = None
        self._missed = 0
        self._t_det = None
        self._track_id = None
        self.omega = self.phi_pred = None


class PredAngPredictor(FilteredPredictor):
    """pred_ang: a filter in absolute target angles φ = θ + (α, β).

    θ -- the measured camera angle at the moment of capture (ctx.theta; without
    feedback -- the commanded angles ctx.cmd). φ does not depend on the rotation of the camera
    itself, so the target velocity is estimated without an admixture of the camera motion.
    The prediction φ(t_cap + h) is converted back to pixels of THIS frame relative to θ
    (geometry.absolute_to_pixel) -- the controller aims at it unchanged.
    """

    MODE = "pred_ang"

    def _measure(self, detection, fr, t_meas, rate):
        m = self.meas.measure(detection, fr.angles, fr.size, t_meas, rate)
        self._last_meas = m
        # The noise of α on the servo scale grows as pan_scale(tilt) (near the zenith pan is "stretched").
        base = (pan_scale(fr.angles[1]) ** 2, 1.0)
        if not m.people:
            return m.phi, base
        r = self._r_ref()
        return m.phi, (base[0] + m.var[0] / r, base[1] + m.var[1] / r)

    def _fill(self, z, fr):
        return tuple(fr.angles[i] if z[i] is None else z[i] for i in (0, 1))

    def _limit(self, z_pred, fr):
        return (_clamp(z_pred[0], config.PAN_MIN, config.PAN_MAX),
                _clamp(z_pred[1], config.TILT_MIN, config.TILT_MAX))

    def _output(self, z_pred, velocity, fr, timestamp):
        u, v = absolute_to_pixel(z_pred, fr.angles, fr.size)
        tilt = fr.angles[1]
        vx = velocity[0] / (config.PAN_DIR * config.DEG_PER_PX_X * pan_scale(tilt))
        vy = velocity[1] / (config.TILT_DIR * config.DEG_PER_PX_Y)
        return Target(u, v, timestamp, vx, vy), tuple(z_pred), tuple(velocity)


class PredImgPredictor(FilteredPredictor):
    """pred_img: a filter in the coordinates of a frame point (naive approach).

    The offset of the box center from the frame center is filtered, converted to
    angular units by a linear factor: z = ((u − W/2)·DEG_PER_PX_X,
    (v − H/2)·DEG_PER_PX_Y). These are the same pixels in other units (so that
    the filter parameters are shared with pred_ang), without θ: the camera motion
    is perceived as target motion. The prediction is limited by the frame bounds.
    For logging phi_pred = θ + (α, β) of the predicted point, omega --
    the velocity in the frame on the servo scale (with the signs PAN_DIR/TILT_DIR and pan_scale).
    """

    MODE = "pred_img"

    def _measure(self, detection, fr, t_meas, rate):
        w, h = fr.size
        m = self.meas.measure(detection, fr.angles, fr.size, t_meas, rate)
        self._last_meas = m
        if not m.people:
            u, v = detection.center
            return ((u - w / 2) * config.DEG_PER_PX_X, (v - h / 2) * config.DEG_PER_PX_Y), None
        # Aim point of the front end -> pixels of this frame -> the same units as before.
        phi = tuple(fr.angles[i] if m.phi[i] is None else m.phi[i] for i in (0, 1))
        u, v = absolute_to_pixel(phi, fr.angles, fr.size)
        z = (None if m.phi[0] is None else (u - w / 2) * config.DEG_PER_PX_X,
             None if m.phi[1] is None else (v - h / 2) * config.DEG_PER_PX_Y)
        r = self._r_ref()
        ps2 = pan_scale(fr.angles[1]) ** 2
        return z, (1.0 + m.var[0] / ps2 / r, 1.0 + m.var[1] / r)

    def _fill(self, z, fr):
        return tuple(0.0 if z[i] is None else z[i] for i in (0, 1))

    def _limit(self, z_pred, fr):
        hx = fr.size[0] / 2 * config.DEG_PER_PX_X
        hy = fr.size[1] / 2 * config.DEG_PER_PX_Y
        return _clamp(z_pred[0], -hx, hx), _clamp(z_pred[1], -hy, hy)

    def _output(self, z_pred, velocity, fr, timestamp):
        w, h = fr.size
        u = w / 2 + z_pred[0] / config.DEG_PER_PX_X
        v = h / 2 + z_pred[1] / config.DEG_PER_PX_Y
        phi = absolute_angles(u, v, fr.angles, fr.size)
        omega = (config.PAN_DIR * velocity[0] * pan_scale(fr.angles[1]), config.TILT_DIR * velocity[1])
        target = Target(u, v, timestamp, velocity[0] / config.DEG_PER_PX_X, velocity[1] / config.DEG_PER_PX_Y)
        return target, phi, omega


# ---- Automatic registration of (mode, filter) pairs ----

MODES = {}  # mode -> (base class, name for the GUI, tooltip)


def _class_name(base, filter_name):
    stem = base.__name__[:-len("Predictor")] if base.__name__.endswith("Predictor") else base.__name__
    return stem + "".join(p.capitalize() for p in filter_name.split("_")) + "Predictor"


def register_mode(mode, base, title, tip):
    """Registers in PREDICTORS the mode mode with each filter from FILTERS: <mode>_<filter>."""
    MODES[mode] = (base, title, tip)
    order = sorted(FILTERS.names(), key=lambda n: FILTERS.meta(n).get("order", 100))
    for flt in order:
        name = f"{mode}_{flt}"
        if name in PREDICTORS:
            continue
        fmeta = FILTERS.meta(flt)
        doc = f"{title}, filter {fmeta['title']}."
        cls = type(_class_name(base, flt), (base,), {"FILTER": flt, "__doc__": doc,
                                                     "__module__": base.__module__})
        PREDICTORS.add(name, cls, mode=mode, filter=flt, title=f"{title}: {fmeta['title']}",
                       tip=f"{tip} Filter: {fmeta['tip']}")


register_mode("pred_img", PredImgPredictor, "Prediction in the frame",
              "Naive prediction in frame pixels: the camera motion is perceived as target motion.")
register_mode("pred_ang", PredAngPredictor, "Prediction in angles",
              "Prediction in absolute target angles φ = θ + (α, β), independent of the camera rotation.")
