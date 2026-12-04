"""TA-IMM-FF: a time-aligned IMM predictor with self-calibration of delays and velocity feedforward.

Idea (in detail -- docs/LATENCY_COMPENSATION.md, section 4):

1. Absolute target angle. φ = θ(t_cap − τ̂_cam) + (α, β): the camera angle at the moment
   of capture plus the target offset in the frame. φ does not depend on the rotation of the camera
   itself, so the target velocity estimate does not "see" the rig's own motion.
2. Time alignment of the measurement (re-timing). φ belongs to the moment
   t_s = t_cap − τ̂_cam, not t_cap: the filter lives on the event time scale, the step between
   measurements is uneven, the discretization is exact (Van Loan).
3. Self-calibration of delays. τ̂_cam -- from the smoothness condition of φ (delays.CameraDelayEstimator),
   L̂ -- the actuator lag "command -> measured angle" (delays.ActuatorLagEstimator).
4. Adaptive horizon. The prediction is built for the moment when the command
   computed now (t_now) will be executed by the actuator: t* = t_now + L̂
   (without feedforward -- plus 1/K of the controller). The total extrapolation
   H = t* − t_s = τ̂_cam + τ_processing + L̂ is computed on every frame.
5. IMM (CV + Singer) -- adaptation to maneuvers: on straight segments
   CV dominates (small prediction variance), at reversals -- the Singer model.
6. Feedforward by the target angular velocity ω̂(t*): the controller
   adds it to the turning speed (Target.omega_p/t, ff_gain), so the steady
   lag of the proportional controller ω/K vanishes, and the horizon does not have to
   cover it.
7. Coasting: without a detection the filter only predicts, the camera moves
   by the prediction no longer than coast_s and no farther than the lead limit from the place where the target was
   last seen (coast_clamp); then -- a reset.

The target is returned in pixels of THIS frame relative to ctx.theta: the controller,
having added the offset in the frame to the measured angle, gets exactly the prediction φ*.
For logging: omega = ω̂(t*), phi_pred = φ̂(t_cap + ctx.horizon_s), diag -- diagnostics.
"""

import numpy as np

from ... import clock, config
from ...geometry import pan_scale, pixel_to_angles
from ...models import Target
from ..base import PREDICTORS, Predictor
from ..measure import HoldStage, TargetMeasure
from .delays import ActuatorLagEstimator, CameraDelayEstimator, ThetaBuffer
from .imm import AxisImm
from .kinematics import cv_model, singer_model

ALIGN_MODES = ("online", "fixed", "none")


@PREDICTORS.register(
    "taimm", mode="pred_ang", filter="taimm",
    title="TA-IMM-FF: time-aligned IMM + feedforward",
    tip="Prediction in absolute angles φ = θ + (α, β): the measurement is tied to the moment of capture, "
        "the camera and actuator delays are estimated online, the horizon is adaptive, IMM (CV + Singer) for "
        "maneuvers, feedforward by the target velocity into the controller, coasting through gaps.")
class TaimmPredictor(Predictor):
    """TA-IMM-FF predictor (default parameters -- the TAIMM_* group in config.py).

    ff        -- feedforward by the target velocity (Target.omega_*, ff_gain);
    ff_gain   -- feedforward gain (1 -- full compensation of the ω/K lag);
    align     -- "online" (τ_cam is estimated), "fixed" (τ_cam = cam_delay),
                 "none" (the measurement is considered to belong to t_cap, θ = ctx.theta);
    horizon   -- None: adaptive horizon t* = t_now + L̂ (+1/K without ff);
                 a number: a fixed horizon from t_cap, s;
    lag       -- "online" (L is estimated) or "fixed" (L = act_lag);
    imm       -- True: CV + Singer; False: CV only (a regular Kalman filter);
    coast_s   -- how many seconds to coast the target after the last detection;
    q_cv      -- acceleration noise intensity of the CV model, °²/s³;
    sigma_m, tau_m -- std (°/s²) and time constant (s) of the Singer model maneuver;
    r         -- angle measurement variance, °²;
    cam_delay, act_lag -- prior τ_cam and L, s (None -- from config);
    gate_deg  -- innovation after which the track restarts (a new target), °;
    max_omega -- limit of the angular velocity estimate, °/s;
    sigma_tau -- std of the time alignment error of the measurement, s (R + (σ_τ·θ̇)²);
    sigma_tau0 -- the same before the online τ_cam estimate converges (align=online), s;
    lead_fov  -- the largest lead of the prediction relative to the current estimate, fraction of the half field of view;
    coast_clamp -- during coasting the prediction is no farther than the lead limit from the last measured φ,
                 no feedforward along the limited axis (breakaways at C1 reversals, 02.12.2026);
    cam_min_frames -- weighted frames before the first update of the online τ_cam estimate (TAIMM_CAM_MIN_FRAMES);
    align_interval -- interval alignment: R += (½ range of θ on t_cap − τ̂ ± δ)², δ = √(σ_τ² + spread of τ̂²)
                 (False -- R += (σ_τ·θ̇)², as before 03.12.2026; TAIMM_ALIGN_INTERVAL);
    cam_memory -- memory of the online τ_cam estimate criterion, s (TAIMM_CAM_MEMORY_S);
    spread_gain -- update rate of the τ̂ spread (TAIMM_SPREAD_GAIN);
    reinit_max_sd -- the velocity of a new track -- only along an axis where the std of the alignment error of both outliers
                 is not larger, °; otherwise 0 (TAIMM_REINIT_MAX_SD; None -- no check, as on 02.12.2026);
    ff_lo, ff_hi -- feedforward scheduled by the estimated target velocity, per axis: no feedforward below
                 |ω̂| = ff_lo, full above ff_hi, linear in between, °/s (the horizon covers the rest of ω/K);
                 ff_hi = None -- full feedforward at any velocity, as before 04.12.2026 (TAIMM_FF_LO, TAIMM_FF_HI);
    q         -- synonym of q_cv (--filter-q in main.py); r comes from --filter-r;
    people    -- the measurement front end for a person/face (tracker/prediction/measure.py):
                 "auto" (label person/face), "on", "off"; the aim point taking into account
                 clipped edges and size, box noise ∝ its size, an axis without information is not
                 updated, the online τ_cam estimate -- only from unclipped boxes;
    hold      -- holding of a standing person (measure.HoldStage; None -- BOX_HOLD);
    meas_r_rel -- box edge noise of the front end, fraction of the size (None -- BOX_R_REL).
    For a drone (label None) the front end and holding do not act.
    """

    event_listener = None

    def __init__(self, ff=config.TAIMM_FF, ff_gain=config.TAIMM_FF_GAIN, align=config.TAIMM_ALIGN,
                 horizon=None, lag=config.TAIMM_LAG, imm=config.TAIMM_IMM,
                 coast_s=config.TAIMM_COAST_S, q_cv=config.TAIMM_Q_CV, sigma_m=config.TAIMM_SIGMA_M,
                 tau_m=config.TAIMM_TAU_M, r=config.TAIMM_R, cam_delay=None, act_lag=None,
                 gate_deg=config.TAIMM_GATE_DEG, max_omega=config.TAIMM_MAX_OMEGA,
                 rate_cv_to_m=config.TAIMM_RATE_CV_TO_M, rate_m_to_cv=config.TAIMM_RATE_M_TO_CV,
                 sigma_tau=config.TAIMM_SIGMA_TAU_S,
                 sigma_tau0=config.TAIMM_SIGMA_TAU0_S, lead_fov=config.TAIMM_LEAD_FOV,
                 coast_clamp=config.TAIMM_COAST_CLAMP, cam_min_frames=config.TAIMM_CAM_MIN_FRAMES,
                 align_interval=config.TAIMM_ALIGN_INTERVAL, cam_memory=config.TAIMM_CAM_MEMORY_S,
                 spread_gain=config.TAIMM_SPREAD_GAIN, reinit_max_sd=config.TAIMM_REINIT_MAX_SD,
                 q=None, people="auto", hold=None, meas_r_rel=None, ff_lo=config.TAIMM_FF_LO, ff_hi=config.TAIMM_FF_HI):
        if q is not None:  # --filter-q from main.py
            q_cv = q
        if align is None:  # parse_params converts the string "none" to None
            align = "none"
        if align not in ALIGN_MODES:
            raise ValueError(f"align must be one of {ALIGN_MODES}")
        self.ff = bool(ff)
        self.ff_gain = float(ff_gain)
        self.ff_lo = float(ff_lo)
        self.ff_hi = None if ff_hi in (None, "", "none") else float(ff_hi)
        self.align = align
        self.horizon = None if horizon in (None, "", "none", "adaptive") else float(horizon)
        self.lag_mode = lag
        self.use_imm = bool(imm)
        self.coast_s = float(coast_s)
        self.r = float(r)
        self.gate = float(gate_deg)
        self.sigma_tau = float(sigma_tau)
        self.sigma_tau0 = float(sigma_tau0)
        self.lead_fov = float(lead_fov)
        self.coast_clamp = bool(coast_clamp)
        self.align_interval = bool(align_interval)
        self.reinit_max_sd = None if reinit_max_sd in (None, "", "none") else float(reinit_max_sd)
        self._align_sd = (0.0, 0.0)  # std of the alignment error of the last measurement per axis, °
        self._phi_seen = None  # φ of the last measurement (the coasting limit)
        self._t_seen = None  # the moment _phi_seen belongs to
        self._seen_v = (0.0, 0.0)  # velocity with which the coasting limit moves (only after a track restart)
        self._outliers = 0
        self._skipped = None  # (t_s, zs, align_sd) of a skipped outlier -- for the velocity of a new track
        self.max_omega = float(max_omega)
        self._params = dict(q_cv=q_cv, sigma_m=sigma_m, tau_m=tau_m,
                            rates=(rate_cv_to_m, rate_m_to_cv))
        self.cam_prior = config.CAMERA_DELAY_S if cam_delay is None else float(cam_delay)
        self.lag_prior = config.TAIMM_ACT_LAG_S if act_lag is None else float(act_lag)

        self.meas = TargetMeasure(people, sigma_tau=0.0, r_rel=meas_r_rel)  # TA-IMM adds σ_τ·θ̇ itself
        self.hold = HoldStage(hold)
        self._last_meas = None
        self._theta_meas = None  # camera angle with which the last measurement was computed
        self.buf = ThetaBuffer()
        self.cam_est = CameraDelayEstimator(self.cam_prior, min_frames=float(cam_min_frames),
                                            memory_s=float(cam_memory), spread_gain=float(spread_gain))
        self.lag_est = ActuatorLagEstimator(self.lag_prior)
        self._axes = None
        self._t_filt = None
        self._last_det = None
        self._t_upd_prev = None
        self._frame_period = 1.0 / 30
        self._last_t_cap = None
        self._last_report = None
        # For logging and diagnostics.
        self.omega = None
        self.phi_pred = None
        self.diag = {}
        self._new_axes()

    # ---- building the filter ----
    def _new_axes(self):
        p = self._params
        models = [cv_model(p["q_cv"])]
        rates = [[0.0]]
        mu0 = [1.0]
        if self.use_imm:
            models.append(singer_model(p["sigma_m"], p["tau_m"]))
            rates = [[0.0, p["rates"][0]], [p["rates"][1], 0.0]]
            mu0 = [0.8, 0.2]
        r = self.r + (config_theta_var() if self.align == "none" else 0.0)
        # The models (only the F, Q cache) are shared by both axes; each axis has its own state.
        self._axes = [AxisImm(models, rates, r, mu0), AxisImm(models, rates, r, mu0)]
        self._t_filt = None

    def reset(self):
        """Resets the track (the delays estimated online are kept -- this is a property of the rig)."""
        self._new_axes()
        self.hold.reset()
        self._last_meas = None
        self._last_det = None
        self._phi_seen = None
        self._t_seen = None
        self._seen_v = (0.0, 0.0)
        self._outliers = 0
        self._skipped = None
        self.cam_est.reset_chain()
        self.omega = None
        self.phi_pred = None

    def _reinit_velocity(self, t_s, zs):
        """Velocity of a new track (°/s) from the skipped outlier and the current measurement.

        0 along an axis if there is no measurement, the interval is not 1–3 frames, the velocity > max_omega
        (then the two outliers are inconsistent with each other -- e.g. a detection failure followed by a new target)
        or at least one of the two measurements is aligned unreliably (std of the alignment error > reinit_max_sd):
        the camera was then moving in jerks, τ̂ lags behind the real delay, and the difference of the two measurements
        is the motion of the camera itself, not of the target (dynamic latency, 03.12.2026: v0 up to ±200 °/s made the camera oscillate).
        """
        v = [0.0, 0.0]
        if self._skipped is None:
            return v
        t1, z1s, sd1 = self._skipped
        dt = t_s - t1
        if not 0.5 * self._frame_period <= dt <= 3.5 * self._frame_period:
            return v
        for i, (z1, z2) in enumerate(zip(z1s, zs)):
            if z1 is None or z2 is None:
                continue
            if self.reinit_max_sd is not None and max(sd1[i], self._align_sd[i]) > self.reinit_max_sd:
                continue
            vi = (float(z2) - float(z1)) / dt
            if abs(vi) <= self.max_omega:
                v[i] = vi
        return v

    # ---- helpers ----
    @property
    def cam_delay(self):
        if self.align == "online":
            return self.cam_est.value
        if self.align == "fixed":
            return self.cam_prior
        return 0.0

    @property
    def sigma_tau_now(self):
        """The current std of the alignment error: until the online τ_cam estimate converges -- sigma_tau0."""
        if self.align != "online":
            return self.sigma_tau
        c = self.cam_est.confidence
        return self.sigma_tau0 + (self.sigma_tau - self.sigma_tau0) * c

    def _align_var(self, t_s, sig, n=9):
        """Variance of the alignment error per axis, °²: (½ range of θ on [t_s − δ, t_s + δ])².

        δ = √(σ_τ² + spread²) -- how much the capture moment may differ from t_s: σ_τ -- the residual
        error of the converged estimate, spread -- the lag of τ̂ behind the criterion minimum (grows when the camera
        latency drifts or jumps). For uniform motion this is (δ·θ̇)², as before; a servo jerk
        inside the interval (steps of ~5° per 20 ms) makes the measurement unreliable even without a large θ̇ at t_s.
        """
        spread = self.cam_est.spread if self.align == "online" else 0.0
        delta = (sig * sig + spread * spread) ** 0.5
        th_p, th_t = self.buf.at(t_s + delta * np.linspace(-1.0, 1.0, n))
        return [(0.5 * float(np.ptp(th_p))) ** 2, (0.5 * float(np.ptp(th_t))) ** 2]

    @property
    def act_lag(self):
        return self.lag_est.value if self.lag_mode == "online" else self.lag_prior

    def _ff_share(self):
        """The share (0..1) of the feedforward gain used on each axis, from the current velocity estimate."""
        if not self.ff or self.ff_hi is None:
            return (1.0, 1.0)
        span = max(self.ff_hi - self.ff_lo, 1e-6)
        return tuple(max(0.0, min(1.0, (abs(float(ax.estimate()[1])) - self.ff_lo) / span)) for ax in self._axes)

    def _gain_lag(self, ctx, share=1.0):
        """The lag of the proportional controller ω/K that the horizon has to cover without feedforward."""
        if self.ff:
            return (1.0 - self.ff_gain * share) / config.FB_TRACK_GAIN
        k = config.FB_TRACK_GAIN if (ctx is not None and ctx.theta is not None) else config.TRACK_GAIN
        return 1.0 / k

    def _event(self, type_, details=""):
        if self.event_listener is not None:
            try:
                self.event_listener(type_, details)
            except Exception as exc:  # noqa: BLE001 -- logging must not break the pipeline
                print(f"Error writing event {type_}: {exc}")

    def _measure(self, detection, t_cap, ctx):
        """(z, t_s, r): absolute target angle (pan, tilt), the moment it belongs to, and the variances.

        The variance of each axis is R + (σ_τ·θ̇)²: the time alignment error σ_τ
        turns into an angle error proportional to the camera velocity θ̇
        (during a fast reversal the measurement is trusted less). With align_interval instead of
        (σ_τ·θ̇)² -- _align_var: the range of θ over the interval of possible capture moments.
        """
        u, v = detection.center
        d = self.cam_delay
        rate = (0.0, 0.0)
        if self.align != "none" and self.buf.ready:
            th_p, th_t = self.buf.at([t_cap - d, t_cap - d - 0.01, t_cap - d + 0.01])
            theta = (float(th_p[0]), float(th_t[0]))
            rate = ((th_p[2] - th_p[1]) / 0.02, (th_t[2] - th_t[1]) / 0.02)
            t_s = t_cap - d
        else:
            theta = ctx.angles if ctx is not None and ctx.angles is not None else (
                config.PAN_FORWARD_DEG, config.TILT_LEVEL_DEG)
            t_s = t_cap - (d if self.align != "none" else 0.0)
            if self.buf.ready:
                th_p, th_t = self.buf.at([t_cap - config.CAMERA_DELAY_S - 0.01,
                                          t_cap - config.CAMERA_DELAY_S + 0.01])
                rate = ((th_p[1] - th_p[0]) / 0.02, (th_t[1] - th_t[0]) / 0.02)
        base = self._axes[0].r
        sig = self.sigma_tau_now
        if self.align_interval and self.align != "none" and self.buf.ready:
            avar = self._align_var(t_cap - d, sig)
        else:
            avar = [(sig * w) ** 2 for w in rate]
        self._align_sd = tuple(float(x) ** 0.5 for x in avar)
        r = [base + x for x in avar]
        self._theta_meas = theta
        frame_size = ctx.frame_size if ctx else (config.FRAME_WIDTH, config.FRAME_HEIGHT)
        if self.meas.active(detection):
            # Person/face: the aim point of the front end and the box noise (measure.TargetMeasure).
            m = self.meas.measure(detection, theta, frame_size, t_s)
            self._last_meas = m
            return m.phi, t_s, tuple(r[i] + m.var[i] for i in (0, 1))
        alpha, beta = pixel_to_angles(u, v, theta[1], frame_size)
        return (theta[0] + alpha, theta[1] + beta), t_s, tuple(r)

    # ---- Predictor ----
    def update(self, detection, timestamp, ctx=None):
        now = clock.now()
        t_cap = timestamp
        if self._last_t_cap is not None and 0 < t_cap - self._last_t_cap < 0.2:
            self._frame_period += 0.05 * (t_cap - self._last_t_cap - self._frame_period)
        self._last_t_cap = t_cap

        theta_at = getattr(ctx, "theta_at", None) if ctx is not None else None
        if theta_at is not None:
            self.buf.update(theta_at, now)
            if self._t_upd_prev is not None and ctx.cmd is not None:
                self.lag_est.add_command(self._t_upd_prev, ctx.cmd)
            if self.lag_mode == "online":
                self.lag_est.update(self.buf)
        self._t_upd_prev = now

        frame_size = ctx.frame_size if ctx is not None else (config.FRAME_WIDTH, config.FRAME_HEIGHT)
        if detection is not None:
            if self.align == "online" and theta_at is not None and not _clipped(detection, frame_size,
                                                                                 self.meas):
                # The center of a box clipped by the frame edge moves with the camera -- it spoils the τ_cam estimate.
                u, v = detection.center
                self.cam_est.add(t_cap, u, v, frame_size, self.buf, self._frame_period)
            zs, t_s, rs = self._measure(detection, t_cap, ctx)
            self._phi_seen = tuple(None if z is None else float(z) for z in zs)
            self._t_seen = t_s
            self._seen_v = (0.0, 0.0)
            if self._t_filt is None:
                for i, (ax, z, r) in enumerate(zip(self._axes, zs, rs)):
                    ax.init(self._theta_meas[i] if z is None else z, r)  # an axis without information -- the camera direction
                self._t_filt = t_s
            else:
                dt = max(0.0, t_s - self._t_filt)
                details = None
                for ax, z, r in zip(self._axes, zs, rs):
                    if z is None:
                        continue  # no measurement along the axis (the target is larger than the frame)
                    nu, sd = ax.innovation(dt, z, r)
                    if abs(nu) > max(self.gate, 6.0 * sd):
                        details = f"innovation {nu:+.1f}° (std {sd:.1f}°, dt={dt * 1000:.0f} ms)"
                if details is None:
                    self._outliers = 0
                    self._skipped = None
                    for ax, z, r in zip(self._axes, zs, rs):
                        ax.step(dt, z, r)
                elif self._outliers < 1:
                    # A single outlier (detection failure) -- skip the measurement, but remember it.
                    self._outliers += 1
                    self._skipped = (t_s, zs, self._align_sd)
                    for ax in self._axes:
                        ax.step(dt)
                else:
                    # Two outliers in a row -- another target, the target after a long loss or an abrupt reversal
                    # the filter did not expect (C1 at 90 °/s, 02.12.2026). The new track takes the velocity from
                    # these two measurements: with a zero one the camera stopped after a reversal, the target left
                    # the frame, and coasting kept the camera in place until the search (1.8 s without the target).
                    v0 = self._reinit_velocity(t_s, zs)
                    self._event("track_reinit", details + f", v0=({v0[0]:+.0f}, {v0[1]:+.0f}) °/s")
                    self._outliers = 0
                    self._skipped = None
                    self._new_axes()
                    for i, (ax, z, r) in enumerate(zip(self._axes, zs, rs)):
                        ax.init(self._theta_meas[i] if z is None else z, r, v0[i])
                    self._t_filt = t_s
                    # The velocity of the new track has just been measured (after a reversal), so the coasting
                    # limit moves with it: otherwise the camera would stay near the place where the target was seen.
                    self._seen_v = tuple(v0)
                self._t_filt = max(self._t_filt, t_s)
            self._last_det = t_cap
        else:
            self.cam_est.reset_chain()
            if self._t_filt is None:
                self.omega = self.phi_pred = None
                self.diag = self._diag(None, False)
                return None
            if self._last_det is None or t_cap - self._last_det > self.coast_s:
                self.reset()
                self.diag = self._diag(None, False)
                return None
            t_s = t_cap - self.cam_delay
            dt = max(0.0, t_s - self._t_filt)
            for ax in self._axes:
                ax.step(dt)
            self._t_filt = max(self._t_filt, t_s)

        # Horizon: the moment for which the target angle is needed.
        share = self._ff_share()
        if self.horizon is None:
            t_target = [now + self.act_lag + self._gain_lag(ctx, share[i]) for i in range(2)]
        else:
            t_target = [t_cap + self.horizon] * 2
        h = t_target[0] - self._t_filt  # for diagnostics: the pan axis
        pred = [ax.predict(t_target[i] - self._t_filt) for i, ax in enumerate(self._axes)]
        omega = [max(-self.max_omega, min(self.max_omega, float(x[1]))) for x in pred]
        phi = [float(x[0]) for x in pred]
        # Lead limit: if the target suddenly stops or reverses,
        # the camera aimed at the prediction must still see it (fraction lead_fov of the half field of view).
        now_est = [float(ax.estimate()[0]) for ax in self._axes]
        limits = (self.lead_fov * config.CAMERA_HFOV_DEG / 2, self.lead_fov * config.CAMERA_VFOV_DEG / 2)
        for i in range(2):
            lead = phi[i] - now_est[i]
            if abs(lead) > limits[i]:
                phi[i] = now_est[i] + (limits[i] if lead > 0 else -limits[i])
        omega_ff = [omega[i] * share[i] for i in range(2)]
        if detection is None and self.coast_clamp and self._phi_seen is not None:
            # Coasting: no farther than the lead limit from the place where the target was last seen, and without
            # feedforward along the limited axis. Otherwise at a reversal (C1, 80–90 °/s), when the target left the frame
            # against the camera motion, the camera kept flying for coast_s on the old ω̂ with feedforward -- on
            # real servos up to the pan limit 0°/180° (series test_20261202-160258, runs 256, 264).
            # After a track restart the limit moves with the velocity measured by the last two frames.
            for i in range(2):
                seen = self._phi_seen[i]
                if seen is None:
                    continue
                seen += self._seen_v[i] * min(max(0.0, t_target[i] - self._t_seen), self.coast_s + 0.3)
                off = phi[i] - seen
                if abs(off) > limits[i]:
                    phi[i] = seen + (limits[i] if off > 0 else -limits[i])
                    omega_ff[i] = 0.0
        h_log = t_cap + (ctx.horizon_s if ctx is not None else 0.0) - self._t_filt
        self.phi_pred = tuple(float(ax.predict(h_log)[0]) for ax in self._axes)
        self.omega = tuple(omega)

        # The target in pixels of this frame relative to the angle the controller uses.
        ref = ctx.angles if ctx is not None and ctx.angles is not None else (phi[0], phi[1])
        tilt_ctrl = ctx.cmd[1] if ctx is not None and ctx.cmd is not None else ref[1]
        w, hgt = frame_size
        u = w / 2 + (phi[0] - ref[0]) / (config.PAN_DIR * config.DEG_PER_PX_X * pan_scale(tilt_ctrl))
        v = hgt / 2 + (phi[1] - ref[1]) / (config.TILT_DIR * config.DEG_PER_PX_Y)
        coasting = detection is None
        self.diag = self._diag(h, coasting)
        self._report(t_cap)
        if not self.ff:
            target = Target(u, v, t_cap)
        else:
            target = Target(u, v, t_cap, omega_p=omega_ff[0], omega_t=omega_ff[1], ff_gain=self.ff_gain)
        m = self._last_meas
        if m is not None and m.people:
            # A standing person: the axis stands still, and there is no feedforward by the noisy ω along it.
            cmd = ctx.cmd if ctx is not None and ctx.cmd is not None else ref
            target = self.hold.apply_target(target, ref, cmd, m.size, self.omega, frame_size)
        return target

    def _diag(self, h, coasting):
        mu_m = None
        if self.use_imm and self._axes and self._axes[0].ready:
            mu_m = 0.5 * (self._axes[0].mu[1] + self._axes[1].mu[1])
        return {"d_hat": self.cam_delay, "lag_hat": self.act_lag, "horizon_eff": h,
                "mu_maneuver": mu_m, "coasting": int(coasting),
                "d_contrast": self.cam_est.contrast, "d_conf": self.cam_est.confidence,
                "omega_p": None if self.omega is None else self.omega[0],
                "omega_t": None if self.omega is None else self.omega[1],
                "phi_pred_p": None if self.phi_pred is None else self.phi_pred[0],
                "phi_pred_t": None if self.phi_pred is None else self.phi_pred[1]}

    def _report(self, t):
        """Once every 5 s -- an event with the delay estimates (events.csv)."""
        if self._last_report is None or t - self._last_report >= 5.0:
            self._last_report = t
            self._event("latency_estimate",
                        f"tau_cam={self.cam_delay:.3f} lag={self.act_lag:.3f} "
                        f"H={self.diag.get('horizon_eff') or 0:.3f} contrast={self.cam_est.contrast:.2f}")


def config_theta_var():
    """Variance of a single potentiometer angle measurement, °² (without ThetaBuffer smoothing)."""
    return config.TAIMM_THETA_NOISE_DEG ** 2


def _clipped(detection, frame_size, meas):
    """The person/face box is clipped by the frame edge (for a drone -- always False, as before)."""
    if not meas.active(detection):
        return False
    w, h = frame_size
    mx, my = meas.clip_margin * w, meas.clip_margin * h
    return (detection.x <= mx or detection.y <= my or detection.x + detection.w >= w - mx
            or detection.y + detection.h >= h - my)
