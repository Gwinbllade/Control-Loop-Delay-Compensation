"""Online estimation of the loop latency components from the data already available in the pipeline.

* ThetaBuffer -- a uniformly resampled (5 ms) and smoothed history
  of the measured servo angles θ(t) from FrameContext.theta_at (driver.angles_at).
* CameraDelayEstimator -- the camera delay τ_cam (how much earlier the frame was taken
  than t_cap) by the principle of "self-consistency of the stabilized angle".
* ActuatorLagEstimator -- the effective actuator lag L (controller command ->
  measured shaft angle): transmission, waiting for SEND_INTERVAL_S, Arduino step,
  servo inertia.

Principle of the τ_cam estimate. The target in the frame is seen at an angle α relative to the optical
axis the camera had at the moment of capture t_cap − τ_cam. The absolute target angle
computed with a trial delay d,

    φ_d(t) = θ(t_cap − d) + α = φ(t_cap − τ_cam) + [θ(t_cap − d) − θ(t_cap − τ_cam)],

contains a residual of the camera's own motion that vanishes only at d = τ_cam. The servo
motion (Arduino 1° step, command rounding, controller jerks) has a much
wider spectrum than the target motion, so the smoothest sequence φ_d (minimum
of the mean square of the second derivative) corresponds to d ≈ τ_cam. This is an analogue of
online camera–IMU time calibration (Li, Mourikis, 2014), but without a scene
model: the criterion is computed over a grid of d and accumulated with forgetting.

Principle of the L estimate. For a moving servo the variance of the residual
θ(t) − u(t − L) is minimized, where u is the piecewise-constant controller command (ZOH); subtracting
the mean removes the static calibration difference.
"""

import math

import numpy as np

from ... import config


def _pan_scale_vec(tilt):
    """Vectorized variant of geometry.pan_scale (array of tilt, °)."""
    c = np.cos(np.radians(np.asarray(tilt, float) - config.TILT_LEVEL_DEG))
    small = np.abs(c) < config.PAN_TILT_COS_MIN
    c = np.where(small, np.copysign(config.PAN_TILT_COS_MIN, c), c)
    return 1.0 / c


def _parabolic_argmin(grid, j):
    """Minimum of J on the grid with parabolic refinement between neighboring nodes."""
    i = int(np.argmin(j))
    if 0 < i < len(grid) - 1:
        a, b, c = j[i - 1], j[i], j[i + 1]
        den = a - 2 * b + c
        if den > 0:
            shift = 0.5 * (a - c) / den
            return grid[i] + max(-1.0, min(1.0, shift)) * (grid[1] - grid[0])
    return grid[i]


class ThetaBuffer:
    """History θ(t) on a uniform grid of step s, smoothed by a moving average (smooth_n nodes).

    New nodes are added only up to now − settle_s: after the last measurement angles_at
    returns the edge value, and it must not be taken for motion.
    The smoothing is recomputed only for the tail (new nodes + half the window width).
    """

    def __init__(self, step=0.005, settle_s=0.02, keep_s=3.0, smooth_n=5):
        self.step = step
        self.settle = settle_s
        self.keep_n = int(keep_s / step)
        self.smooth_n = smooth_n
        self.reset()

    def reset(self):
        self.t, self.p, self.q = [], [], []  # raw nodes
        self.sp, self.sq = [], []  # smoothed
        self._arr = None

    def update(self, theta_at, now):
        """Reads the nodes from the driver. theta_at(t) -> (pan, tilt) | None."""
        t_next = self.t[-1] + self.step if self.t else now - 1.0
        if self.t and t_next < now - 1.0:  # a long break -- start over
            self.reset()
            t_next = now - 1.0
        n_old = len(self.t)
        while t_next <= now - self.settle:
            val = theta_at(t_next)
            if val is None:
                break
            self.t.append(t_next)
            self.p.append(float(val[0]))
            self.q.append(float(val[1]))
            t_next += self.step
        if len(self.t) == n_old:
            return False
        self._resmooth(max(0, n_old - self.smooth_n // 2))
        if len(self.t) > self.keep_n + 200:
            cut = len(self.t) - self.keep_n
            for lst in (self.t, self.p, self.q, self.sp, self.sq):
                del lst[:cut]
        self._arr = None
        return True

    def _resmooth(self, i0):
        """Smoothed values for nodes i0.. (at the edges -- the window clipped to the available nodes)."""
        half = self.smooth_n // 2
        n = len(self.t)
        del self.sp[i0:]
        del self.sq[i0:]
        for i in range(i0, n):
            lo, hi = max(0, i - half), min(n, i + half + 1)
            k = hi - lo
            self.sp.append(sum(self.p[lo:hi]) / k)
            self.sq.append(sum(self.q[lo:hi]) / k)

    @property
    def ready(self):
        return len(self.t) >= 2 * self.smooth_n

    @property
    def t_first(self):
        return self.t[0] if self.t else math.inf

    @property
    def t_last(self):
        return self.t[-1] if self.t else -math.inf

    def _arrays(self):
        if self._arr is None:
            self._arr = (np.asarray(self.t), np.asarray(self.sp), np.asarray(self.sq))
        return self._arr

    def at(self, times):
        """Smoothed (pan, tilt) at moments times (array). After the last node --
        linear extrapolation no farther than 50 ms."""
        t, p, q = self._arrays()
        times = np.asarray(times, float)
        out_p = np.interp(times, t, p)
        out_t = np.interp(times, t, q)
        late = times > t[-1]
        if late.any() and len(t) >= 3:
            dt = t[-1] - t[-3]
            vp, vt = (p[-1] - p[-3]) / dt, (q[-1] - q[-3]) / dt
            ahead = np.minimum(times[late] - t[-1], 0.05)
            out_p[late] = p[-1] + vp * ahead
            out_t[late] = q[-1] + vt * ahead
        return out_p, out_t


class CameraDelayEstimator:
    """Estimate of τ_cam by minimizing the "roughness" of the absolute angle φ_d over a grid of d."""

    def __init__(self, prior, d_min=0.0, d_max=0.25, d_step=0.005, memory_s=8.0, min_frames=60,
                 min_contrast=0.08, gain=0.05, accel_scale=500.0, spread_gain=0.05):
        self.grid = np.arange(d_min, d_max + 1e-9, d_step)
        self.value = float(prior)
        self.prior = float(prior)
        self.memory = memory_s
        self.min_frames = min_frames
        self.min_contrast = min_contrast
        self.gain = gain
        self.accel_scale = accel_scale  # °/s²: frames with a larger "own" target acceleration get a smaller weight
        self.J = np.zeros_like(self.grid)
        self.n_eff = 0.0
        self.contrast = 0.0
        # Convergence of the estimate 0..1: grows while argmin J agrees with the current estimate
        # (±15 ms), decreases when it diverges (> 30 ms). The predictor lowers σ_τ based on it.
        self.confidence = 0.0
        # Spread: std of the lag of the estimate behind argmin J (EWMA of the square), s. Small while the latency is constant
        # (argmin noise), grows when the latency drifts or jumps -- the predictor widens the interval
        # of the measurement alignment (TaimmPredictor._align_var).
        self.spread_gain = spread_gain
        self._spread2 = 0.0
        self._hist = []  # last (t_cap, phi_p[d], phi_t[d])
        self._last_t = None

    def phi_grid(self, t_cap, u, v, frame_size, buf):
        """φ_d for all d of the grid: (φ_p[d], φ_t[d])."""
        w, h = frame_size
        th_p, th_t = buf.at(t_cap - self.grid)
        alpha = config.PAN_DIR * (u - w / 2) * config.DEG_PER_PX_X * _pan_scale_vec(th_t)
        beta = config.TILT_DIR * (v - h / 2) * config.DEG_PER_PX_Y
        return th_p + alpha, th_t + beta

    def add(self, t_cap, u, v, frame_size, buf, frame_period):
        """A new frame with a detection. None instead of u -- a gap (the chain of frames breaks)."""
        if u is None or not buf.ready or t_cap - self.grid[-1] - 0.02 < buf.t_first:
            self._hist = []
            return
        phi_p, phi_t = self.phi_grid(t_cap, u, v, frame_size, buf)
        self._hist.append((t_cap, phi_p, phi_t))
        if len(self._hist) > 3:
            self._hist.pop(0)
        if len(self._hist) < 3:
            return
        (t1, p1, q1), (t2, p2, q2), (t3, p3, q3) = self._hist
        if t3 - t1 > 3.0 * frame_period or t3 <= t2 or t2 <= t1:
            return
        # Second divided difference -- estimate of the angular acceleration φ̈_d, °/s².
        acc_p = 2.0 * ((p3 - p2) / (t3 - t2) - (p2 - p1) / (t2 - t1)) / (t3 - t1)
        acc_t = 2.0 * ((q3 - q2) / (t3 - t2) - (q2 - q1) / (t2 - t1)) / (t3 - t1)
        rough = acc_p ** 2 + acc_t ** 2
        # Frame weight: if even the best d gives a large acceleration -- this is a target maneuver
        # or a detection failure common to all d; such a frame only adds noise.
        weight = 1.0 / (1.0 + rough.min() / self.accel_scale ** 2)
        lam = 1.0 if self._last_t is None else math.exp(-(t3 - self._last_t) / self.memory)
        self._last_t = t3
        self.J = lam * self.J + weight * rough
        self.n_eff = lam * self.n_eff + weight
        if self.n_eff >= self.min_frames:
            jmin = self.J.min()
            self.contrast = (np.median(self.J) - jmin) / max(jmin, 1e-9)
            if self.contrast >= self.min_contrast:
                target = _parabolic_argmin(self.grid, self.J)
                gap = abs(target - self.value)
                if gap < 0.015:
                    self.confidence = min(1.0, self.confidence + 0.02)
                elif gap > 0.03:
                    self.confidence = max(0.0, self.confidence - 0.05)
                self._spread2 += self.spread_gain * (gap * gap - self._spread2)
                self.value += self.gain * (target - self.value)

    @property
    def spread(self):
        """Std of the lag of τ̂ behind the minimum of the criterion, s (0 until the estimate starts updating)."""
        return math.sqrt(self._spread2)

    def reset_chain(self):
        self._hist = []


class ActuatorLagEstimator:
    """Estimate of the effective actuator lag L: min_L Var[θ(t) − u(t − L)] during motion."""

    def __init__(self, prior, l_min=0.0, l_max=0.3, l_step=0.01, memory_s=10.0, min_samples=200,
                 motion_deg=1.0, gain=0.05):
        self.grid = np.arange(l_min, l_max + 1e-9, l_step)
        self.value = float(prior)
        self.memory = memory_s
        self.min_samples = min_samples
        self.motion = motion_deg
        self.gain = gain
        self.s1 = np.zeros((2, len(self.grid)))
        self.s2 = np.zeros((2, len(self.grid)))
        self.n = np.zeros(2)
        self._cmd_t = []
        self._cmd = []
        self._t_eval = None

    def add_command(self, t, cmd):
        """Controller command cmd = (pan, tilt) computed at moment t."""
        if self._cmd_t and t <= self._cmd_t[-1]:
            return
        self._cmd_t.append(t)
        self._cmd.append((float(cmd[0]), float(cmd[1])))
        if len(self._cmd_t) > 200:
            del self._cmd_t[:-200]
            del self._cmd[:-200]

    def update(self, buf):
        """Estimates new moments from the θ buffer (10 ms step) for which the command is already known."""
        if not buf.ready or len(self._cmd_t) < 10:
            return
        t_lo = self._cmd_t[0] + self.grid[-1] + 0.3
        t_hi = min(buf.t_last - 0.0125, self._cmd_t[-1])
        start = self._t_eval + 0.01 if self._t_eval is not None else max(t_lo, t_hi - 0.5)
        start = max(start, t_lo)
        if start > t_hi:
            return
        times = np.arange(start, t_hi + 1e-9, 0.01)
        if len(times) == 0:
            return
        self._t_eval = times[-1]
        th = np.stack(buf.at(times), axis=1)  # (m, 2)
        ct = np.asarray(self._cmd_t)
        cmd = np.asarray(self._cmd)  # (N, 2)
        last = len(ct) - 1
        idx = np.clip(np.searchsorted(ct, times[:, None] - self.grid[None, :], side="right") - 1, 0, last)
        idx_now = np.clip(np.searchsorted(ct, times, side="right") - 1, 0, last)
        idx_back = np.clip(np.searchsorted(ct, times - 0.3, side="right") - 1, 0, last)
        m = len(times)
        decay = math.exp(-0.01 / self.memory)
        w_time = decay ** np.arange(m - 1, -1, -1)  # newer samples -- larger weight
        for axis in range(2):
            moving = np.abs(cmd[idx_now, axis] - cmd[idx_back, axis]) >= self.motion  # the servo stands still -- the lag is not visible
            w = w_time * moving
            r = th[:, axis][:, None] - cmd[idx, axis]  # (m, L)
            self.s1[axis] = self.s1[axis] * decay ** m + w @ r
            self.s2[axis] = self.s2[axis] * decay ** m + w @ (r * r)
            self.n[axis] = self.n[axis] * decay ** m + w.sum()
        if self.n.sum() >= self.min_samples:
            var = np.zeros(len(self.grid))
            for axis in range(2):
                if self.n[axis] > 20:
                    mean = self.s1[axis] / self.n[axis]
                    var += (self.s2[axis] / self.n[axis] - mean * mean) * self.n[axis]
            if var.any():
                target = _parabolic_argmin(self.grid, var)
                self.value += self.gain * (target - self.value)

    @property
    def samples(self):
        return float(self.n.sum())
