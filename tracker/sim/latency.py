"""Dynamic latency of the virtual camera: how the "age" of a frame changes during a run.

A real USB camera delivers a frame with a delay that depends on the exposure (light) and the driver:
130–240 ms in live runs (docs/REAL_CAMERA.md). The profile sets the latency of each frame
L(t) within [lo, hi] around the center c (SimParams.latency_s):

  const  -- L = c (as before 03.12.2026);
  drift  -- slow change of exposure: sum of two sinusoids with incommensurate periods
            (DRIFT_PERIODS_S), amplitude -- up to the nearest limit;
  steps  -- abrupt lighting changes: the level holds for STEP_HOLD_S, then a jump of at least
            STEP_MIN_JUMP of the range;
  real   -- everything together: steps + 0.35·drift + jitter ±JITTER_S from frame to frame.

The latency does not grow faster than MAX_RISE (s/s): otherwise t_display = t_cap − L would go backwards, and
a frame would show the past earlier than the previous one (a real camera in that case simply does not deliver
frames). So a jump up is a linear rise, down -- instantaneous (the frame "jumps" forward).
The schedule is deterministic (seed), the same in all runs -- the methods are compared on one
and the same latency change. Time -- scenario time (from the first frame).
"""

import math

import numpy as np

PROFILES = ("const", "drift", "steps", "real")
PROFILE_NAMES = {"const": "стала", "drift": "повільний дрейф", "steps": "стрибки",
                 "real": "як у реальної камери"}
DRIFT_PERIODS_S = (17.0, 41.0)  # drift periods, s (incommensurate -- the motion does not repeat)
DRIFT_WEIGHTS = (0.6, 0.4)
STEP_HOLD_S = (8.0, 15.0)  # how long the level holds between jumps, s
STEP_MIN_JUMP = 0.45  # minimum jump, share of the range hi − lo
MAX_RISE = 0.6  # maximum rate of latency growth, s/s (t_display does not go backwards)
JITTER_S = 0.012  # frame-to-frame jitter (real), ±s
REAL_DRIFT_SHARE = 0.35  # share of the drift amplitude in the real profile
HORIZON_S = 3600.0  # how many seconds ahead the jump schedule is built


class LatencyProfile:
    """Frame latency L(t_scen, frame), s. at(...) is called from SimCamera.read()."""

    def __init__(self, kind="const", center_s=0.05, lo_s=None, hi_s=None, seed=23):
        if kind not in PROFILES:
            raise ValueError(f"the latency profile must be one of {PROFILES}")
        self.kind = kind
        self.center = float(center_s)
        self.lo = self.center if lo_s is None else float(lo_s)
        self.hi = self.center if hi_s is None else float(hi_s)
        if not self.lo <= self.center <= self.hi:
            raise ValueError(f"latency {self.center:.3f} s outside the limits {self.lo:.3f}–{self.hi:.3f} s")
        rng = np.random.default_rng(seed)
        self._phase = rng.uniform(0, 2 * math.pi, size=len(DRIFT_PERIODS_S))
        self._steps = self._step_schedule(rng)
        self._jitter = rng.uniform(-1.0, 1.0, size=200_000)  # per frame (≈ 1.8 h at 30 fps)
        self._last = None  # (t, L) -- for limiting the growth rate

    @property
    def dynamic(self):
        return self.kind != "const" and self.hi > self.lo

    def _drift(self, t):
        amp = min(self.center - self.lo, self.hi - self.center)
        s = sum(w * math.sin(2 * math.pi * t / p + ph)
                for w, p, ph in zip(DRIFT_WEIGHTS, DRIFT_PERIODS_S, self._phase))
        return self.center + amp * s

    def _step_schedule(self, rng):
        """[(start time, level)]: the first level -- the center, then jumps over the whole range."""
        out, t, level = [(0.0, self.center)], 0.0, self.center
        span = self.hi - self.lo
        while t < HORIZON_S and span > 0:
            t += rng.uniform(*STEP_HOLD_S)
            for _ in range(50):
                new = rng.uniform(self.lo, self.hi)
                if abs(new - level) >= STEP_MIN_JUMP * span:
                    break
            level = new
            out.append((t, level))
        return out

    def _step(self, t):
        times = [s[0] for s in self._steps]
        i = max(0, min(len(times) - 1, int(np.searchsorted(times, t, side="right")) - 1))
        return self._steps[i][1]

    def target(self, t, frame=0):
        """Latency without the growth rate limit (for plots and checks)."""
        if not self.dynamic:
            return self.center
        if self.kind == "drift":
            val = self._drift(t)
        elif self.kind == "steps":
            val = self._step(t)
        else:  # real
            val = (self._step(t) + REAL_DRIFT_SHARE * (self._drift(t) - self.center)
                   + JITTER_S * self._jitter[frame % len(self._jitter)])
        return min(self.hi, max(self.lo, val))

    def at(self, t, frame=0):
        """Frame latency at scenario moment t (frame frame) with the MAX_RISE growth limit."""
        val = self.target(t, frame)
        if self._last is not None:
            t0, l0 = self._last
            if t > t0:
                val = min(val, l0 + MAX_RISE * (t - t0))
        self._last = (t, val)
        return val

    def reset(self):
        self._last = None
