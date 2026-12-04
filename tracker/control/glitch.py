"""Servo potentiometer glitch filter: a "physical corridor" for the measured angle.

What happens (visible in servo.csv of live runs, 29.11.2026). At the moment when
an MG995 servo starts moving, the motor inrush current lifts the "ground" inside the servo, and
the voltage on the potentiometer wiper jumps -- the reading goes AGAINST the motion by 10–30° and
returns within 30–50 ms (e.g. command 46 -> 50 -> 52°, measured 41 -> 28 -> 10.7 -> 38°).
For a controller with feedback this means "the camera went the wrong way" -- it pushes
even harder, and the camera overshoots and oscillates (positive feedback).
Glitches occur in almost every live run (20–170 per run, mostly pan).

Filter. The true shaft angle cannot:
  * move away from the last accepted measurement FARTHER from the command than the noise: it lies
    between it and the command (± cmd_tol for the static calibration error, overshoot) --
    corridor [min(θ_b, cmd − tol), max(θ_b, cmd + tol)] ± (noise + drift·time since θ_b);
  * change faster than max_speed (MG995 without load ≈ 350–400 °/s).
A measurement outside the corridor is clipped to its edge. The corridor is tied to
the last ACCEPTED measurement (not to the clipped estimate), so during a glitch
the boundary does not "creep" after it; the tolerance grows only slowly (drift, °/s), so that the filter does not
get stuck if the shaft really was moved the wrong way (by hand). The static calibration offset
passes unchanged. Check on 22 live runs: frames where the person's angle
φ = θ + α jumps > 5° (α -- from the frame, without glitches), 4.8 % -> 4.0 %, p99 of the jump 18 -> 16°;
the remaining φ jumps come from the detector box itself.
The command is the cmd field of the A line (the angle the sketch has currently set the servo to);
for the old A line format without a command only the speed limit remains.
"""

import math

from .. import config


class AngleGate:
    """Physical corridor for one axis."""

    def __init__(self, cmd_tol=None, noise=None, max_speed=None, drift=None):
        self.cmd_tol = config.GLITCH_CMD_TOL_DEG if cmd_tol is None else cmd_tol
        self.noise = config.GLITCH_NOISE_DEG if noise is None else noise
        self.max_speed = config.GLITCH_MAX_SPEED_DEG_S if max_speed is None else max_speed
        self.drift = config.GLITCH_DRIFT_DEG_S if drift is None else drift
        self.value = None
        self._t = None
        self._base = None  # last accepted (not clipped) measurement
        self._t_base = None
        self.clipped = 0  # how many measurements were clipped (diagnostics)

    def reset(self):
        self.value = self._t = self._base = self._t_base = None

    def update(self, measured, cmd, t):
        """New measurement (°), command (° or None), time (s) -> filtered angle."""
        if measured is None or (isinstance(measured, float) and math.isnan(measured)):
            return self.value
        measured = float(measured)
        if self.value is None or t - self._t > config.FEEDBACK_TIMEOUT_S:
            # First measurement or a long break -- trust it as is.
            self.value = self._base = measured
            self._t = self._t_base = t
            return self.value
        base, prev = self._base, self.value
        slack = self.noise + self.drift * (t - self._t_base)
        lo, hi = -math.inf, math.inf
        if cmd is not None:
            lo = min(base, cmd - self.cmd_tol) - slack
            hi = max(base, cmd + self.cmd_tol) + slack
        step = self.max_speed * max(t - self._t, 0.0) + self.noise
        lo, hi = max(lo, prev - step), min(hi, prev + step)
        value = min(max(measured, lo), hi)
        if value != measured:
            self.clipped += 1
        else:
            self._base, self._t_base = value, t
        self.value, self._t = value, t
        return value
