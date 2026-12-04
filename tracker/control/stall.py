"""Servo stall detector: the command changes or is far away, while the measured angle stands still.

What happened (series runs/test_20261202-160258, runs 118–120). At the start of a run, when
the camera was returning home to tilt 180°, the tilt shaft stopped at ~160° and stayed there for ~85 s:
the potentiometer ADC was ~155 counts with commands from 15° to 180°, then a jump to 48° within 10 ms.
The controller and the predictor did not know this: the target "ran away" in the frame, and the tilt command reached the 15° limit.
The protection against faulty feedback (PanTiltController._check_feedback) would only have disabled
the feedback -- the run kept recording, and 17–40° errors appeared in the TA-IMM-FF metrics.

Criterion (per axis, every A line, i.e. 100 Hz): |command − measured angle| > gap_deg
continuously for longer than window_s, and the shaft barely moved during this window: the p10–p90 range of the measured angle
≤ motion_deg. The range is by percentiles because single potentiometer glitches (1–5 counts,
glitch.py) pass even through the filter corridor when the command is far from the shaft. The usual
actuator lag (the shaft lags but moves) gives a large range -- this is not a stall.
End of a stall -- the error is again ≤ gap_deg or the shaft started moving (range > motion_deg).

With thresholds 8° / 0.5 s / 2° in series test_20261202-160258 (264 runs) it triggers only on 118–120.
The command is the cmd field of the A line (the angle the sketch has currently set the servo to, with the sketch's smooth motion),
so slow parking P (50 °/s) gives no discrepancy.
Online -- SerialServoDriver (servo_stall / servo_stall_end events, stall_count counter);
offline -- analysis/validity.py runs the same class over servo.csv.
"""

import math
from collections import deque

from .. import config


class StallDetector:
    """Stall of one axis. update() returns "start", "end" or None."""

    def __init__(self, axis="", gap_deg=None, window_s=None, motion_deg=None):
        self.axis = axis
        self.gap = config.STALL_GAP_DEG if gap_deg is None else float(gap_deg)
        self.window = config.STALL_WINDOW_S if window_s is None else float(window_s)
        self.motion = config.STALL_MOTION_DEG if motion_deg is None else float(motion_deg)
        self.stalled = False
        self.t_start = None  # start of the stall (the moment from which the discrepancy persists)
        self.total_s = 0.0  # total duration of completed stalls, s
        self.n_stalls = 0
        self.last = None  # (t_start, t_end, cmd, meas) of the last completed one
        self._samples = deque()  # (t, measured angle) while the discrepancy > gap
        self._t_gap = None  # since when the discrepancy > gap continuously
        self._cmd = self._meas = None

    def reset(self):
        self.stalled = False
        self.t_start = self._t_gap = None
        self._samples.clear()

    def duration(self, t):
        """Total duration of stalls up to moment t, including the current one, s."""
        return self.total_s + (t - self.t_start if self.stalled and self.t_start is not None else 0.0)

    def _spread(self):
        vals = sorted(v for _, v in self._samples)
        n = len(vals)
        if n < 3:
            return 0.0
        return vals[int(0.9 * (n - 1))] - vals[int(0.1 * (n - 1))]

    def _finish(self, t):
        dur = t - self.t_start
        self.total_s += dur
        self.last = (self.t_start, t, self._cmd, self._meas)
        self.stalled = False
        self.t_start = None
        return "end"

    def update(self, t, cmd, meas):
        if cmd is None or meas is None:
            return None
        cmd, meas = float(cmd), float(meas)
        if math.isnan(cmd) or math.isnan(meas):
            return None
        self._cmd, self._meas = cmd, meas
        if abs(cmd - meas) <= self.gap:
            out = self._finish(t) if self.stalled else None
            self._t_gap = None
            self._samples.clear()
            return out
        if self._t_gap is None:
            self._t_gap = t
        self._samples.append((t, meas))
        while self._samples and t - self._samples[0][0] > self.window:
            self._samples.popleft()
        moving = self._spread() > self.motion
        if self.stalled:
            if moving:
                # The shaft started moving: the stall is over, what follows is the usual lag.
                self._t_gap = t
                return self._finish(t)
            return None
        if moving:
            self._t_gap = self._samples[0][0]
            return None
        if t - self._t_gap >= self.window and t - self._samples[0][0] >= 0.8 * self.window:
            self.stalled = True
            self.n_stalls += 1
            self.t_start = self._t_gap
            return "start"
        return None


__all__ = ["StallDetector"]
