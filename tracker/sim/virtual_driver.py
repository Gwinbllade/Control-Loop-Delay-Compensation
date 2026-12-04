"""Virtual servos with potentiometers -- a replacement for SerialServoDriver without hardware."""

import random
import threading
import time
from collections import deque

from .. import clock, config
from ..control.driver import ServoDriver
from . import settings


class _Axis:
    """Model of one axis: transport delay -> speed limit -> first-order inertia."""

    def __init__(self, angle, lo, hi):
        self.angle = float(angle)  # true shaft angle
        self.lo, self.hi = lo, hi

    def step(self, ref, dt, max_speed, tau):
        ref = min(max(ref, self.lo), self.hi)
        speed = (ref - self.angle) / tau
        speed = min(max(speed, -max_speed), max_speed)
        new = self.angle + speed * dt
        # Do not overshoot the setpoint over a large dt.
        if (ref - self.angle) * (ref - new) < 0:
            new = ref
        self.angle = min(max(new, self.lo), self.hi)


class VirtualServoDriver(ServoDriver):
    """Pan-tilt without hardware. A background thread simulates the servos at rate_hz.

    move_to behaves like SerialServoDriver: angles are rounded to integers,
    duplicates and commands more often than send_interval are not sent.
    A command reaches the "MCU" after delay_s; then the shaft moves to the setpoint
    with the speed limit max_speed (park -- park_speed) and inertia τ.
    Measured angle = true + Gaussian noise noise_deg.

    angles_at(t) -- measured angles, as in SerialServoDriver (interpolation over
    the history, outside it -- the edge value, None if the thread has stopped).
    true_angles_at(t) -- true angles without noise (for rendering the frame).

    sample_listener -- callable(dict) or None; called on every
    model step (100 Hz) with keys t_mcu (None), t_pc_recv, t_mcu_pc,
    theta_p_cmd, theta_t_cmd (setpoint on the "MCU", i.e. already after the delay),
    adc_p, adc_t (None), theta_p_meas, theta_t_meas.
    """

    def __init__(self, home=(config.HOME_PAN, config.HOME_TILT), send_interval=config.SEND_INTERVAL_S,
                 rate_hz=settings.VSERVO_RATE_HZ, delay_s=settings.VSERVO_DELAY_S,
                 max_speed=settings.VSERVO_MAX_SPEED_DEG_S, park_speed=settings.VSERVO_PARK_SPEED_DEG_S,
                 tau_s=settings.VSERVO_TAU_S, noise_deg=settings.VSERVO_NOISE_DEG, seed=None):
        self.calibrated = True
        self.sample_listener = None
        self._listener_failed = False
        self._send_interval = send_interval
        self._period = 1.0 / rate_hz
        self._delay = delay_s
        self._max_speed, self._park_speed, self._tau = max_speed, park_speed, tau_s
        self._noise = noise_deg
        self._rng = random.Random(seed)

        self._axes = (_Axis(home[0], config.PAN_MIN, config.PAN_MAX),
                      _Axis(home[1], config.TILT_MIN, config.TILT_MAX))
        self._lock = threading.Lock()
        now = clock.now()
        # Commands in transit: (arrival time at the MCU, pan, tilt, slow).
        self._pending = deque()
        self._ref = (float(home[0]), float(home[1]))
        self._slow = False
        self.last_command = (round(home[0]), round(home[1]))  # last sent command
        self._last_send = 0.0
        self._last_sent = None
        # History: (time, true pan, tilt, measured pan, tilt).
        self._history = deque([(now, *self._ref, *self._ref)])

        self._running = True
        self._thread = threading.Thread(target=self._loop, name="VirtualServo", daemon=True)
        self._thread.start()

    # ---- ServoDriver ----
    def move_to(self, pan, tilt, force=False):
        cmd = (round(pan), round(tilt))
        now = clock.now()
        if not force and (cmd == self._last_sent or now - self._last_send < self._send_interval):
            return False, None, None
        self._send(cmd, slow=False, now=now)
        # As SerialServoDriver: (sent, send time, command number) -- for cmds.csv.
        self._cmd_id = getattr(self, "_cmd_id", 0) + 1
        return True, now, self._cmd_id

    def park(self, pan, tilt):
        self._send((round(pan), round(tilt)), slow=True, now=clock.now())

    def angles_at(self, t):
        return self._lookup(t, 3)

    def true_angles_at(self, t):
        return self._lookup(t, 1)

    def close(self):
        self._running = False
        self._thread.join(timeout=1.0)

    # ---- model ----
    def _send(self, cmd, slow, now):
        cmd = (min(max(cmd[0], config.PAN_MIN), config.PAN_MAX),
               min(max(cmd[1], config.TILT_MIN), config.TILT_MAX))
        with self._lock:
            self._pending.append((now + self._delay, cmd[0], cmd[1], slow))
        self._last_send = now
        self._last_sent = cmd
        self.last_command = cmd

    def _lookup(self, t, col):
        with self._lock:
            samples = list(self._history)
        if not samples or not self._running or clock.now() - samples[-1][0] > config.FEEDBACK_TIMEOUT_S:
            return None
        if t >= samples[-1][0]:
            return samples[-1][col], samples[-1][col + 1]
        if t <= samples[0][0]:
            return samples[0][col], samples[0][col + 1]
        lo, hi = 0, len(samples) - 1  # binary search for the neighboring measurements
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if samples[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        t0, t1 = samples[lo][0], samples[hi][0]
        k = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
        return (samples[lo][col] + k * (samples[hi][col] - samples[lo][col]),
                samples[lo][col + 1] + k * (samples[hi][col + 1] - samples[lo][col + 1]))

    def _loop(self):
        last = clock.now()
        next_tick = last + self._period
        while self._running:
            delay = next_tick - clock.now()
            if delay > 0:
                time.sleep(delay)
            now = clock.now()
            next_tick = max(next_tick + self._period, now)
            dt = now - last
            last = now
            with self._lock:
                while self._pending and self._pending[0][0] <= now:
                    _, p, t, slow = self._pending.popleft()
                    self._ref, self._slow = (float(p), float(t)), slow
                ref, slow = self._ref, self._slow
            speed = self._park_speed if slow else self._max_speed
            # Integration step no longer than 5 ms (OS scheduler delays).
            n = max(1, int(dt / 0.005 + 0.999))
            for axis, r in zip(self._axes, ref):
                for _ in range(n):
                    axis.step(r, dt / n, speed, self._tau)
            true_p, true_t = self._axes[0].angle, self._axes[1].angle
            meas_p = true_p + self._rng.gauss(0.0, self._noise)
            meas_t = true_t + self._rng.gauss(0.0, self._noise)
            with self._lock:
                self._history.append((now, true_p, true_t, meas_p, meas_t))
                while now - self._history[0][0] > config.FEEDBACK_HISTORY_S:
                    self._history.popleft()
            listener = self.sample_listener
            if listener is not None:
                try:
                    listener({"t_mcu": None, "t_pc_recv": now, "t_mcu_pc": now,
                              "theta_p_cmd": ref[0], "theta_t_cmd": ref[1],
                              "adc_p": None, "adc_t": None,
                              "theta_p_meas": meas_p, "theta_t_meas": meas_t})
                except Exception as exc:  # a listener error must not stop the model
                    if not self._listener_failed:
                        print(f"sample_listener error (not printed further): {exc!r}")
                    self._listener_failed = True
