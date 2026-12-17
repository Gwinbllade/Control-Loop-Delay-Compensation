"""Offline twin of the real servos, identified from recorded runs (tools/fit_twin.py).

Chain, as on the rig: command -> USB (sampled delay) -> Arduino stepping 1° per 4 ms (20 ms when parking)
-> shaft model (backlash/dead band, transport delay, speed limit, first-order inertia) -> static error
(curve over the angle: potentiometer calibration; plus an offset of the run) + recorded residual (the jerks a smooth model cannot reproduce) -> potentiometer samples every ~10 ms,
delivered to the PC with a sampled delay.

The twin runs in simulated time (clock.VirtualClock) and has no thread: the model is integrated up to
clock.now() whenever the driver is called. As in HIL, the camera renders with the same measured angle the
controller sees (there is no separate "true" angle), so the twin says nothing about how well the
potentiometer matches the real optical axis.
"""

import json
import math
import random
from collections import deque

import numpy as np

from .. import clock, config
from ..control.driver import ServoDriver

SIM_DT = 0.001  # integration step, s
STEP_MS = 4  # STEP_DELAY_MS of the sketch
PARK_MS = 20  # PARK_DELAY_MS of the sketch
RES_CHUNK = 30  # residual chunk length, samples of 10 ms
RES_STATIC = 80  # a command unchanged for this many samples: the shaft has settled, see _Residual
RES_STILL_NOISE = 0.1  # noise after a recorded static episode is over, °
CMD_CHANGE = 0.05  # a smaller command difference between samples is no change, °
RES_SPEED_WIN = 25  # window of the command speed that selects the residual class, samples of 10 ms
RES_BINS = (2.0, 15.0, 40.0, 90.0)  # class edges: command speed, °/s
RES_FADE = 4  # cross-fade between chunks, samples


def speed_class(recent_cmd, dt=0.01):
    """Residual class from the command values of the last RES_SPEED_WIN samples (by the command speed)."""
    if len(recent_cmd) < 2:
        return 0
    total = sum(abs(b - a) for a, b in zip(recent_cmd, recent_cmd[1:]))
    return sum(total / (dt * (len(recent_cmd) - 1)) > edge for edge in RES_BINS)


def respond(params, t, u, y0):
    """Smooth shaft model on a uniform time grid: command u(t) -> angle (used for fitting).

    params = (delay s, tau s, max speed °/s, backlash width °).
    """
    delay, tau, vmax, play = params
    dt = t[1] - t[0]
    ud = np.interp(t - delay, t, u).tolist()
    a = 1.0 - math.exp(-dt / max(tau, 1e-4))
    step, half = vmax * dt, play / 2.0
    x = ref = y0
    out = [0.0] * len(ud)
    for i, v in enumerate(ud):
        if v - ref > half:
            ref = v - half
        elif ref - v > half:
            ref = v + half
        dx = a * (ref - x)
        x += step if dx > step else (-step if dx < -step else dx)
        out[i] = x
    return np.array(out)


class TwinData:
    """Contents of the file written by tools/fit_twin.py."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.meta = json.loads(str(f["meta"]))
            self.params = {ax: tuple(float(v) for v in f[f"params_{ax}"]) for ax in ("p", "t")}
            self.offsets = {ax: f[f"offsets_{ax}"].astype(float) for ax in ("p", "t")}
            self.chunks = {ax: [f[f"res_{ax}_{k}"].astype(float) for k in range(len(RES_BINS) + 1)]
                           for ax in ("p", "t")}
            self.static = {ax: [np.split(f[f"static_{ax}_{d}"].astype(float),
                                         np.cumsum(f[f"static_len_{ax}_{d}"])[:-1]) for d in (0, 1)]
                           for ax in ("p", "t")}
            self.curve = {ax: (f[f"curve_x_{ax}"].astype(float), f[f"curve_y_{ax}"].astype(float))
                          for ax in ("p", "t")}
            self.frame_times = f["frame_times"].astype(float)  # rows (render, processing), s
            self.tx = f["tx"].astype(float)  # command PC -> MCU, s
            self.feedback = f["feedback"].astype(float)  # sample MCU -> PC, s
            self.period = f["period"].astype(float)  # interval between samples, s
        self.path = path


class _Shaft:
    """One axis: the same model as respond(), integrated with SIM_DT."""

    def __init__(self, angle, params):
        delay, tau, vmax, play = params
        self.line = deque([float(angle)] * (int(round(delay / SIM_DT)) + 1))
        self.a = 1.0 - math.exp(-SIM_DT / max(tau, 1e-4))
        self.step_max, self.half = vmax * SIM_DT, play / 2.0
        self.x = self.ref = float(angle)

    def step(self, cmd):
        self.line.append(cmd)
        v = self.line.popleft()
        if v - self.ref > self.half:
            self.ref = v - self.half
        elif self.ref - v > self.half:
            self.ref = v + self.half
        dx = self.a * (self.ref - self.x)
        self.x += max(-self.step_max, min(self.step_max, dx))
        return self.x


class _Residual:
    """Recorded residual of one axis.

    While the command changes (and shortly after) it is replayed in chunks of the same command speed
    class. After RES_STATIC samples without a change the shaft rests at its own static error: one recorded
    static episode (recorded after a change in the same direction) is replayed once and its last level is
    then held. The chunks are stored relative to the direction of the last command change (lag, settling).
    """

    def __init__(self, chunks, static, rng):
        self.chunks, self.static, self.rng = chunks, static, rng
        self.recent = deque(maxlen=RES_SPEED_WIN)
        self.chunk, self.i, self.sign, self.tail, self.last = None, 0, 1.0, 0.0, 0.0
        self.still, self.resting, self.direction = RES_STATIC, False, 1.0

    def next(self, cmd):
        if self.recent and abs(cmd - self.recent[-1]) > CMD_CHANGE:
            self.direction = 1.0 if cmd > self.recent[-1] else -1.0
            self.still = 0
        else:
            self.still += 1
        self.recent.append(cmd)
        resting = self.still >= RES_STATIC
        if self.chunk is None or resting != self.resting or (not resting and self.i >= len(self.chunk)):
            self.resting, self.sign = resting, 1.0 if resting else self.direction
            if resting:
                lib = self.static[int(self.direction > 0)]
                self.chunk = lib[self.rng.randrange(len(lib))]
            else:
                k = speed_class(list(self.recent))
                while not len(self.chunks[k]) and k > 0:  # an empty class -- take the slower one
                    k -= 1
                lib = self.chunks[k]
                self.chunk = lib[self.rng.randrange(len(lib))] if len(lib) else np.zeros(RES_CHUNK)
            self.i, self.tail = 0, self.last
        if self.i < len(self.chunk):
            value = float(self.chunk[self.i]) * self.sign
        else:
            value = float(self.chunk[-1]) * self.sign + self.rng.gauss(0.0, RES_STILL_NOISE)
        if self.i < RES_FADE:
            w = (self.i + 1) / (RES_FADE + 1)
            value = (1 - w) * self.tail + w * value
        self.i += 1
        self.last = value
        return value


class TwinServoDriver(ServoDriver):
    """Pan-tilt twin in simulated time; the interface of SerialServoDriver.

    seed fixes the offsets, residual chunks and delays: runs of different methods with the same seed
    see the same "servo noise" (common random numbers). residual=False -- the smooth model only.
    """

    calibrated = True
    stall_count = 0
    stalled = False

    def __init__(self, data, home, seed=0, send_interval=config.SEND_INTERVAL_S, residual=True):
        self.data = data
        self.rng = random.Random(seed)
        self.sample_listener = self.echo_listener = self.event_listener = None
        self._send_interval = send_interval
        self._t = clock.now()
        cur = [int(round(home[0])), int(round(home[1]))]
        self._cur, self._tgt, self._slow = list(cur), list(cur), False
        self._last_step = self._t
        self._pending = deque()  # (arrival at the MCU, pan, tilt, slow, cmd id)
        self._offset = [float(self.rng.choice(data.offsets[ax])) for ax in ("p", "t")]
        # The shaft starts at the home position: the static offset applies on top of it.
        self._shaft = [_Shaft(cur[i], data.params[ax]) for i, ax in enumerate(("p", "t"))]
        self._res = [_Residual(data.chunks[ax], data.static[ax], self.rng) if residual else None
                     for ax in ("p", "t")]
        self._next_sample = self._t
        self._outbox = deque()  # (t at the PC, sample dict)
        self._history = deque()
        self._last_recv = self._t
        self._closed = False
        self.last_command = tuple(cur)
        self._last_sent, self._last_send, self._cmd_id = None, 0.0, 0
        # First samples are available right away, as after the READY line of the real driver.
        first = [cur[i] + float(np.interp(cur[i], *data.curve[ax])) + self._offset[i]
                 for i, ax in enumerate(("p", "t"))]
        for k in range(3, 0, -1):
            self._history.append((self._t - 0.01 * k, *first))

    # ---- ServoDriver ----
    def move_to(self, pan, tilt, force=False):
        cmd = (round(pan), round(tilt))
        now = clock.now()
        self._advance(now)
        if not force and (cmd == self._last_sent or now - self._last_send < self._send_interval):
            return False, None, None
        return True, now, self._send(cmd, False, now)

    def park(self, pan, tilt):
        now = clock.now()
        self._advance(now)
        self._send((round(pan), round(tilt)), True, now)

    def angles_at(self, t):
        self._advance(clock.now())
        h = self._history
        if self._closed or not h or clock.now() - h[-1][0] > config.FEEDBACK_TIMEOUT_S:
            return None
        if t >= h[-1][0]:
            return h[-1][1], h[-1][2]
        # Queries are recent: search from the newest sample backwards.
        for i in range(len(h) - 2, -1, -1):
            t0, p0, q0 = h[i]
            if t0 <= t:
                t1, p1, q1 = h[i + 1]
                k = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
                return p0 + k * (p1 - p0), q0 + k * (q1 - q0)
        return h[0][1], h[0][2]

    def flush(self):
        """Integrates the model up to now (so that the last samples reach the log)."""
        self._advance(clock.now())

    def close(self):
        if not self._closed:
            self.flush()
            self._closed = True

    # ---- model ----
    def _send(self, cmd, slow, now):
        cmd = (min(max(cmd[0], config.PAN_MIN), config.PAN_MAX),
               min(max(cmd[1], config.TILT_MIN), config.TILT_MAX))
        self._cmd_id += 1
        arrival = now + float(self.rng.choice(self.data.tx))
        if self._pending:
            arrival = max(arrival, self._pending[-1][0])  # the serial line keeps the order
        self._pending.append((arrival, int(cmd[0]), int(cmd[1]), slow, self._cmd_id))
        self._last_send, self._last_sent, self.last_command = now, cmd, cmd
        return self._cmd_id

    def _advance(self, now):
        if self._closed:
            return
        while self._t + SIM_DT <= now:
            self._t += SIM_DT
            t = self._t
            while self._pending and self._pending[0][0] <= t:
                at, p, q, slow, cmd_id = self._pending.popleft()
                self._tgt, self._slow = [p, q], slow
                self._call(self.echo_listener, cmd_id, int(at * 1e6), at)
            if t - self._last_step >= (PARK_MS if self._slow else STEP_MS) / 1000.0 - 1e-9:
                self._last_step = t
                for i in range(2):
                    if self._cur[i] != self._tgt[i]:
                        self._cur[i] += 1 if self._tgt[i] > self._cur[i] else -1
            x = [self._shaft[i].step(self._cur[i]) for i in range(2)]
            if t >= self._next_sample:
                self._next_sample += float(self.rng.choice(self.data.period))
                self._sample(t, x)
        while self._outbox and self._outbox[0][0] <= now:
            t_recv, row = self._outbox.popleft()
            self._history.append((t_recv, row["theta_p_filt"], row["theta_t_filt"]))
            while t_recv - self._history[0][0] > config.FEEDBACK_HISTORY_S:
                self._history.popleft()
            self._call(self.sample_listener, row)

    def _sample(self, t, x):
        meas = []
        for i, (lo, hi) in enumerate(((config.PAN_MIN, config.PAN_MAX), (config.TILT_MIN, config.TILT_MAX))):
            value = x[i] + float(np.interp(x[i], *self.data.curve["pt"[i]])) + self._offset[i]
            if self._res[i] is not None:
                value += self._res[i].next(self._cur[i])
            meas.append(round(min(max(value, lo - 5), hi + 5), 1))
        self._last_recv = max(self._last_recv, t + float(self.rng.choice(self.data.feedback)))
        self._outbox.append((self._last_recv, {
            "t_mcu": int(t * 1e6), "t_pc_recv": self._last_recv, "t_mcu_pc": t,
            "theta_p_cmd": self._cur[0], "theta_t_cmd": self._cur[1], "adc_p": None, "adc_t": None,
            "theta_p_meas": meas[0], "theta_t_meas": meas[1], "theta_p_filt": meas[0], "theta_t_filt": meas[1],
        }))

    def _call(self, listener, *args):
        if listener is None:
            return
        try:
            listener(*args)
        except Exception as exc:  # noqa: BLE001 -- the log is not more important than the model
            print(f"Twin listener error: {exc}")


def add_processing_time(pipeline, data, virtual, seed):
    """Charges the recorded frame costs to the virtual clock: rendering (after the capture) and processing."""
    rng = random.Random(seed ^ 0x5A5A)
    row = [data.frame_times[0]]
    read, detect = pipeline.camera.read, pipeline.detector.detect

    def timed_read():
        result = read()
        row[0] = data.frame_times[rng.randrange(len(data.frame_times))]
        virtual.advance(float(row[0][0]))
        return result

    def timed_detect(frame, timestamp):
        found = detect(frame, timestamp)
        virtual.advance(float(row[0][1]))
        return found

    pipeline.camera.read, pipeline.detector.detect = timed_read, timed_detect
