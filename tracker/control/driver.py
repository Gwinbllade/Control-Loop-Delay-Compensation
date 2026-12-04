"""Servo drivers: how to physically deliver the angles to the pan-tilt."""

import math
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from typing import Optional, Tuple

import serial

from .. import clock, config
from .clocksync import ClockSync
from .glitch import AngleGate
from .stall import StallDetector


class ServoDriver(ABC):
    """Actuator interface: receives absolute angles in degrees.

    Optional attributes for logging (see tracker/runlog):
      sample_listener(dict) -- every angle measurement (a servo.csv row);
      echo_listener(cmd_id, t_mcu_us, t_cmd_mcu) -- the command reached the MCU;
      event_listener(type, details) -- driver events (serial_timeout).
    The listeners are called from the driver's background thread.
    """

    sample_listener = None
    echo_listener = None
    event_listener = None

    @abstractmethod
    def move_to(self, pan: float, tilt: float, force: bool = False):
        """force=True -- send immediately, ignoring the rate limit.

        May return (sent, t_sent, cmd_id): whether the command was sent, when
        (clock.now()) and its number for the echo. None -- the driver does not report this.
        """

    def park(self, pan: float, tilt: float) -> None:
        """Slow motion to the given position (home position, exit).

        A driver that cannot move slowly just sends the angles immediately.
        """
        self.move_to(pan, tilt, force=True)

    def angles_at(self, t: float) -> Optional[Tuple[float, float]]:
        """Measured angles (pan, tilt) at moment t (clock.now() time).

        None -- there is no feedback, then the controller assumes the servos
        are already at the commanded angles. A driver without sensors does not override this method.
        """
        return None

    @abstractmethod
    def close(self) -> None:
        ...


def _notify(listener, *args):
    """Calling a logging listener: its error must not stop the driver."""
    if listener is None:
        return
    try:
        listener(*args)
    except Exception as exc:  # noqa: BLE001 -- the log is not more important than control
        print(f"Driver listener error: {exc}")


def _float(text):
    value = float(text)
    return value if math.isfinite(value) else None


class SerialServoDriver(ServoDriver):
    """Arduino with pan_tilt_control.ino: lines "<pan>,<tilt>#<id>\\n" over Serial.

    In a background thread it reads measurements ("A ...") from the Arduino and keeps
    the history of measured angles for the last FEEDBACK_HISTORY_S seconds, and also
    synchronizes the Arduino clock with the PC clock ("T" requests).
    """

    def __init__(self, port, baud=config.SERIAL_BAUD, send_interval=config.SEND_INTERVAL_S,
                 feedback=config.FEEDBACK_ENABLED):
        self._ser = serial.Serial(port, baud, timeout=0.05)
        # Opening the port reboots the Arduino, and everything in the buffer is from the old
        # session (e.g. the "A" stream after another process). The sketch starts after ~1 s, so
        # clearing right after opening does not throw away anything new.
        try:
            self._ser.reset_input_buffer()
        except (serial.SerialException, AttributeError):
            pass
        self._feedback = feedback
        self._send_interval = send_interval
        self._last_send = 0.0
        self._last_sent = None  # last sent angles, so as not to send duplicates
        self._cmd_id = 0

        self._lock = threading.Lock()
        self._write_lock = threading.Lock()  # both the main thread and the reading thread (T) write
        self._history = deque()  # (time of receipt, pan, tilt)
        self._ready = threading.Event()
        self._cal_done = threading.Event()
        self.calibrated = False  # whether the Arduino has a potentiometer calibration
        # Home position from the sketch (HOME_PAN/HOME_TILT, the HOME= field of the READY line) or
        # None (old firmware) -- then build_pipeline takes config.HOME_PAN/HOME_TILT.
        self.home = None
        # Potentiometer glitch filter (glitch.py): the history for angles_at -- from the filtered angles.
        self._gates = (AngleGate(), AngleGate()) if config.FEEDBACK_GLITCH_FILTER else None
        # Servo stall (stall.py): servo_stall / servo_stall_end events, a counter for the test series.
        self._stalls = (StallDetector("pan"), StallDetector("tilt"))
        self.stall_count = 0  # how many times some axis stalled (since the port was opened)

        self.sync = ClockSync(baud, reset_s=config.CLOCK_SYNC_RESET_S)
        self._sync_seq = 0
        self._sync_pending = {}  # seq -> (send time, request length, bytes)
        self._last_sync = 0.0
        # Periodic time requests: enabled at the end of the constructor (after _initial_sync),
        # and NOT by the READY line. Previously they depended on READY, and when READY arrived
        # garbled at startup, the slope stayed 0 for the whole series (drift ~2.5 ms/s in the logs).
        self._sync_active = False
        self._sync_started = None  # clock.now() when the periodic requests were enabled
        self._sync_stale = False  # the "no T replies" warning has already been issued
        self._last_sync_log = 0.0
        self._last_sample = None  # time of the last A line (for the serial_timeout event)
        self._timed_out = False

        self._running = True
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        # Opening the port reboots the Arduino -- wait until the sketch starts.
        if not self._ready.wait(config.SERIAL_BOOT_TIMEOUT_S):
            print("The Arduino did not send READY: check that pan_tilt_control.ino is uploaded. "
                  "Time synchronization and feedback are enabled anyway.")
        self._initial_sync()
        self._sync_started = clock.now()
        self._sync_active = True
        if feedback:
            self._send_line("F1")

    def _initial_sync(self):
        """A series of time requests at startup: gives the offset immediately, and the drift -- from the periodic requests."""
        for _ in range(config.CLOCK_SYNC_INITIAL):
            self._request_time()
            time.sleep(0.01)
        time.sleep(0.1)
        if not self.sync.ready:
            print("The Arduino did not reply to the time request (T): probably an old sketch. "
                  "MCU time in servo.csv will not be converted to PC time.")

    def _next_id(self):
        self._cmd_id = (self._cmd_id + 1) % 100000
        return self._cmd_id

    def move_to(self, pan, tilt, force=False):
        cmd = (round(pan), round(tilt))
        now = clock.now()
        if not force and (cmd == self._last_sent or now - self._last_send < self._send_interval):
            return False, None, None
        cmd_id = self._next_id()
        t_sent = self._send_line(f"{cmd[0]},{cmd[1]}#{cmd_id}")
        self._last_send = now
        self._last_sent = cmd
        return True, t_sent, cmd_id

    def park(self, pan, tilt):
        cmd = (round(pan), round(tilt))
        self._send_line(f"P{cmd[0]},{cmd[1]}#{self._next_id()}")
        # The same angles are not sent with a regular command: it would switch
        # the Arduino to fast motion in the middle of parking.
        self._last_send = clock.now()
        self._last_sent = cmd

    def calibrate(self, timeout=config.CALIBRATION_TIMEOUT_S):
        """Potentiometer calibration on the Arduino. The servos go through their limits in turn.

        Returns True if the calibration succeeded and was saved to EEPROM.
        """
        self._cal_done.clear()
        self._send_line("K")
        if not self._cal_done.wait(timeout):
            raise RuntimeError("The Arduino did not finish the calibration.")
        # After the calibration the Arduino drives home by itself -- the next command must be sent.
        self._last_sent = None
        return self.calibrated

    def angles_at(self, t):
        with self._lock:
            samples = list(self._history)
        if not samples or clock.now() - samples[-1][0] > config.FEEDBACK_TIMEOUT_S:
            return None
        if t >= samples[-1][0]:
            return samples[-1][1], samples[-1][2]
        if t <= samples[0][0]:
            return samples[0][1], samples[0][2]
        # Linear interpolation between two neighboring measurements.
        for i in range(len(samples) - 1, 0, -1):
            t0, pan0, tilt0 = samples[i - 1]
            if t0 <= t:
                t1, pan1, tilt1 = samples[i]
                k = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
                return pan0 + k * (pan1 - pan0), tilt0 + k * (tilt1 - tilt0)
        return None

    def close(self):
        # F0: otherwise the Arduino keeps sending the "A" stream into the closed port, and the next process
        # receives the tails of old lines at startup.
        try:
            self._send_line("F0")
        except serial.SerialException:
            pass
        self._running = False
        self._reader.join(timeout=1.0)
        self._ser.flush()
        self._ser.close()

    @staticmethod
    def _check_limits(line):
        """Compares the angle limits from the sketch (READY line) with config.py."""
        expected = {"PAN": (config.PAN_MIN, config.PAN_MAX),
                    "TILT": (config.TILT_MIN, config.TILT_MAX)}
        for token in line.split()[1:]:
            name, _, value = token.partition("=")
            if name not in expected:
                continue
            try:
                lo, hi = (int(v) for v in value.split("-"))
            except ValueError:
                continue
            if (lo, hi) != expected[name]:
                print(f"Warning: limits of {name} in the sketch are {lo}..{hi}°, while in config.py "
                      f"{expected[name][0]}..{expected[name][1]}°. Make them the same.")

    @staticmethod
    def _parse_home(line):
        """HOME=<pan>,<tilt> from the READY line -> (pan, tilt) or None if the field is missing or garbled."""
        for token in line.split()[1:]:
            name, _, value = token.partition("=")
            if name != "HOME":
                continue
            try:
                pan, tilt = (int(v) for v in value.split(","))
            except ValueError:
                return None
            if not (config.PAN_MIN <= pan <= config.PAN_MAX and config.TILT_MIN <= tilt <= config.TILT_MAX):
                print(f"Warning: the sketch home position {pan}/{tilt}° is outside the config.py limits -- not using it.")
                return None
            return pan, tilt
        return None

    def _send_line(self, line):
        """Sends a line and returns clock.now() after passing it to the port."""
        data = f"{line}\n".encode("ascii")
        with self._write_lock:
            self._ser.write(data)
            return clock.now()

    def _request_time(self):
        self._sync_seq = (self._sync_seq + 1) % 1000
        line = f"T{self._sync_seq}"
        # The send time is taken before write: the request goes right after it.
        with self._write_lock:
            t_send = clock.now()
            self._ser.write(f"{line}\n".encode("ascii"))
        if len(self._sync_pending) > 50:  # replies that did not arrive (old sketch)
            self._sync_pending.clear()
        self._sync_pending[self._sync_seq] = (t_send, len(line) + 1)
        self._last_sync = t_send

    def _read_loop(self):
        buf = b""
        while self._running:
            try:
                data = self._ser.read(self._ser.in_waiting or 1)
            except serial.SerialException:
                break
            now = clock.now()
            self._periodic(now)
            if not data:
                continue
            *lines, buf = (buf + data).split(b"\n")
            if len(buf) > 1024:  # garbage without a line end
                buf = b""
            for raw in lines:
                self._handle_line(raw.decode("utf-8", "replace").strip(), now, len(raw) + 1)

    def _periodic(self, now):
        """Periodic time synchronization and checking whether measurements are coming."""
        if self._sync_active:
            if now - self._last_sync > config.CLOCK_SYNC_PERIOD_S:
                try:
                    self._request_time()
                except serial.SerialException:
                    pass
            self._watch_sync(now)
        if self._last_sample is not None:
            stale = now - self._last_sample > config.FEEDBACK_TIMEOUT_S
            if stale and not self._timed_out:
                self._timed_out = True
                _notify(self.event_listener, "serial_timeout",
                        f"no measurements for {now - self._last_sample:.3f} s")
            elif not stale and self._timed_out:
                self._timed_out = False
                _notify(self.event_listener, "serial_timeout", "measurements restored")

    def _sync_details(self, now, prefix=""):
        s = self.sync.stats(now)
        text = " ".join(f"{k}={v}" for k, v in s.items())
        return f"{prefix} {text}".strip()

    def _watch_sync(self, now):
        """Synchronization watchdog: a warning if T replies do not arrive; the state -- as an event once per CLOCK_SYNC_LOG_S."""
        last = self.sync.last_update
        age = now - (last if last is not None else self._sync_started)
        stale = age > config.CLOCK_SYNC_STALE_S
        if stale and not self._sync_stale:
            self._sync_stale = True
            print(f"Warning: the Arduino has not replied to time requests (T) for {age:.1f} s -- "
                  "MCU time in servo.csv/cmds.csv will drift (fix: tools/resync_servo_time.py).")
            _notify(self.event_listener, "clock_sync", self._sync_details(now, "no T replies:"))
        elif not stale and self._sync_stale:
            self._sync_stale = False
            _notify(self.event_listener, "clock_sync", self._sync_details(now, "T replies restored:"))
        if now - self._last_sync_log >= config.CLOCK_SYNC_LOG_S:
            self._last_sync_log = now
            _notify(self.event_listener, "clock_sync", self._sync_details(now))

    def _on_mcu_reset(self, now, reason):
        """The Arduino rebooted in the middle of operation: the sketch starts with the A stream disabled and drives home."""
        print(f"Warning: the Arduino rebooted ({reason}). Time synchronization starts over.")
        self.sync.reset()
        self._sync_pending.clear()
        self._last_sent = None  # the next angle command must be sent even if it is the same
        _notify(self.event_listener, "mcu_reset", reason)
        if self._feedback:
            try:
                self._send_line("F1")
            except serial.SerialException:
                pass

    @staticmethod
    def _ready_part(line):
        """The part of the line that is the READY message, or None.

        At startup the READY line may be garbled: the Arduino restarts several times
        and cuts off the greeting line, e.g. "…controller rY CAL=1 PAN=0-180 TILT=15-180"
        (GUI series 01.12.2026). Then READY is recognized by the CAL= and PAN= fields.
        """
        pos = line.find("READY")
        if pos >= 0:
            return line[pos:]
        tokens = line.split()
        for i, token in enumerate(tokens):
            if token in ("CAL=0", "CAL=1") and any(t.startswith("PAN=") for t in tokens[i + 1:]):
                return "READY " + " ".join(tokens[i:])
        return None

    def _handle_line(self, line, now, n_bytes):
        if line.startswith("A "):
            self._handle_sample(line[2:], now)
            return
        if line.startswith("T "):
            parts = line.split()
            try:
                seq, t_mcu = int(parts[1]), int(parts[2])
            except (IndexError, ValueError):
                return
            pending = self._sync_pending.pop(seq, None)
            if pending is not None and self.sync.add(pending[0], now, t_mcu, pending[1], n_bytes):
                # The offset jumped (ClockSync has already reset): micros() started from zero. If READY
                # was lost, this is the only sign of a reboot -- the A stream must be enabled again.
                print("Warning: Arduino time jump -- synchronization starts over (reboot?).")
                _notify(self.event_listener, "clock_sync", self._sync_details(now, "reset, MCU time jump:"))
                if self._sync_active and self._feedback:
                    try:
                        self._send_line("F1")
                    except serial.SerialException:
                        pass
            return
        if line.startswith("E "):
            parts = line.split()
            try:
                cmd_id, t_mcu = int(parts[1]), int(parts[2])
            except (IndexError, ValueError):
                return
            _notify(self.echo_listener, cmd_id, t_mcu, self.sync.to_pc(t_mcu))
            return

        if line:
            print(f"[Arduino] {line}")
        ready = self._ready_part(line)
        if ready is not None:
            if not line.startswith("READY"):
                print("The READY line is garbled -- recognized by the CAL=/PAN= fields.")
            self.calibrated = "CAL=1" in ready.split()
            self._check_limits(ready)
            self.home = self._parse_home(ready)
            if self._sync_active:  # the constructor has already finished -- this is a reboot
                self._on_mcu_reset(now, "READY in the middle of operation")
            self._ready.set()
        elif line in ("CAL OK", "CAL FAIL"):
            self.calibrated = line == "CAL OK"
            self._cal_done.set()

    @property
    def stalled(self):
        """Whether some axis is stuck now (the stall may have started before the current run)."""
        return any(d.stalled for d in self._stalls)

    def _check_stall(self, det, cmd, meas, now):
        """Axis stall: an event and a warning at the start, an event with the duration at the end."""
        res = det.update(now, cmd, meas)
        if res == "start":
            self.stall_count += 1
            msg = (f"{det.axis}: command {cmd}°, measured {meas:.1f}°, the shaft stands still "
                   f"{now - det.t_start:.1f} s")
            print(f"Warning: servo {det.axis} is not moving ({msg}). Check the mechanics and the servo power supply.")
            _notify(self.event_listener, "servo_stall", msg)
        elif res == "end":
            t0, t1, c, m = det.last
            _notify(self.event_listener, "servo_stall_end",
                    f"{det.axis}: lasted {t1 - t0:.1f} s, command {c}°, measured {m:.1f}°")

    def _handle_sample(self, body, now):
        """A measurement line: new format (7 fields) or old "pan,tilt"."""
        fields = body.split(",")
        try:
            if len(fields) == 7:
                t_mcu = int(fields[0])
                adc_p, adc_t = _float(fields[1]), _float(fields[2])
                cmd_p, cmd_t = int(fields[3]), int(fields[4])
                pan, tilt = _float(fields[5]), _float(fields[6])
            elif len(fields) == 2:
                t_mcu = adc_p = adc_t = cmd_p = cmd_t = None
                pan, tilt = _float(fields[0]), _float(fields[1])
            else:
                return  # a garbled line
        except ValueError:
            return

        self._last_sample = now
        if pan is not None and tilt is not None and not self.calibrated:
            # Without calibration the sketch sends nan; numbers -- there is a calibration (READY may have been lost).
            self.calibrated = True
        pan_f, tilt_f = pan, tilt
        if self._gates is not None and pan is not None and tilt is not None:
            pan_f = self._gates[0].update(pan, cmd_p, now)
            tilt_f = self._gates[1].update(tilt, cmd_t, now)
        if pan_f is not None and tilt_f is not None:
            with self._lock:
                self._history.append((now, pan_f, tilt_f))
                while now - self._history[0][0] > config.FEEDBACK_HISTORY_S:
                    self._history.popleft()
        for det, cmd, meas in ((self._stalls[0], cmd_p, pan_f), (self._stalls[1], cmd_t, tilt_f)):
            self._check_stall(det, cmd, meas, now)

        if self.sample_listener is not None:
            _notify(self.sample_listener, {
                "t_mcu": t_mcu,
                "t_pc_recv": now,
                "t_mcu_pc": None if t_mcu is None else self.sync.to_pc(t_mcu),
                "theta_p_cmd": cmd_p, "theta_t_cmd": cmd_t,
                "adc_p": adc_p, "adc_t": adc_t,
                "theta_p_meas": pan, "theta_t_meas": tilt,  # raw, as sent by the sketch
                "theta_p_filt": pan_f, "theta_t_filt": tilt_f,  # after the glitch filter (the controller sees them)
            })
