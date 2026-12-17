"""Pan-tilt controller: target position in the frame -> servo angles."""

from typing import Optional

from .. import clock, config
from ..geometry import pan_scale  # noqa: F401 -- re-export: the function used to be here
from ..models import Target
from .driver import ServoDriver
from .search import RadarSearch


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def apply_deadzone(err, deadzone):
    """Soft dead zone: no control jump at its boundary."""
    if abs(err) <= deadzone:
        return 0.0
    return err - deadzone if err > 0 else err + deadzone


def feedforward(target):
    """Feedforward term by the target velocity: (pan, tilt), °/s.

    The predictor passes the target angular velocity ω in Target.omega_p/omega_t (servo
    scale) and, optionally, its own gain Target.ff_gain; otherwise -- config.FF_GAIN
    (0 by default). The turning speed becomes K·error + k_ff·ω: for a target
    with constant velocity the steady lag ω/K of the proportional controller vanishes.
    The term does not depend on the camera angle, so it does not enter the closed loop
    (stability -- docs/LATENCY_COMPENSATION.md, section 4.6).
    """
    gain = target.ff_gain if target.ff_gain is not None else config.FF_GAIN
    if not gain:
        return 0.0, 0.0
    return (gain * target.omega_p if target.omega_p is not None else 0.0,
            gain * target.omega_t if target.omega_t is not None else 0.0)


class _OffsetEstimator:
    """Static difference "measured - commanded angle" of one axis.

    During motion the servo lags behind the command, and this difference is not static,
    so the estimate is updated only when the servo stands still.
    """

    def __init__(self):
        self.value = 0.0
        self._anchor = None  # the command from which the standstill time is counted
        self._since = 0.0

    def update(self, command, measured_now, measured_before, now):
        if self._anchor is None or abs(command - self._anchor) > config.OFFSET_MOTION_DEG:
            self._anchor, self._since = command, now
            return
        if (now - self._since < config.OFFSET_SETTLE_S
                or abs(measured_now - measured_before) > config.OFFSET_MOTION_DEG):
            return
        self.value = clamp(self.value + config.OFFSET_ALPHA * (measured_now - command - self.value),
                           -config.OFFSET_MAX_DEG, config.OFFSET_MAX_DEG)


class PanTiltController:
    """Pulls the camera so that the target ends up in the center of the frame.

    Knows nothing about detection and prediction -- receives only a Target.

    If the driver returns measured angles (angles_at), the error is computed
    from the real camera position at the moment the frame was taken. Otherwise --
    from the commanded angle, i.e. the servo is assumed to have already arrived.

    Search (search, config.SEARCH_*): if a target that was already seen does not come back for longer than
    SEARCH_DELAY_S, the camera scans the front hemisphere in a serpentine (search.RadarSearch) until
    the predictor gives a Target again. Events search_start / search_found -- via event_listener.
    """

    event_listener = None  # (type, details) -> events.csv; set by start_run_logging

    def __init__(self, driver: ServoDriver,
                 frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT),
                 home=(config.HOME_PAN, config.HOME_TILT), search=None, ki=0.0, feedback=True,
                 ki_limit=60.0):
        """ki -- integral gain, 1/s² (0 -- the proportional controller as before); ki_limit -- the integral term
        contributes at most this much speed, °/s (anti-windup); feedback=False -- ignore the potentiometers
        (the typical cheap tracker: error = offset in the frame, gain TRACK_GAIN)."""
        self._driver = driver
        self.ki, self.ki_limit = float(ki), float(ki_limit)
        self._integral = [0.0, 0.0]
        self._center_x = frame_size[0] / 2
        self._center_y = frame_size[1] / 2
        self._home = home
        self.pan, self.tilt = float(home[0]), float(home[1])
        self.measured = None  # measured (pan, tilt) at the moment of the last frame or None
        self._pan_offset = _OffsetEstimator()
        self._tilt_offset = _OffsetEstimator()
        self._feedback_ok = bool(feedback)  # False -- the feedback is off or was found faulty
        self._use_feedback = bool(feedback)
        self._fault_since = None
        self._last_time = None
        # For logging: when the command was computed and what the driver returned (sent, t_sent, cmd_id).
        self.t_cmd_ready = None
        self.last_send = None
        # Search for a lost target; search=None -- as config.SEARCH_ENABLED.
        enabled = config.SEARCH_ENABLED if search is None else bool(search)
        self._search = RadarSearch() if enabled else None
        self.searching = False  # True -- the camera is searching for the target now (frames.csv: searching)
        self._lost_since = None  # when the target disappeared (None -- visible or not seen yet)
        self._seen = False  # whether the target was seen at least once (no search before its first appearance)
        self._last_dir = 0  # +1/−1: which way in pan the target was moving / where it was last in the frame

    def home(self, wait=True):
        """Slowly drives the camera to the home position; wait -- wait until it arrives."""
        self.pan, self.tilt = float(self._home[0]), float(self._home[1])
        self._driver.park(self.pan, self.tilt)
        if wait:
            self._wait_settled()
        self._last_time = None
        self._integral = [0.0, 0.0]
        self.searching = False
        self._lost_since = None
        self._seen = False

    def _wait_settled(self):
        """Waits until the servos reach the commanded angles, but no longer than HOME_TIMEOUT_S.

        Without feedback it just waits HOME_SETTLE_S.
        """
        # Right after the start the first measurement may not have arrived yet.
        start = clock.now()
        while self._measured_now(clock.now()) is None:
            if clock.now() - start > config.FEEDBACK_TIMEOUT_S:
                clock.sleep(config.HOME_SETTLE_S)
                return
            clock.sleep(0.02)
        deadline = clock.now() + config.HOME_TIMEOUT_S
        while clock.now() < deadline:
            measured = self._measured_now(clock.now())
            if (measured is not None
                    and abs(measured[0] - self.pan) <= config.HOME_TOLERANCE_DEG
                    and abs(measured[1] - self.tilt) <= config.HOME_TOLERANCE_DEG):
                return
            clock.sleep(0.02)
        print("The servos did not reach the home position within HOME_TIMEOUT_S.")

    def _measured_now(self, t):
        return self._driver.angles_at(t) if self._feedback_ok else None

    def _check_feedback(self, now):
        """Updates the static difference and checks whether the feedback can be trusted."""
        measured_now = self._driver.angles_at(now)
        measured_before = self._driver.angles_at(now - 0.1)
        if measured_now is None or measured_before is None:
            return
        self._pan_offset.update(self.pan, measured_now[0], measured_before[0], now)
        self._tilt_offset.update(self.tilt, measured_now[1], measured_before[1], now)

        # Fault: the servo has long been not where it was sent, or the static
        # difference hit OFFSET_MAX_DEG (it stands in the wrong place even when not moving).
        pan_gap = measured_now[0] - self._pan_offset.value - self.pan
        tilt_gap = measured_now[1] - self._tilt_offset.value - self.tilt
        saturated = max(abs(self._pan_offset.value), abs(self._tilt_offset.value)) >= config.OFFSET_MAX_DEG
        if max(abs(pan_gap), abs(tilt_gap)) <= config.FEEDBACK_FAULT_DEG:
            self._fault_since = None
        elif self._fault_since is None:
            self._fault_since = now
        lagging = self._fault_since is not None and now - self._fault_since > config.FEEDBACK_FAULT_S
        if saturated or lagging:
            self._feedback_ok = False
            msg = (f"measured angles {measured_now[0]:.0f}/{measured_now[1]:.0f}° do not match the commanded "
                   f"{self.pan:.0f}/{self.tilt:.0f}°" + (" (static offset at the limit)" if saturated else ""))
            print(f"Feedback disabled: {msg}. Check the A0/A1 wires and recalibrate (--calibrate).")
            # Into events.csv -- so that the run can be marked invalid (analysis/validity.py).
            self._event("feedback_fault", msg)

    def update(self, target: Optional[Target], now: float):
        """One controller step. target=None -- hold the current position."""
        dt = 0.0 if self._last_time is None else min(now - self._last_time, config.MAX_DT_S)
        self._last_time = now
        self.measured = None

        if target is None:
            self._integral = [0.0, 0.0]
            self._search_step(now, dt)
        else:
            self._target_seen(target, now)
            err_x = apply_deadzone(target.x - self._center_x, config.DEADZONE_PX)
            err_y = apply_deadzone(target.y - self._center_y, config.DEADZONE_PX)
            # Target offset from the frame center in degrees of servo rotation.
            # pan_scale: correction for the camera tilt (near and past the zenith).
            off_pan = config.PAN_DIR * err_x * config.DEG_PER_PX_X * pan_scale(self.tilt)
            off_tilt = config.TILT_DIR * err_y * config.DEG_PER_PX_Y

            self.measured = self._measured_now(target.timestamp - config.CAMERA_DELAY_S)
            if self.measured is not None:
                self._check_feedback(now)
                if not self._feedback_ok:
                    self.measured = None
            if self.measured is None:
                # Without feedback: the error is the offset in the frame. It
                # arrives with a delay, so the gain must be small.
                gain = config.TRACK_GAIN
                pan_err, tilt_err = off_pan, off_tilt
            else:
                # With feedback: target angle = camera angle at the moment of capture
                # + offset in the frame. The error is how much remains to it from
                # the commanded angle; the motion the servo has not finished yet is already accounted for.
                # The measured angle is converted to the command scale by subtracting the static difference.
                gain = config.FB_TRACK_GAIN
                pan_err = self.measured[0] - self._pan_offset.value + off_pan - self.pan
                tilt_err = self.measured[1] - self._tilt_offset.value + off_tilt - self.tilt

            # Error in degrees -> turning speed (deg/s) -> step over dt.
            # Depends on real time, not on the number of frames.
            # Target in the dead zone -- the axis stands still, even if the servo has not arrived yet
            # (only the feedforward moves it, if present).
            ff_pan, ff_tilt = feedforward(target)
            if self.ki:
                ff_pan += self._integrate(0, pan_err if err_x else 0.0, dt)
                ff_tilt += self._integrate(1, tilt_err if err_y else 0.0, dt)
            if err_x or ff_pan:
                pan_fb = gain * pan_err if err_x else 0.0
                pan_speed = clamp(pan_fb + ff_pan, -config.MAX_SPEED_DEG_S, config.MAX_SPEED_DEG_S)
                self.pan = clamp(self.pan + pan_speed * dt, config.PAN_MIN, config.PAN_MAX)
            if err_y or ff_tilt:
                tilt_fb = gain * tilt_err if err_y else 0.0
                tilt_speed = clamp(tilt_fb + ff_tilt, -config.MAX_SPEED_DEG_S, config.MAX_SPEED_DEG_S)
                self.tilt = clamp(self.tilt + tilt_speed * dt, config.TILT_MIN, config.TILT_MAX)

        self.t_cmd_ready = clock.now()
        self.last_send = self._driver.move_to(self.pan, self.tilt)
        return self.pan, self.tilt

    # ---- search for a lost target ----
    def _event(self, type_, details=""):
        if self.event_listener is not None:
            try:
                self.event_listener(type_, details)
            except Exception as exc:  # noqa: BLE001 -- the log is not more important than control
                print(f"Controller listener error: {exc}")

    def _integrate(self, axis, err, dt):
        """Integral term of the PI controller, °/s, with the windup limit."""
        lim = self.ki_limit / self.ki
        self._integral[axis] = clamp(self._integral[axis] + err * dt, -lim, lim)
        return self.ki * self._integral[axis]

    def _target_seen(self, target, now):
        """The target is present: end the search and remember where it was moving (the next search starts from there)."""
        if self.searching:
            self.searching = False
            started = self._search.started_at
            lost = 0.0 if self._lost_since is None else now - self._lost_since
            self._event("search_found", f"searched {now - started:.2f} s, target absent {lost:.2f} s, "
                                        f"pan={self.pan:.0f} tilt={self.tilt:.0f}")
        self._lost_since = None
        self._seen = True
        # Side: by the target velocity on the servo scale (TA-IMM-FF), otherwise -- where it is in the frame.
        omega = getattr(target, "omega_p", None)
        if omega is not None and abs(omega) > 5.0:
            self._last_dir = 1 if omega > 0 else -1
        else:
            off = config.PAN_DIR * (target.x - self._center_x)
            if abs(target.x - self._center_x) > config.DEADZONE_PX:
                self._last_dir = 1 if off > 0 else -1

    def _search_step(self, now, dt):
        """No target: stand still for SEARCH_DELAY_S, then -- scan the front hemisphere in a serpentine."""
        if self._search is None or not self._seen:
            return
        if self._lost_since is None:
            self._lost_since = now
            return
        if not self.searching:
            if now - self._lost_since < config.SEARCH_DELAY_S:
                return
            self.searching = True
            self._search.start(self.pan, self.tilt, self._last_dir, now)
            rows = ", ".join(f"{r:.0f}" for r in self._search.rows)
            self._event("search_start", f"target not seen for {now - self._lost_since:.2f} s; pan={self.pan:.0f} "
                                        f"tilt={self.tilt:.0f}, direction {self._last_dir:+d}, tilt bands {rows}")
        pan, tilt = self._search.step(dt)
        self.pan = clamp(pan, config.PAN_MIN, config.PAN_MAX)
        self.tilt = clamp(tilt, config.TILT_MIN, config.TILT_MAX)
