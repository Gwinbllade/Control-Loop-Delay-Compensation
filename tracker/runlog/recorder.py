"""Builds a frames.csv row and events from one pipeline step.

The processing loop (main.py) only calls record() after each frame, and
also frame_dropped(), home(), close(). All the logic of fields and events is here,
so as not to smear it over the loop and not to touch the controller.
"""

from collections import deque
from statistics import median

from .. import clock, config
from ..geometry import pixel_to_angles


class TrackingRecorder:
    def __init__(self, logger, driver, camera, mode, horizon_s,
                 frame_size=None):
        self.log = logger
        self._driver = driver
        self._camera = camera
        self._mode = mode
        self._horizon = horizon_s
        self._frame_size = frame_size
        self.frame_idx = 0
        self._missed = 0
        self._lost = False
        self._lost_since = None
        self._last_t_cap = None
        self._periods = deque(maxlen=30)

        if logger.enabled:
            # Driver listeners: measured angles, command echoes, link events.
            driver.sample_listener = logger.servo
            driver.echo_listener = logger.echo
            driver.event_listener = lambda type_, details: logger.event(type_, details)

    def start(self):
        self.log.event("mode_switch", f"mode={self._mode} horizon_s={self._horizon}")

    def home(self, details):
        self.log.event("home", details)

    def frame_dropped(self, t):
        self.log.event("frame_drop", "frame not read", t)

    def record(self, times, detections, detection, target, predictor, controller, ctx=None):
        """times: t_cap, t_det_start, t_det_end, t_est_end (clock.now()); ctx -- FrameContext of the frame."""
        log = self.log
        idx = self.frame_idx
        self.frame_idx += 1
        t_cap = times["t_cap"]

        # Ground truth from the simulation (if the frame source provides it).
        truth = getattr(self._camera, "last_truth", None)
        if truth is not None:
            log.truth(truth)

        # Frame drops: the gap is noticeably longer than the usual period.
        if self._last_t_cap is not None:
            gap = t_cap - self._last_t_cap
            if len(self._periods) >= 10 and gap > 1.5 * median(self._periods):
                log.event("frame_drop", f"gap {gap * 1000:.1f} ms", t_cap)
            self._periods.append(gap)
        self._last_t_cap = t_cap

        # Target loss and reacquisition (as in EmaPredictor: MAX_MISSED_FRAMES).
        if detection is None:
            self._missed += 1
            if not self._lost and self._missed > config.MAX_MISSED_FRAMES:
                self._lost = True
                self._lost_since = t_cap
                log.event("target_lost", f"frame={idx}", t_cap)
        else:
            if self._lost:
                log.event("target_reacquired",
                          f"frame={idx} lost_s={t_cap - self._lost_since:.3f}", t_cap)
                self._lost = False
            self._missed = 0

        row = {
            "run_id": log.run_id, "frame_idx": idx, **times,
            "t_cmd_ready": getattr(controller, "t_cmd_ready", None),
            "mode": self._mode, "horizon_s": self._horizon,
            "detected": int(detection is not None), "n_det": len(detections),
            "missed_count": self._missed,
            "cmd_p": controller.pan, "cmd_t": controller.tilt,
            "searching": int(bool(getattr(controller, "searching", False))),
        }
        if ctx is not None and ctx.luma is not None:
            row["luma"] = round(ctx.luma, 1)
            if ctx.light_changed:
                log.event("light_change", f"brightness {ctx.luma:.0f}", t_cap)
        if detection is not None:
            row["weak"] = int(detection.weak)

        # Actuator angles at the moment of capture (the same correction as in the controller).
        t_theta = t_cap - config.CAMERA_DELAY_S
        theta = self._driver.angles_at(t_theta)
        row["t_theta"] = t_theta
        if theta is not None:
            row["theta_p_meas"], row["theta_t_meas"] = theta

        # Angular offset of the target from the optical axis in servo angles (by the raw detection,
        # without the dead zone). For pan -- with the camera tilt correction, as in the controller.
        alpha = beta = None
        if detection is not None:
            u, v = detection.center
            tilt_now = theta[1] if theta is not None else controller.tilt
            alpha, beta = pixel_to_angles(u, v, tilt_now, self._frame_size)
            track_id = detection.track_id if detection.track_id is not None else 1
            row.update(bbox_x=detection.x, bbox_y=detection.y, bbox_w=detection.w,
                       bbox_h=detection.h, conf=detection.confidence, u_px=u, v_px=v,
                       alpha_deg=alpha, beta_deg=beta, track_id=track_id)

        if theta is not None:
            if alpha is not None:
                row["phi_p"], row["phi_t"] = theta[0] + alpha, theta[1] + beta

        # Velocity estimate and prediction -- if the predictor provides them (the current EmaPredictor does not).
        omega = getattr(predictor, "omega", None)
        if omega is not None:
            row["omega_p"], row["omega_t"] = omega
        phi_pred = getattr(predictor, "phi_pred", None)
        if phi_pred is not None:
            row["phi_pred_p"], row["phi_pred_t"] = phi_pred

        # Command sent on this frame (the driver does not send duplicates or more often than SEND_INTERVAL_S).
        send = getattr(controller, "last_send", None)
        if send and send[0]:
            _, t_sent, cmd_id = send
            row["t_cmd_sent"], row["cmd_id"] = t_sent, cmd_id
            log.cmd({"cmd_id": cmd_id, "frame_idx": idx, "t_cmd_ready": row["t_cmd_ready"],
                     "t_cmd_sent": t_sent, "cmd_p": round(controller.pan),
                     "cmd_t": round(controller.tilt)})
        log.frame(row)

    def close(self):
        dup = getattr(self._camera, "duplicates", None)
        if dup is not None:
            self.log.extra_runtime["camera_duplicates"] = dup  # discarded frame repeats (FrameDeduper)
        if self._periods:
            self.log.extra_runtime["frames"] = self.frame_idx
            self.log.extra_runtime["median_frame_period_s"] = median(self._periods)
        sync = getattr(self._driver, "sync", None)
        if sync is not None:
            # drift_ppm, n_bins, span_s, rtt_min_s, n_updates, n_resets, last_update_age_s
            # (last_update_age_s > a few seconds -- the synchronization was not updated, see ClockSync)
            self.log.extra_runtime["clock_sync"] = sync.stats(clock.now())
