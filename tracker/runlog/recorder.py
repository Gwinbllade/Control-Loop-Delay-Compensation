"""Збирає рядок frames.csv і події з одного кроку конвеєра.

Цикл обробки (main.py) викликає лише record() після кожного кадру, а
також frame_dropped(), home(), close(). Уся логіка полів і подій -- тут,
щоб не розмазувати її по циклу і не чіпати регулятор.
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
            # Слухачі драйвера: виміряні кути, echo команд, події зв'язку.
            driver.sample_listener = logger.servo
            driver.echo_listener = logger.echo
            driver.event_listener = lambda type_, details: logger.event(type_, details)

    def start(self):
        self.log.event("mode_switch", f"mode={self._mode} horizon_s={self._horizon}")

    def home(self, details):
        self.log.event("home", details)

    def frame_dropped(self, t):
        self.log.event("frame_drop", "кадр не прочитано", t)

    def record(self, times, detections, detection, target, predictor, controller, ctx=None):
        """times: t_cap, t_det_start, t_det_end, t_est_end (clock.now()); ctx -- FrameContext кадру."""
        log = self.log
        idx = self.frame_idx
        self.frame_idx += 1
        t_cap = times["t_cap"]

        # Еталон від симуляції (якщо джерело кадрів його дає).
        truth = getattr(self._camera, "last_truth", None)
        if truth is not None:
            log.truth(truth)

        # Пропуски кадрів: проміжок помітно більший за звичайний період.
        if self._last_t_cap is not None:
            gap = t_cap - self._last_t_cap
            if len(self._periods) >= 10 and gap > 1.5 * median(self._periods):
                log.event("frame_drop", f"проміжок {gap * 1000:.1f} мс", t_cap)
            self._periods.append(gap)
        self._last_t_cap = t_cap

        # Втрата і повторне захоплення цілі (як у EmaPredictor: MAX_MISSED_FRAMES).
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
                log.event("light_change", f"яскравість {ctx.luma:.0f}", t_cap)
        if detection is not None:
            row["weak"] = int(detection.weak)

        # Кути приводів на момент зйомки кадру (та сама поправка, що в регуляторі).
        t_theta = t_cap - config.CAMERA_DELAY_S
        theta = self._driver.angles_at(t_theta)
        row["t_theta"] = t_theta
        if theta is not None:
            row["theta_p_meas"], row["theta_t_meas"] = theta

        # Кутове відхилення цілі від оптичної осі в кутах серво (за сирою детекцією,
        # без мертвої зони). Для pan -- з поправкою на нахил камери, як у регуляторі.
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

        # Оцінка швидкості і прогноз -- якщо предиктор їх дає (поточний EmaPredictor ні).
        omega = getattr(predictor, "omega", None)
        if omega is not None:
            row["omega_p"], row["omega_t"] = omega
        phi_pred = getattr(predictor, "phi_pred", None)
        if phi_pred is not None:
            row["phi_pred_p"], row["phi_pred_t"] = phi_pred

        # Команда, надіслана на цьому кадрі (драйвер не шле дублікати і частіше SEND_INTERVAL_S).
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
            self.log.extra_runtime["camera_duplicates"] = dup  # відкинуті повтори кадрів (FrameDeduper)
        if self._periods:
            self.log.extra_runtime["frames"] = self.frame_idx
            self.log.extra_runtime["median_frame_period_s"] = median(self._periods)
        sync = getattr(self._driver, "sync", None)
        if sync is not None:
            # drift_ppm, n_bins, span_s, rtt_min_s, n_updates, n_resets, last_update_age_s
            # (last_update_age_s > кількох секунд -- синхронізація не оновлювалась, див. ClockSync)
            self.log.extra_runtime["clock_sync"] = sync.stats(clock.now())
