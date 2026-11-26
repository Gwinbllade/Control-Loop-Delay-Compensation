"""Конвеєр обробки кадрів і збирання компонентів (спільне для main.py і gui.py)."""

from dataclasses import dataclass
from typing import Optional

import cv2

from . import clock, config
from .detection import pick_primary


class TrackingPipeline:
    """Один кадр: Camera -> Detector -> pick_primary -> Predictor -> PanTiltController.

    Камера -- будь-який об'єкт з read() -> (frame | None, t_cap) і close():
    tracker.camera.Camera або tracker.sim.SimCamera.
    """

    def __init__(self, camera, detector, predictor, controller, driver=None, recorder=None):
        self.camera = camera
        self.detector = detector
        self.predictor = predictor
        self.controller = controller
        self.driver = driver
        # tracker.runlog.TrackingRecorder або None -- тоді прогін не записується.
        self.recorder = recorder
        self.frames = 0

    def step(self):
        """Обробляє один кадр. Повертає dict стану або None, якщо кадр не прочитано.

        Ключі: frame (кадр без накладок -- його бачив детектор), detection,
        target, pan, tilt (задані кути), measured (виміряні на момент кадру
        або None), t_cap (час кадру), truth (SimCamera.last_truth або None).
        """
        frame, t_cap = self.camera.read()
        if frame is None:
            if self.recorder is not None:
                self.recorder.frame_dropped(t_cap)
            return None
        # Мітки часу етапів -- для складових затримки (docs/METRICS.md).
        t_det_start = clock.now()
        detections = self.detector.detect(frame, t_cap)
        detection = pick_primary(detections)
        t_det_end = clock.now()
        target = self.predictor.update(detection, t_cap)
        t_est_end = clock.now()
        pan, tilt = self.controller.update(target, t_cap)
        self.frames += 1
        if self.recorder is not None:
            self.recorder.record({"t_cap": t_cap, "t_det_start": t_det_start, "t_det_end": t_det_end,
                                  "t_est_end": t_est_end}, detections, detection, target,
                                 self.predictor, self.controller)
        return {"frame": frame, "detection": detection, "target": target, "pan": pan, "tilt": tilt,
                "measured": self.controller.measured, "t_cap": t_cap,
                "truth": getattr(self.camera, "last_truth", None)}

    def home(self, wait=True, details=""):
        """Домашня позиція (controller.home) з подією home у лозі."""
        if self.recorder is not None:
            self.recorder.home(details)
        self.controller.home(wait=wait)

    def run(self, stop_event=None, on_frame=None, duration=None):
        """Цикл до stop_event, до duration секунд або поки on_frame(state) не поверне False."""
        start = clock.now()
        while stop_event is None or not stop_event.is_set():
            if duration is not None and clock.now() - start >= duration:
                break
            state = self.step()
            if state is None:
                continue
            if on_frame is not None and on_frame(state) is False:
                break
        return self.frames


def draw_overlay(frame, detection, target, pan, tilt, measured):
    """Повертає КОПІЮ кадру з накладками; сам кадр (вхід детектора) не змінюється.

    Зелена рамка -- детекція, червона точка -- ціль предиктора, блакитний
    хрестик -- центр кадру, текст -- задані і виміряні кути.
    """
    out = frame.copy()
    if detection is not None:
        x, y, w, h = detection.x, detection.y, detection.w, detection.h
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
    if target is not None:
        cv2.circle(out, (int(target.x), int(target.y)), 4, (0, 0, 255), -1)
    center = (out.shape[1] // 2, out.shape[0] // 2)
    cv2.drawMarker(out, center, (255, 255, 0), cv2.MARKER_CROSS, 16, 1)
    cv2.putText(out, f"pan={int(pan)} tilt={int(tilt)}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    # Виміряні потенціометрами кути на момент кадру; "--", якщо зворотного зв'язку немає.
    fb = "--" if measured is None else f"{measured[0]:.1f} / {measured[1]:.1f}"
    cv2.putText(out, f"fb={fb}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return out


@dataclass
class PipelineOptions:
    """Що збирати: джерело кадрів, драйвер серво, параметри симуляції."""

    source: str = "camera"  # "camera" | "sim"
    # "serial" -- справжні серво (Arduino); з main.py і GUI інших варіантів немає.
    # "virtual" -- модель серво, лише для автоматичної перевірки без обладнання (скрипти).
    driver: str = "serial"
    port: Optional[str] = None
    camera_index: int = 0
    calibrate: bool = False
    scenario: str = "complex"
    sim_params: object = None  # tracker.sim.SimParams; None -- за замовчуванням


def _warn_unreachable(scenario, params, log):
    """Попереджає, якщо траєкторія потребує кутів серво поза PAN/TILT_MIN..MAX.

    Напр. ціль нижче горизонту: tilt 180° (горизонт) -- це вже межа TILT_MAX.
    """
    from .sim import make_trajectory
    from .sim.trajectory import reachable_range
    traj = make_trajectory(scenario, distance=params.distance_m, speed=params.speed_m_s,
                           height=params.height_m)
    p_lo, p_hi, t_lo, t_hi = reachable_range(traj)
    if (p_lo < config.PAN_MIN or p_hi > config.PAN_MAX
            or t_lo < config.TILT_MIN or t_hi > config.TILT_MAX):
        log(f"Увага: траєкторії {scenario} потрібні pan {p_lo:.0f}..{p_hi:.0f}°, tilt {t_lo:.0f}..{t_hi:.0f}°, "
            f"а межі серво pan {config.PAN_MIN}..{config.PAN_MAX}°, tilt {config.TILT_MIN}..{config.TILT_MAX}°. "
            "Частину шляху камера не дістане (ціль нижче горизонту -- збільште висоту траєкторії).")


def build_pipeline(opts: PipelineOptions, log=print):
    """Створює компоненти і повертає TrackingPipeline (з полями camera, driver, controller).

    Для симуляції спершу записує роздільність і кут огляду віртуальної
    камери в tracker.config (settings.apply_camera_config) -- до створення
    контролера; frame_size контролеру передається явно. Домашня позиція в
    симуляції -- settings.SIM_HOME (камера на горизонт).
    Якщо щось не створилося, уже відкрите закривається.
    """
    from .control import PanTiltController, SerialServoDriver
    from .detection import RedBlobDetector
    from .prediction import EmaPredictor

    from .sim import SimParams, settings as sim_settings

    sim = opts.source == "sim"
    params = opts.sim_params or SimParams()
    home = (config.HOME_PAN, config.HOME_TILT)
    if sim or opts.driver == "virtual":
        home = sim_settings.SIM_HOME
    if sim:
        sim_settings.apply_camera_config(params.width, params.height, params.hfov_deg)
        _warn_unreachable(opts.scenario, params, log)
    else:
        sim_settings.restore_camera_config()  # після попереднього запуску симуляції (GUI)

    camera = driver = None
    try:
        if not sim:
            from .camera import Camera
            camera = Camera(opts.camera_index)
        if opts.driver == "virtual":
            from .sim import VirtualServoDriver
            driver = VirtualServoDriver(home=home)
        else:
            if not opts.port:
                raise ValueError("Для драйвера serial потрібен COM-порт (--port).")
            driver = SerialServoDriver(opts.port)
        if sim:
            from .sim import SimCamera
            camera = SimCamera(driver, opts.scenario, params, home=home)

        # Компоненти конвеєра -- кожен можна замінити іншою реалізацією
        # того самого інтерфейсу (напр. YoloDetector замість RedBlobDetector).
        detector = RedBlobDetector()
        predictor = EmaPredictor()
        controller = PanTiltController(driver, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT),
                                       home=home)

        if opts.calibrate and hasattr(driver, "calibrate"):
            driver.calibrate()
        if not getattr(driver, "calibrated", False):
            log("Потенціометри не відкалібровано -- працюю без зворотного зв'язку. "
                "Запустіть з --calibrate.")
    except BaseException:
        if driver is not None:
            driver.close()
        if camera is not None:
            camera.close()
        raise
    return TrackingPipeline(camera, detector, predictor, controller, driver)
