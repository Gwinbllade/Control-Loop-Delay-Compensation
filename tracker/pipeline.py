"""Конвеєр обробки кадрів і збирання компонентів (спільне для main.py і gui.py)."""

from dataclasses import dataclass, field
from typing import Optional

import cv2

from . import clock, config
from .lighting import LightMonitor, frame_luma
from .models import FrameContext

# CAMERA_DELAY_S з config.py -- для симуляції; реальна камера -- REAL_CAMERA_DELAY_S (build_pipeline).
_SIM_CAMERA_DELAY_S = config.CAMERA_DELAY_S


class TrackingPipeline:
    """Один кадр: Camera -> Detector -> TargetSelector -> Predictor -> PanTiltController.

    Камера -- будь-який об'єкт з read() -> (frame | None, t_cap) і close():
    tracker.camera.Camera або tracker.sim.SimCamera. selector=None --
    PrimarySelector (найбільший/найвпевненіший об'єкт, без пам'яті).
    """

    def __init__(self, camera, detector, predictor, controller, driver=None, recorder=None,
                 selector=None, horizon_s=0.0):
        if selector is None:
            from .selection import PrimarySelector
            selector = PrimarySelector()
        self.camera = camera
        self.detector = detector
        self.selector = selector
        self.predictor = predictor
        self.controller = controller
        self.driver = driver
        self.horizon_s = horizon_s
        # tracker.runlog.TrackingRecorder або None -- тоді прогін не записується.
        self.recorder = recorder
        self.frames = 0
        self.light = LightMonitor()  # різкі зміни освітлення (FrameContext.light_t)

    def context(self, frame, t_cap):
        """FrameContext кадру: виміряний кут камери на момент зйомки, задані кути, розмір."""
        theta = None
        if self.driver is not None:
            theta = self.driver.angles_at(t_cap - config.CAMERA_DELAY_S)
        luma = frame_luma(frame)
        light_t = self.light.update(luma, t_cap)
        return FrameContext(t_cap=t_cap, frame_size=(frame.shape[1], frame.shape[0]), theta=theta,
                            cmd=(self.controller.pan, self.controller.tilt), horizon_s=self.horizon_s,
                            theta_at=getattr(self.driver, "angles_at", None), luma=luma,
                            light_t=light_t, light_changed=self.light.changed)

    def step(self):
        """Обробляє один кадр. Повертає dict стану або None, якщо кадр не прочитано.

        Ключі: frame (кадр без накладок -- його бачив детектор), detections
        (усі об'єкти), detection (обраний селектором), target, pan, tilt
        (задані кути), measured (виміряні на момент кадру або None), t_cap
        (час кадру), truth (SimCamera.last_truth або None), ctx (FrameContext).
        """
        frame, t_cap = self.camera.read()
        if frame is None:
            if self.recorder is not None:
                self.recorder.frame_dropped(t_cap)
            return None
        # Мітки часу етапів -- для складових затримки (docs/METRICS.md).
        # τ_det охоплює детекцію і вибір цілі.
        t_det_start = clock.now()
        ctx = self.context(frame, t_cap)
        detections = self.detector.detect(frame, t_cap)
        detection = self.selector.select(detections, frame, t_cap, ctx)
        t_det_end = clock.now()
        # Слабкі детекції (Detection.weak) -- лише кандидати на продовження цілі: у лозі й
        # на екрані -- сильні плюс обрана, якщо вона слабка.
        if any(d.weak for d in detections):
            detections = [d for d in detections if not d.weak]
            if detection is not None and detection.weak:
                detections.append(detection)
        target = self.predictor.update(detection, t_cap, ctx)
        t_est_end = clock.now()
        pan, tilt = self.controller.update(target, t_cap)
        self.frames += 1
        if self.recorder is not None:
            self.recorder.record({"t_cap": t_cap, "t_det_start": t_det_start, "t_det_end": t_det_end,
                                  "t_est_end": t_est_end}, detections, detection, target,
                                 self.predictor, self.controller, ctx=ctx)
        return {"frame": frame, "detections": detections, "detection": detection, "target": target,
                "pan": pan, "tilt": tilt, "measured": self.controller.measured, "t_cap": t_cap,
                "truth": getattr(self.camera, "last_truth", None), "ctx": ctx}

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


def draw_overlay(frame, detection, target, pan, tilt, measured, detections=None, ctx=None):
    """Повертає КОПІЮ кадру з накладками; сам кадр (вхід детектора) не змінюється.

    Тонкі жовті рамки -- інші детекції (detections), зелена товста --
    обрана ціль (з міткою класу і track_id, якщо є; помаранчева з міткою «слабка» --
    слабка детекція, прийнята як продовження цілі), червона точка -- ціль
    предиктора, блакитний хрестик -- центр кадру, текст -- задані і виміряні кути,
    а після різкої зміни освітлення (ctx.light_recent()) -- «світло змінюється».
    """
    out = frame.copy()
    for d in detections or ():
        if d is not detection:
            cv2.rectangle(out, (d.x, d.y), (d.x + d.w, d.y + d.h), (0, 220, 255), 1)
    if detection is not None:
        x, y, w, h = detection.x, detection.y, detection.w, detection.h
        color = (0, 160, 255) if detection.weak else (0, 255, 0)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        tag = " ".join(t for t in (detection.label,
                                   None if detection.track_id is None else f"#{detection.track_id}",
                                   f"weak {detection.confidence:.2f}" if detection.weak else None) if t)
        if tag:
            cv2.putText(out, tag, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    if target is not None:
        cv2.circle(out, (int(target.x), int(target.y)), 4, (0, 0, 255), -1)
    center = (out.shape[1] // 2, out.shape[0] // 2)
    cv2.drawMarker(out, center, (255, 255, 0), cv2.MARKER_CROSS, 16, 1)
    cv2.putText(out, f"pan={int(pan)} tilt={int(tilt)}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    # Виміряні потенціометрами кути на момент кадру; "--", якщо зворотного зв'язку немає.
    fb = "--" if measured is None else f"{measured[0]:.1f} / {measured[1]:.1f}"
    cv2.putText(out, f"fb={fb}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if ctx is not None and ctx.light_recent():
        # Латиницею: шрифти Hershey в OpenCV не мають кирилиці.
        cv2.putText(out, f"light change (luma {ctx.luma:.0f}) - holding target", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 160, 255), 1)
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
    # Компоненти конвеєра -- імена в реєстрах (tracker.registry) і параметри конструкторів.
    detector: str = "red_blob"
    detector_params: dict = field(default_factory=dict)
    selector: str = "primary"
    selector_params: dict = field(default_factory=dict)
    predictor: str = "ema"
    predictor_params: dict = field(default_factory=dict)
    horizon_s: float = 0.0  # горизонт прогнозу, с (FrameContext.horizon_s)
    # На скільки кадр знято раніше, ніж отримано (config.CAMERA_DELAY_S), с; None -- для реальної
    # камери REAL_CAMERA_DELAY_S, для симуляції CAMERA_DELAY_S з config.py (= --sim-latency за замовч.).
    camera_delay_s: Optional[float] = None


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


def _log_video(camera, params, log):
    """Повідомлення про 360-відео: розмір, частота, режим цілі, чіткість кадру."""
    v = camera.video
    w, h = v.src_size
    dur = f"{v.duration_s:.1f} с" if v.duration_s else "тривалість невідома"
    target = "об'єкт у відео" if params.video_is_target else "віртуальний дрон"
    log(f"360-відео: {w}×{h}, {v.fps:.0f} кадр/с, {dur}; ціль -- {target}"
        + (f", розмітка {camera.truth.path}" if camera.truth is not None else "")
        + (" (без розмітки -- метрики похибки не рахуються)" if params.video_is_target
           and camera.truth is None else "") + ".")
    if v.crop is not None:
        log(f"360-відео: чорні смуги обрізано -- панорама {w}×{h} з кадру {v.file_size[0]}×{v.file_size[1]}.")
    if v.loop == "pingpong":
        need = v.cache_need_mb()
        if need > v.cache_mb:
            log(f"Увага: для повтору «туди-назад» потрібно ~{need / 1024:.1f} ГБ пам'яті під кадри, а кеш "
                f"{v.cache_mb / 1024:.1f} ГБ -- частина зворотного ходу декодуватиметься з перемотуванням "
                "і йтиме ривками. Зменште «Ширину панорами» (--sim-video-max-width) або вкоротіть відео.")
    pano_w = min(w, params.video_max_width) if params.video_max_width else w
    need = params.width / params.hfov_deg  # px/° кадру трекера
    have = pano_w / 360.0  # px/° панорами
    if have < 0.8 * need:
        log(f"Увага: панорама дає {have:.1f} px/°, а кадр {params.width} px з HFOV {params.hfov_deg:.0f}° "
            f"потребує {need:.1f} px/° -- картинка буде розмитою (потрібна ширина ≥ {need * 360:.0f} px).")


def build_pipeline(opts: PipelineOptions, log=print, driver=None):
    """Створює компоненти і повертає TrackingPipeline (з полями camera, driver, controller).

    driver -- уже відкритий драйвер серво (серія прогонів, режим тесту GUI): не створюється
    заново і не закривається тут при помилці (відкриття порту перезавантажує Arduino на 2–4 с).

    Для симуляції спершу записує роздільність і кут огляду віртуальної
    камери в tracker.config (settings.apply_camera_config) -- до створення
    контролера; frame_size контролеру передається явно. Домашня позиція в
    симуляції -- settings.SIM_HOME (камера на горизонт); з реальною камерою --
    та, що в скетчі Arduino (SerialServoDriver.home з рядка READY), інакше
    config.HOME_PAN/HOME_TILT.
    Якщо щось не створилося, уже відкрите закривається.
    """
    from .control import PanTiltController, SerialServoDriver
    from .detection import DETECTORS
    from .prediction import PREDICTORS
    from .selection import SELECTORS

    from .sim import SimParams, settings as sim_settings

    sim = opts.source == "sim"
    params = opts.sim_params or SimParams()
    # Затримка камери -- до створення предиктора (він читає її в конструкторі) і регулятора.
    if opts.camera_delay_s is not None:
        config.CAMERA_DELAY_S = float(opts.camera_delay_s)
    else:
        config.CAMERA_DELAY_S = _SIM_CAMERA_DELAY_S if sim else config.REAL_CAMERA_DELAY_S
    if not sim:
        log(f"Затримка камери: {config.CAMERA_DELAY_S * 1000:.0f} мс (перевірити за прогонами: "
            "python analyze.py camdelay runs/<прогін>).")
    home = (config.HOME_PAN, config.HOME_TILT)
    if sim or opts.driver == "virtual":
        home = sim_settings.SIM_HOME
    if sim:
        sim_settings.apply_camera_config(params.width, params.height, params.hfov_deg)
        if not params.video_is_target:  # ціль з 360-відео рухається не за сценарієм
            _warn_unreachable(opts.scenario, params, log)
    else:
        sim_settings.restore_camera_config()  # після попереднього запуску симуляції (GUI)

    camera = None
    own_driver = driver is None
    try:
        if not sim:
            from .camera import Camera
            camera = Camera(opts.camera_index)
        if not own_driver:
            if getattr(driver, "home", None) is not None and not sim and opts.driver != "virtual":
                home = driver.home
        elif opts.driver == "virtual":
            from .sim import VirtualServoDriver
            driver = VirtualServoDriver(home=home)
        else:
            if not opts.port:
                raise ValueError("Для драйвера serial потрібен COM-порт (--port).")
            driver = SerialServoDriver(opts.port)
            # Домашня позиція реальної установки -- зі скетча (HOME_PAN/HOME_TILT у
            # pan_tilt_control.ino, поле HOME= рядка READY): скетч сам їде туди при
            # ввімкненні, і home() не повинен перевести камеру деінде. Симуляція лишає
            # SIM_HOME: траєкторії сценаріїв починаються з цього напряму.
            if not sim:
                if driver.home is not None:
                    home = driver.home
                    log(f"Домашня позиція зі скетча Arduino: pan {home[0]}°, tilt {home[1]}°.")
                else:
                    log(f"Скетч не повідомив домашню позицію (HOME= у READY) -- беру з config.py: "
                        f"pan {home[0]}°, tilt {home[1]}°. Залийте свіжий pan_tilt_control.ino.")
        if sim:
            from .sim import SimCamera
            camera = SimCamera(driver, opts.scenario, params, home=home)
            if camera.video is not None:
                _log_video(camera, params, log)

        # Компоненти конвеєра -- з реєстрів за іменами (новий детектор, селектор
        # чи предиктор -- новий файл у відповідному пакеті, див. tracker/registry.py).
        # Ціль з 360-відео -- справжні об'єкти: детектори людей/облич там доречні.
        if sim and not params.video_is_target and not DETECTORS.meta(opts.detector).get("sim_ok", True):
            log(f"Увага: детектор {DETECTORS.meta(opts.detector)['title']} розрахований на реальну "
                "камеру; у симуляції цілі для нього немає.")
        detector = DETECTORS.create(opts.detector, **opts.detector_params)
        selector = SELECTORS.create(opts.selector, **opts.selector_params)
        predictor = PREDICTORS.create(opts.predictor, **opts.predictor_params)
        controller = PanTiltController(driver, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT),
                                       home=home)

        if opts.calibrate and own_driver and hasattr(driver, "calibrate"):
            driver.calibrate()
        if own_driver and not getattr(driver, "calibrated", False):
            log("Потенціометри не відкалібровано -- працюю без зворотного зв'язку. "
                "Запустіть з --calibrate.")
    except BaseException:
        if driver is not None and own_driver:
            driver.close()
        if camera is not None:
            camera.close()
        raise
    return TrackingPipeline(camera, detector, predictor, controller, driver, selector=selector,
                            horizon_s=opts.horizon_s)
