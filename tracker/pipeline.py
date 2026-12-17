"""Frame processing pipeline and component assembly (shared by main.py and gui.py)."""

from dataclasses import dataclass, field
from typing import Optional

import cv2

from . import clock, config
from .lighting import LightMonitor, frame_luma
from .models import FrameContext

# CAMERA_DELAY_S from config.py -- for the simulation; the real camera -- REAL_CAMERA_DELAY_S (build_pipeline).
_SIM_CAMERA_DELAY_S = config.CAMERA_DELAY_S


class TrackingPipeline:
    """One frame: Camera -> Detector -> TargetSelector -> Predictor -> PanTiltController.

    The camera is any object with read() -> (frame | None, t_cap) and close():
    tracker.camera.Camera or tracker.sim.SimCamera. selector=None --
    PrimarySelector (the largest/most confident object, no memory).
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
        # tracker.runlog.TrackingRecorder or None -- then the run is not recorded.
        self.recorder = recorder
        self.frames = 0
        self.light = LightMonitor()  # abrupt lighting changes (FrameContext.light_t)

    def context(self, frame, t_cap):
        """FrameContext of the frame: measured camera angle at the moment of capture, commanded angles, size."""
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
        """Processes one frame. Returns a state dict or None if the frame was not read.

        Keys: frame (the frame without overlays -- the detector saw it), detections
        (all objects), detection (chosen by the selector), target, pan, tilt
        (commanded angles), measured (measured at the frame moment or None), t_cap
        (frame time), truth (SimCamera.last_truth or None), ctx (FrameContext).
        """
        frame, t_cap = self.camera.read()
        if frame is None:
            if self.recorder is not None:
                self.recorder.frame_dropped(t_cap)
            return None
        # Timestamps of the stages -- for the latency components (docs/METRICS.md).
        # τ_det covers detection and target selection.
        t_det_start = clock.now()
        ctx = self.context(frame, t_cap)
        detections = self.detector.detect(frame, t_cap)
        detection = self.selector.select(detections, frame, t_cap, ctx)
        t_det_end = clock.now()
        # Weak detections (Detection.weak) -- only candidates for continuing the target: in the log and
        # on screen -- the strong ones plus the chosen one if it is weak.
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
                "searching": getattr(self.controller, "searching", False),
                "truth": getattr(self.camera, "last_truth", None), "ctx": ctx}

    def home(self, wait=True, details=""):
        """Home position (controller.home) with a home event in the log."""
        if self.recorder is not None:
            self.recorder.home(details)
        self.controller.home(wait=wait)

    def run(self, stop_event=None, on_frame=None, duration=None):
        """Loop until stop_event, for duration seconds or until on_frame(state) returns False."""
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


def draw_overlay(frame, detection, target, pan, tilt, measured, detections=None, ctx=None, searching=False):
    """Returns a COPY of the frame with overlays; the frame itself (detector input) is not changed.

    Thin yellow boxes -- other detections (detections), thick green --
    the chosen target (with the class label and track_id, if present; orange with the label "weak" --
    a weak detection accepted as a continuation of the target), red dot -- the predictor's
    target, light blue cross -- the frame center, text -- commanded and measured angles,
    and after an abrupt lighting change (ctx.light_recent()) -- "light is changing";
    searching -- the camera is searching for a lost target ("radar" search).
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
    # Angles measured by the potentiometers at the frame moment; "--" if there is no feedback.
    fb = "--" if measured is None else f"{measured[0]:.1f} / {measured[1]:.1f}"
    cv2.putText(out, f"fb={fb}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if ctx is not None and ctx.light_recent():
    # In Latin letters: the Hershey fonts in OpenCV have no Cyrillic.
        cv2.putText(out, f"light change (luma {ctx.luma:.0f}) - holding target", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 160, 255), 1)
    if searching:
        cv2.putText(out, "SEARCH: target lost, scanning", (10, out.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    return out


@dataclass
class PipelineOptions:
    """What to assemble: frame source, servo driver, simulation parameters."""

    source: str = "camera"  # "camera" | "sim"
    # "serial" -- real servos (Arduino); main.py and the GUI have no other options.
    # "virtual" -- a servo model, only for automatic checks without hardware (scripts).
    driver: str = "serial"
    port: Optional[str] = None
    camera_index: int = 0
    calibrate: bool = False
    scenario: str = "complex"
    sim_params: object = None  # tracker.sim.SimParams; None -- defaults
    # Pipeline components -- names in the registries (tracker.registry) and constructor parameters.
    detector: str = "red_blob"
    detector_params: dict = field(default_factory=dict)
    selector: str = "primary"
    selector_params: dict = field(default_factory=dict)
    predictor: str = "ema"
    predictor_params: dict = field(default_factory=dict)
    horizon_s: float = 0.0  # prediction horizon, s (FrameContext.horizon_s)
    # How much earlier the frame was taken than received (config.CAMERA_DELAY_S), s; None -- for the real
    # camera REAL_CAMERA_DELAY_S, for the simulation CAMERA_DELAY_S from config.py (= --sim-latency by default).
    camera_delay_s: Optional[float] = None
    # "Radar" search for a lost target (tracker/control/search.py); None -- config.SEARCH_ENABLED.
    search: Optional[bool] = None
    # PanTiltController parameters: ki (PI controller), feedback (False -- without potentiometers).
    controller_params: dict = field(default_factory=dict)


def _warn_unreachable(scenario, params, log):
    """Warns if the trajectory requires servo angles outside PAN/TILT_MIN..MAX.

    E.g. a target below the horizon: tilt 180° (horizon) is already the TILT_MAX limit.
    """
    from .sim import make_trajectory
    from .sim.trajectory import reachable_range
    traj = make_trajectory(scenario, distance=params.distance_m, speed=params.speed_m_s,
                           height=params.height_m)
    p_lo, p_hi, t_lo, t_hi = reachable_range(traj)
    if (p_lo < config.PAN_MIN or p_hi > config.PAN_MAX
            or t_lo < config.TILT_MIN or t_hi > config.TILT_MAX):
        log(f"Увага: траєкторії {scenario} потрібні pan {p_lo:.0f}..{p_hi:.0f}°, tilt {t_lo:.0f}..{t_hi:.0f}°, "
            f"а межі серво — pan {config.PAN_MIN}..{config.PAN_MAX}°, tilt {config.TILT_MIN}..{config.TILT_MAX}°. "
            "Частину шляху камера не досягне (ціль нижче горизонту — збільште висоту траєкторії).")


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
    """Creates the components and returns a TrackingPipeline (with fields camera, driver, controller).

    driver -- an already opened servo driver (series of runs, GUI test mode): it is not created
    again and not closed here on error (opening the port reboots the Arduino for 2–4 s).

    For the simulation it first writes the resolution and field of view of the virtual
    camera into tracker.config (settings.apply_camera_config) -- before creating
    the controller; frame_size is passed to the controller explicitly. The home position in
    the simulation is settings.SIM_HOME (camera at the horizon); with the real camera --
    the one in the Arduino sketch (SerialServoDriver.home from the READY line), otherwise
    config.HOME_PAN/HOME_TILT.
    If something was not created, what is already opened is closed.
    """
    from .control import PanTiltController, SerialServoDriver
    from .detection import DETECTORS
    from .prediction import PREDICTORS
    from .selection import SELECTORS

    from .sim import SimParams, settings as sim_settings

    sim = opts.source == "sim"
    params = opts.sim_params or SimParams()
    # Camera latency -- before creating the predictor (it reads it in the constructor) and the controller.
    if opts.camera_delay_s is not None:
        config.CAMERA_DELAY_S = float(opts.camera_delay_s)
    else:
        config.CAMERA_DELAY_S = _SIM_CAMERA_DELAY_S if sim else config.REAL_CAMERA_DELAY_S
    if not sim:
        log(f"Затримка камери: {config.CAMERA_DELAY_S * 1000:.0f} мс (перевірте за тестами: "
            "python analyze.py camdelay runs/<тест>).")
    home = (config.HOME_PAN, config.HOME_TILT)
    if sim or opts.driver == "virtual":
        home = sim_settings.SIM_HOME
    if sim:
        sim_settings.apply_camera_config(params.width, params.height, params.hfov_deg)
        if not params.video_is_target:  # ціль з 360-відео рухається не за сценарієм
            _warn_unreachable(opts.scenario, params, log)
    else:
        sim_settings.restore_camera_config()  # after a previous simulation run (GUI)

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
                raise ValueError("The serial driver requires a COM port (--port).")
            driver = SerialServoDriver(opts.port)
            # Home position of the real rig -- from the sketch (HOME_PAN/HOME_TILT in
            # pan_tilt_control.ino, the HOME= field of the READY line): the sketch drives there by itself on
            # power-up, and home() must not move the camera elsewhere. The simulation keeps
            # SIM_HOME: the scenario trajectories start from this direction.
            if not sim:
                if driver.home is not None:
                    home = driver.home
                    log(f"Домашня позиція зі скетча Arduino: pan {home[0]}°, tilt {home[1]}°.")
                else:
                    log(f"Скетч не повідомив домашню позицію (HOME= у READY) — беру з config.py: "
                        f"pan {home[0]}°, tilt {home[1]}°. Залийте свіжий pan_tilt_control.ino.")
        if sim:
            from .sim import SimCamera
            camera = SimCamera(driver, opts.scenario, params, home=home)
            if camera.video is not None:
                _log_video(camera, params, log)

        # Pipeline components -- from the registries by name (a new detector, selector
        # or predictor -- a new file in the corresponding package, see tracker/registry.py).
        # A target from 360 video is a real object: people/face detectors make sense there.
        if sim and not params.video_is_target and not DETECTORS.meta(opts.detector).get("sim_ok", True):
            log(f"Увага: детектор {DETECTORS.meta(opts.detector)['title']} призначений для реальної "
                "камери; у симуляції цілі для нього немає.")
        detector = DETECTORS.create(opts.detector, **opts.detector_params)
        selector = SELECTORS.create(opts.selector, **opts.selector_params)
        predictor = PREDICTORS.create(opts.predictor, **opts.predictor_params)
        controller = PanTiltController(driver, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT),
                                       home=home, search=opts.search, **opts.controller_params)

        if opts.calibrate and own_driver and hasattr(driver, "calibrate"):
            driver.calibrate()
        if own_driver and not getattr(driver, "calibrated", False):
            log("Потенціометри не відкалібровано — робота без зворотного зв'язку. "
                "Запустіть з --calibrate.")
    except BaseException:
        if driver is not None and own_driver:
            driver.close()
        if camera is not None:
            camera.close()
        raise
    return TrackingPipeline(camera, detector, predictor, controller, driver, selector=selector,
                            horizon_s=opts.horizon_s)
