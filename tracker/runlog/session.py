"""Увімкнення логування для зібраного конвеєра (спільне для main.py і gui.py)."""

from dataclasses import asdict, is_dataclass

from .. import config
from .recorder import TrackingRecorder
from .run_logger import RunLogger, make_run_id


def run_config(pipeline, *, source, driver, mode="reactive", horizon_s=0.0, scenario=None,
               repeat=None, filter_name="ema", filter_q=None, filter_r=None, sim_params=None,
               port=None, camera_index=None, duration_s=None, note="", opts=None):
    """Параметри прогону для config.json (п. «Загальні вимоги» ТЗ).

    opts -- PipelineOptions: імена компонентів у реєстрах і їхні параметри.
    """
    names = {}
    if opts is not None:
        names = {"detector_key": opts.detector, "detector_params": dict(opts.detector_params),
                 "selector_key": opts.selector, "selector_params": dict(opts.selector_params),
                 "predictor_key": opts.predictor, "predictor_params": dict(opts.predictor_params)}
    return {
        "mode": mode, "horizon_s": horizon_s, "scenario": scenario, "repeat": repeat,
        "filter": {"name": filter_name, "q": filter_q, "R": filter_r,
                   "alpha": config.POS_SMOOTHING_ALPHA, "max_missed": config.MAX_MISSED_FRAMES},
        "controller": {"K_no_feedback": config.TRACK_GAIN, "K_feedback": config.FB_TRACK_GAIN,
                       "deadzone_px": config.DEADZONE_PX, "max_speed_deg_s": config.MAX_SPEED_DEG_S,
                       "camera_delay_s": config.CAMERA_DELAY_S, "send_interval_s": config.SEND_INTERVAL_S,
                       "home": list(getattr(pipeline.controller, "_home", ()))},
        "detector": {"name": type(pipeline.detector).__name__, "key": names.get("detector_key"),
                     "params": names.get("detector_params"),
                     "input_size": [config.FRAME_WIDTH, config.FRAME_HEIGHT]},
        "predictor": type(pipeline.predictor).__name__,
        "predictor_cfg": {"key": names.get("predictor_key"), "params": names.get("predictor_params")},
        "selector": {"name": type(pipeline.selector).__name__, "key": names.get("selector_key"),
                     "params": names.get("selector_params")},
        "source": source, "driver": driver, "port": port, "camera_index": camera_index,
        "sim": asdict(sim_params) if is_dataclass(sim_params) else None,
        "duration_s": duration_s, "note": note,
    }


def start_run_logging(pipeline, runs_dir, run_cfg, run_id=None):
    """Створює RunLogger і TrackingRecorder і під'єднує їх до конвеєра.

    Викликати після build_pipeline (у симуляції config уже містить
    роздільність і кут огляду віртуальної камери -- вони потраплять у
    знімок config.json) і до controller.home(). Повертає logger.
    """
    run_id = run_id or make_run_id(run_cfg.get("mode", "reactive"),
                                   run_cfg.get("scenario"), run_cfg.get("repeat"))
    logger = RunLogger(runs_dir, run_id, run_cfg)
    pipeline.recorder = TrackingRecorder(logger, pipeline.driver, pipeline.camera,
                                         run_cfg.get("mode"), run_cfg.get("horizon_s"),
                                         frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT))
    # Події від компонентів (напр. селектор з пам'яттю: track_locked, track_lost):
    # будь-який компонент з атрибутом event_listener отримує запис у events.csv.
    if logger.enabled:
        for part in (pipeline.detector, pipeline.selector, pipeline.predictor, pipeline.controller):
            if hasattr(part, "event_listener"):
                part.event_listener = lambda type_, details="": logger.event(type_, details)
    pipeline.recorder.start()
    return logger


def finish_run_logging(pipeline, logger):
    """Підсумки прогону (runtime.json) і закриття файлів. Безпечно викликати двічі."""
    if pipeline is not None and pipeline.recorder is not None:
        pipeline.recorder.close()
        pipeline.recorder = None
        for part in (pipeline.detector, pipeline.selector, pipeline.predictor, pipeline.controller):
            if getattr(part, "event_listener", None) is not None:
                part.event_listener = None
    if logger is not None:
        logger.close()
