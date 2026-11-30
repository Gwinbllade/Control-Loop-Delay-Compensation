import argparse

import cv2

from tracker import clock
from tracker.detection import DETECTORS
from tracker.pipeline import PipelineOptions, build_pipeline, draw_overlay
from tracker.prediction import implemented_filters, implemented_modes, predictor_for
from tracker.registry import parse_params
from tracker.runlog import finish_run_logging, run_config, start_run_logging
from tracker.selection import SELECTORS
from tracker.sim import settings as sim_settings
from tracker.sim.trajectory import MAX_DISTRACTORS

# Режими наведення і фільтри з ТЗ експериментів плюс усе, що зареєстровано в
# tracker.prediction.PREDICTORS (новий предиктор додає свій режим/фільтр сам).
# Реалізовані -- ті, для яких є предиктор; пару (--mode, --filter) перевіряє parse_args.
IMPLEMENTED_MODES = tuple(implemented_modes())
IMPLEMENTED_FILTERS = tuple(implemented_filters())
MODES = tuple(dict.fromkeys(("reactive", "pred_img", "pred_ang") + IMPLEMENTED_MODES))
FILTERS = tuple(dict.fromkeys(("ema", "ab", "kalman") + IMPLEMENTED_FILTERS))


def parse_resolution(text):
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("роздільність у форматі WxH, напр. 640x480")
    return w, h


def parse_horizon(text):
    """Число секунд або "auto" (розв'язується в parse_args після --runs-dir)."""
    if text.strip().lower() == "auto":
        return "auto"
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("горизонт -- число секунд або auto")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Супровід цілі pan-tilt камерою (реальною або віртуальною)")
    parser.add_argument("--source", choices=["sim", "camera"], default="sim",
                        help="Джерело кадрів: віртуальна сцена (за замовч.) або USB-камера. "
                             "Серво завжди справжні (Arduino)")
    parser.add_argument("--port", required=True, help="Serial-порт Arduino, напр. COM5")
    parser.add_argument("--camera", type=int, default=0, help="Індекс USB-камери")
    parser.add_argument("--camera-delay", type=float, default=None, metavar="С",
                        help="На скільки кадр знято раніше, ніж отримано, с. За замовч. для реальної камери "
                             "REAL_CAMERA_DELAY_S (0.16, оцінка з прогонів: analyze.py camdelay), для симуляції "
                             "CAMERA_DELAY_S (0.05)")
    parser.add_argument("--calibrate", action="store_true",
                        help="Перед стартом відкалібрувати потенціометри серво (серво по черзі проходять свої межі)")

    sim = parser.add_argument_group("симуляція (--source sim)")
    sim.add_argument("--scenario", choices=sim_settings.SCENARIOS, default=None,
                     help=f"Траєкторія цілі (за замовч. {sim_settings.DEFAULT_SCENARIO}); "
                          "для реальної камери -- лише мітка в config.json")
    sim.add_argument("--sim-res", type=parse_resolution, default=sim_settings.DEFAULT_RES,
                     help="Роздільність кадру віртуальної камери, WxH (за замовч. 640x480)")
    sim.add_argument("--sim-hfov", type=float, default=sim_settings.DEFAULT_HFOV_DEG,
                     help="Горизонтальний кут огляду віртуальної камери, °; вертикальний -- з пропорції кадру")
    sim.add_argument("--sim-speed", type=float, default=sim_settings.DEFAULT_SPEED_M_S,
                     help="Середня лінійна швидкість цілі, м/с (C1 не використовує)")
    sim.add_argument("--sim-distance", type=float, default=sim_settings.DEFAULT_DISTANCE_M,
                     help="Середня відстань від установки до цілі, м")
    sim.add_argument("--sim-height", type=float, default=sim_settings.DEFAULT_HEIGHT_M,
                     help="Висота центру траєкторії над землею, м")
    sim.add_argument("--sim-latency", type=float, default=sim_settings.DEFAULT_LATENCY_S,
                     help="Імітована затримка камери, с")
    sim.add_argument("--target-size", type=float, default=sim_settings.DEFAULT_TARGET_SIZE_M,
                     help="Розмах цілі-дрона, м")
    sim.add_argument("--distractors", type=int, choices=range(0, MAX_DISTRACTORS + 1), default=0, metavar="N",
                     help=f"Додаткові червоні дрони-відволікачі, 0..{MAX_DISTRACTORS} (перевірка --selector "
                          "memory, docs/MEMORY.md)")
    sim.add_argument("--distractor-seed", type=int, default=None, metavar="S",
                     help="Випадкова генерація відволікачів з цим seed (різні поведінки, розміри, відтінки, "
                          "блимання); без нього -- фіксований набір (перші 3 -- як у docs/MEMORY.md)")
    sim.add_argument("--sim-video", default=None, metavar="ФАЙЛ",
                     help="360-відео (equirectangular, 2:1) як фон віртуальної камери замість 3D-сцени "
                          "(docs/VIDEO360.md)")
    sim.add_argument("--sim-video-target", choices=["drone", "video"], default="drone",
                     help="Ціль: drone -- віртуальний дрон за --scenario поверх відео (за замовч.); "
                          "video -- об'єкт у самому відео (детектори людей/облич дозволені)")
    sim.add_argument("--sim-video-truth", default=None, metavar="CSV",
                     help="Розмітка цілі у відео для --sim-video-target video: t або frame, lon_deg/lat_deg "
                          "або u_px/v_px, visible; без неї phi_ref порожній")
    sim.add_argument("--sim-video-yaw", type=float, default=0.0, metavar="°",
                     help="Куди дивиться «перед» відео (центр панорами): yaw світу, додатний -- ліворуч; "
                          "0 -- домашня позиція симуляції")
    sim.add_argument("--sim-video-pitch", type=float, default=0.0, metavar="°",
                     help="Підняти «перед» відео (вирівнювання горизонту)")
    sim.add_argument("--sim-video-roll", type=float, default=0.0, metavar="°",
                     help="Поворот відео навколо його осі «вперед» (завалений горизонт)")
    sim.add_argument("--sim-video-start", type=float, default=0.0, metavar="С",
                     help="З якої секунди відео починати")
    sim.add_argument("--sim-video-loop", choices=["restart", "pingpong", "off"], default="restart",
                     help="Що в кінці відео: restart -- знову з початку (за замовч.); pingpong -- туди-назад "
                          "(кожен другий повтор у зворотному напрямку); off -- лишається останній кадр")
    sim.add_argument("--sim-video-max-width", type=int, default=None, metavar="PX",
                     help="Зменшити панораму до цієї ширини (8K -- швидше і менше пам'яті)")

    comp = parser.add_argument_group("компоненти конвеєра (реєстри tracker/registry.py)")
    comp.add_argument("--detector", choices=DETECTORS.names(), default="red_blob",
                      help="Детектор: " + "; ".join(f"{n} -- {DETECTORS.meta(n)['title']}"
                                                    for n in DETECTORS.names()))
    comp.add_argument("--detector-param", action="append", default=[], metavar="КЛЮЧ=ЗНАЧЕННЯ",
                      help="Параметр конструктора детектора (можна кілька разів)")
    comp.add_argument("--selector", choices=SELECTORS.names(), default="primary",
                      help="Вибір цілі серед кількох об'єктів: " + "; ".join(
                          f"{n} -- {SELECTORS.meta(n)['title']}" for n in SELECTORS.names()))
    comp.add_argument("--selector-param", action="append", default=[], metavar="КЛЮЧ=ЗНАЧЕННЯ",
                      help="Параметр конструктора селектора (можна кілька разів)")

    exp = parser.add_argument_group("експеримент і логування (docs/METRICS.md)")
    exp.add_argument("--mode", choices=MODES, default="reactive", help="Режим наведення")
    exp.add_argument("--horizon", type=parse_horizon, default=0.0,
                     help="Горизонт прогнозу, с, або auto -- horizon_recommended_s з "
                          "<runs-dir>/_latency/latency.json (analyze.py latency)")
    exp.add_argument("--filter", choices=FILTERS, default="ema", help="Фільтр оцінки стану")
    exp.add_argument("--filter-q", type=float, default=None,
                     help="Параметр q фільтра (передається предиктору як q=, якщо він його приймає)")
    exp.add_argument("--filter-r", type=float, default=None,
                     help="Параметр R фільтра (передається предиктору як r=, якщо він його приймає)")
    exp.add_argument("--predictor-param", action="append", default=[], metavar="КЛЮЧ=ЗНАЧЕННЯ",
                     help="Додатковий параметр конструктора предиктора (можна кілька разів)")
    exp.add_argument("--repeat", type=int, default=None, help="Номер повтору в серії")
    exp.add_argument("--run-id", default=None, help="Назва прогону; за замовчуванням дата_сценарій_режим_rN")
    exp.add_argument("--runs-dir", default="runs", help="Куди писати прогони")
    exp.add_argument("--no-log", action="store_true", help="Не писати файли прогону")
    exp.add_argument("--duration", type=float, default=None, help="Зупинитися через стільки секунд")
    exp.add_argument("--no-display", action="store_true", help="Без вікна відео (серії експериментів)")
    exp.add_argument("--note", default="", help="Довільна примітка в config.json")
    args = parser.parse_args(argv)

    if args.horizon == "auto":
        from tracker.prediction.horizon import recommended_horizon
        try:
            args.horizon, path = recommended_horizon(args.runs_dir)
        except (OSError, KeyError, ValueError) as exc:
            parser.error(str(exc).strip("'\""))
        print(f"Горизонт прогнозу з {path}: {args.horizon:.3f} с")
    if args.mode not in IMPLEMENTED_MODES:
        parser.error(f"режим {args.mode} ще не реалізовано (є: {', '.join(IMPLEMENTED_MODES)})")
    args.predictor = predictor_for(args.mode, args.filter)
    if args.predictor is None:
        parser.error(f"фільтр {args.filter} для режиму {args.mode} ще не реалізовано "
                     f"(є: {', '.join(implemented_filters(args.mode))})")
    try:
        args.detector_params = parse_params(args.detector_param)
        args.selector_params = parse_params(args.selector_param)
        args.predictor_params = parse_params(args.predictor_param)
    except ValueError as exc:
        parser.error(str(exc))
    for key, value in (("q", args.filter_q), ("r", args.filter_r)):
        if value is not None:
            args.predictor_params.setdefault(key, value)
    if args.source == "sim" and args.scenario is None:
        args.scenario = sim_settings.DEFAULT_SCENARIO
    if args.sim_video and args.source != "sim":
        parser.error("--sim-video працює лише з --source sim")
    if (args.sim_video_target == "video" or args.sim_video_truth) and not args.sim_video:
        parser.error("--sim-video-target video і --sim-video-truth потребують --sim-video")
    return args


def main(argv=None):
    args = parse_args(argv)

    from tracker.sim import SimParams
    sim_params = SimParams(width=args.sim_res[0], height=args.sim_res[1], hfov_deg=args.sim_hfov,
                           distance_m=args.sim_distance, speed_m_s=args.sim_speed,
                           height_m=args.sim_height, target_size_m=args.target_size,
                           latency_s=args.sim_latency, distractors=args.distractors,
                           distractor_seed=args.distractor_seed, video_path=args.sim_video,
                           video_target=args.sim_video_target, video_truth=args.sim_video_truth,
                           video_yaw_deg=args.sim_video_yaw, video_pitch_deg=args.sim_video_pitch,
                           video_roll_deg=args.sim_video_roll, video_start_s=args.sim_video_start,
                           video_loop=args.sim_video_loop, video_max_width=args.sim_video_max_width)
    opts = PipelineOptions(source=args.source, driver="serial", port=args.port,
                           camera_index=args.camera, calibrate=args.calibrate,
                           scenario=args.scenario or sim_settings.DEFAULT_SCENARIO, sim_params=sim_params,
                           detector=args.detector, detector_params=args.detector_params,
                           selector=args.selector, selector_params=args.selector_params,
                           predictor=args.predictor, predictor_params=args.predictor_params,
                           horizon_s=args.horizon, camera_delay_s=args.camera_delay)

    # Компоненти конвеєра (камера, детектор, предиктор, драйвер, контролер)
    # створює build_pipeline -- кожен можна замінити іншою реалізацією
    # того самого інтерфейсу (напр. YoloDetector замість RedBlobDetector).
    pipeline = build_pipeline(opts)
    camera, driver = pipeline.camera, pipeline.driver

    logger = None
    try:
        if not args.no_log:
            cfg = run_config(pipeline, source=args.source, driver="serial", mode=args.mode,
                             horizon_s=args.horizon, scenario=args.scenario, repeat=args.repeat,
                             filter_name=args.filter, filter_q=args.filter_q, filter_r=args.filter_r,
                             sim_params=sim_params if args.source == "sim" else None, port=args.port,
                             camera_index=args.camera if args.source == "camera" else None,
                             duration_s=args.duration, note=args.note, opts=opts)
            logger = start_run_logging(pipeline, args.runs_dir, cfg, args.run_id)
            print(f"Прогін: {logger.path}")
        pipeline.home(details="старт")
    except BaseException:
        finish_run_logging(pipeline, logger)
        driver.close()
        camera.close()
        raise

    def show(state):
        if args.no_display:
            return True
        # Накладки -- на копії: кадр для детектора не змінюємо.
        frame = draw_overlay(state["frame"], state["detection"], state["target"],
                             state["pan"], state["tilt"], state["measured"], state["detections"],
                             ctx=state["ctx"])
        cv2.imshow("Pan-tilt tracking", frame)
        return (cv2.waitKey(1) & 0xFF) != ord("q")

    start = clock.now()
    try:
        pipeline.run(on_frame=show, duration=args.duration)
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = clock.now() - start
        if elapsed > 0:
            print(f"Оброблено кадрів: {pipeline.frames} за {elapsed:.1f} с "
                  f"({pipeline.frames / elapsed:.1f} кадр/с).")
        # Повертаємо камеру додому перед виходом.
        pipeline.home(wait=False, details="вихід")
        finish_run_logging(pipeline, logger)
        driver.close()
        camera.close()
        cv2.destroyAllWindows()
        if logger is not None:
            print(f"Збережено: {logger.path}. Метрики: python analyze.py run {logger.path}")


if __name__ == "__main__":
    main()
