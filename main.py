import argparse

import cv2

from tracker import clock
from tracker.pipeline import PipelineOptions, build_pipeline, draw_overlay
from tracker.runlog import finish_run_logging, run_config, start_run_logging
from tracker.sim import settings as sim_settings

# Режими наведення з ТЗ експериментів. Реалізовано лише reactive (без прогнозу).
MODES = ("reactive", "pred_img", "pred_ang")
IMPLEMENTED_MODES = ("reactive",)
FILTERS = ("ema", "ab", "kalman")
IMPLEMENTED_FILTERS = ("ema",)


def parse_resolution(text):
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("роздільність у форматі WxH, напр. 640x480")
    return w, h


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Трекінг червоної цілі pan-tilt камерою (реальною або віртуальною)")
    parser.add_argument("--source", choices=["camera", "sim"], default="camera",
                        help="Джерело кадрів: USB-камера або віртуальна сцена")
    parser.add_argument("--driver", choices=["serial", "virtual"], default="serial",
                        help="Серво: Arduino по Serial або віртуальна модель")
    parser.add_argument("--port", help="Serial-порт Arduino, напр. COM5 (обов'язковий для --driver serial)")
    parser.add_argument("--camera", type=int, default=0, help="Індекс USB-камери")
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

    exp = parser.add_argument_group("експеримент і логування (docs/METRICS.md)")
    exp.add_argument("--mode", choices=MODES, default="reactive", help="Режим наведення")
    exp.add_argument("--horizon", type=float, default=0.0, help="Горизонт прогнозу, с")
    exp.add_argument("--filter", choices=FILTERS, default="ema", help="Фільтр оцінки стану")
    exp.add_argument("--filter-q", type=float, default=None, help="Параметр q фільтра (для config.json)")
    exp.add_argument("--filter-r", type=float, default=None, help="Параметр R фільтра (для config.json)")
    exp.add_argument("--repeat", type=int, default=None, help="Номер повтору в серії")
    exp.add_argument("--run-id", default=None, help="Назва прогону; за замовчуванням дата_сценарій_режим_rN")
    exp.add_argument("--runs-dir", default="runs", help="Куди писати прогони")
    exp.add_argument("--no-log", action="store_true", help="Не писати файли прогону")
    exp.add_argument("--duration", type=float, default=None, help="Зупинитися через стільки секунд")
    exp.add_argument("--no-display", action="store_true", help="Без вікна відео (серії експериментів)")
    exp.add_argument("--note", default="", help="Довільна примітка в config.json")
    args = parser.parse_args(argv)

    if args.driver == "serial" and not args.port:
        parser.error("--port обов'язковий для --driver serial")
    if args.mode not in IMPLEMENTED_MODES:
        parser.error(f"режим {args.mode} ще не реалізовано (є: {', '.join(IMPLEMENTED_MODES)})")
    if args.filter not in IMPLEMENTED_FILTERS:
        parser.error(f"фільтр {args.filter} ще не реалізовано (є: {', '.join(IMPLEMENTED_FILTERS)})")
    if args.source == "sim" and args.scenario is None:
        args.scenario = sim_settings.DEFAULT_SCENARIO
    return args


def main(argv=None):
    args = parse_args(argv)

    from tracker.sim import SimParams
    sim_params = SimParams(width=args.sim_res[0], height=args.sim_res[1], hfov_deg=args.sim_hfov,
                           distance_m=args.sim_distance, speed_m_s=args.sim_speed,
                           height_m=args.sim_height, target_size_m=args.target_size,
                           latency_s=args.sim_latency)
    opts = PipelineOptions(source=args.source, driver=args.driver, port=args.port,
                           camera_index=args.camera, calibrate=args.calibrate,
                           scenario=args.scenario or sim_settings.DEFAULT_SCENARIO, sim_params=sim_params)

    # Компоненти конвеєра (камера, детектор, предиктор, драйвер, контролер)
    # створює build_pipeline -- кожен можна замінити іншою реалізацією
    # того самого інтерфейсу (напр. YoloDetector замість RedBlobDetector).
    pipeline = build_pipeline(opts)
    camera, driver = pipeline.camera, pipeline.driver

    logger = None
    try:
        if not args.no_log:
            cfg = run_config(pipeline, source=args.source, driver=args.driver, mode=args.mode,
                             horizon_s=args.horizon, scenario=args.scenario, repeat=args.repeat,
                             filter_name=args.filter, filter_q=args.filter_q, filter_r=args.filter_r,
                             sim_params=sim_params if args.source == "sim" else None, port=args.port,
                             camera_index=args.camera if args.source == "camera" else None,
                             duration_s=args.duration, note=args.note)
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
                             state["pan"], state["tilt"], state["measured"])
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
