import argparse

import cv2

from tracker import clock, config
from tracker.camera import Camera
from tracker.control import PanTiltController, SerialServoDriver
from tracker.detection import RedBlobDetector, pick_primary
from tracker.prediction import EmaPredictor
from tracker.runlog import NullLogger, RunLogger, TrackingRecorder, make_run_id

# Режими наведення з ТЗ експериментів. Реалізовано лише reactive (без прогнозу).
MODES = ("reactive", "pred_img", "pred_ang")
IMPLEMENTED_MODES = ("reactive",)
FILTERS = ("ema", "ab", "kalman")
IMPLEMENTED_FILTERS = ("ema",)


def draw_overlay(frame, detection, target, pan, tilt, measured):
    if detection is not None:
        x, y, w, h = detection.x, detection.y, detection.w, detection.h
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    if target is not None:
        cv2.circle(frame, (int(target.x), int(target.y)), 4, (0, 0, 255), -1)
    center = (config.FRAME_WIDTH // 2, config.FRAME_HEIGHT // 2)
    cv2.drawMarker(frame, center, (255, 255, 0), cv2.MARKER_CROSS, 16, 1)
    cv2.putText(frame, f"pan={int(pan)} tilt={int(tilt)}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    # Виміряні потенціометрами кути на момент кадру; "--", якщо зворотного зв'язку немає.
    fb = "--" if measured is None else f"{measured[0]:.1f} / {measured[1]:.1f}"
    cv2.putText(frame, f"fb={fb}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Тест pan-tilt без YOLO: трекінг червоної плями")
    parser.add_argument("--port", required=True, help="Serial-порт Arduino, напр. /dev/ttyACM0 або COM5")
    parser.add_argument("--camera", type=int, default=0, help="Індекс USB-камери")
    parser.add_argument("--calibrate", action="store_true",
                        help="Перед стартом відкалібрувати потенціометри серво (серво по черзі проходять свої межі)")

    exp = parser.add_argument_group("експеримент і логування (docs/METRICS.md)")
    exp.add_argument("--mode", choices=MODES, default="reactive", help="Режим наведення")
    exp.add_argument("--horizon", type=float, default=0.0, help="Горизонт прогнозу, с")
    exp.add_argument("--filter", choices=FILTERS, default="ema", help="Фільтр оцінки стану")
    exp.add_argument("--filter-q", type=float, default=None, help="Параметр q фільтра (для config.json)")
    exp.add_argument("--filter-r", type=float, default=None, help="Параметр R фільтра (для config.json)")
    exp.add_argument("--scenario", default=None, help="Сценарій руху цілі (C1..C5, complex); для живого відео -- порожньо")
    exp.add_argument("--repeat", type=int, default=None, help="Номер повтору в серії")
    exp.add_argument("--run-id", default=None, help="Назва прогону; за замовчуванням дата_сценарій_режим_rN")
    exp.add_argument("--runs-dir", default="runs", help="Куди писати прогони")
    exp.add_argument("--no-log", action="store_true", help="Не писати файли прогону")
    exp.add_argument("--duration", type=float, default=None, help="Зупинитися через стільки секунд")
    exp.add_argument("--no-display", action="store_true", help="Без вікна відео (серії експериментів)")
    exp.add_argument("--note", default="", help="Довільна примітка в config.json")
    args = parser.parse_args(argv)

    if args.mode not in IMPLEMENTED_MODES:
        parser.error(f"режим {args.mode} ще не реалізовано (є: {', '.join(IMPLEMENTED_MODES)})")
    if args.filter not in IMPLEMENTED_FILTERS:
        parser.error(f"фільтр {args.filter} ще не реалізовано (є: {', '.join(IMPLEMENTED_FILTERS)})")
    return args


def run_config(args, detector, camera_desc):
    """Параметри прогону для config.json (п. «Загальні вимоги» ТЗ)."""
    return {
        "mode": args.mode, "horizon_s": args.horizon, "scenario": args.scenario, "repeat": args.repeat,
        "filter": {"name": args.filter, "q": args.filter_q, "R": args.filter_r,
                   "alpha": config.POS_SMOOTHING_ALPHA, "max_missed": config.MAX_MISSED_FRAMES},
        "controller": {"K_no_feedback": config.TRACK_GAIN, "K_feedback": config.FB_TRACK_GAIN,
                       "deadzone_px": config.DEADZONE_PX, "max_speed_deg_s": config.MAX_SPEED_DEG_S,
                       "camera_delay_s": config.CAMERA_DELAY_S, "send_interval_s": config.SEND_INTERVAL_S},
        "detector": {"name": type(detector).__name__,
                     "input_size": [config.FRAME_WIDTH, config.FRAME_HEIGHT]},
        "source": camera_desc, "port": args.port, "duration_s": args.duration, "note": args.note,
    }


def main(argv=None):
    args = parse_args(argv)

    # Компоненти конвеєра -- кожен можна замінити іншою реалізацією
    # того самого інтерфейсу (напр. YoloDetector замість RedBlobDetector).
    camera = Camera(args.camera)
    detector = RedBlobDetector()
    predictor = EmaPredictor()
    driver = SerialServoDriver(args.port)
    controller = PanTiltController(driver)

    if args.no_log:
        logger = NullLogger()
    else:
        run_id = args.run_id or make_run_id(args.mode, args.scenario, args.repeat)
        logger = RunLogger(args.runs_dir, run_id, run_config(args, detector, f"camera:{args.camera}"))
        print(f"Прогін: {logger.path}")
    recorder = TrackingRecorder(logger, driver, camera, args.mode, args.horizon)

    if args.calibrate:
        driver.calibrate()
    if not driver.calibrated:
        print("Потенціометри не відкалібровано -- працюю без зворотного зв'язку. "
              "Запустіть з --calibrate.")

    recorder.home("старт")
    controller.home()
    recorder.start()

    t_stop = None if args.duration is None else clock.now() + args.duration
    try:
        while t_stop is None or clock.now() < t_stop:
            frame, t_cap = camera.read()
            if frame is None:
                recorder.frame_dropped(t_cap)
                continue

            t_det_start = clock.now()
            detections = detector.detect(frame, t_cap)
            detection = pick_primary(detections)
            t_det_end = clock.now()
            target = predictor.update(detection, t_cap)
            t_est_end = clock.now()
            pan, tilt = controller.update(target, t_cap)

            recorder.record({"t_cap": t_cap, "t_det_start": t_det_start, "t_det_end": t_det_end,
                             "t_est_end": t_est_end}, detections, detection, target, predictor, controller)

            if not args.no_display:
                draw_overlay(frame, detection, target, pan, tilt, controller.measured)
                cv2.imshow("Pan-tilt tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        # Повертаємо камеру додому перед виходом.
        recorder.home("вихід")
        controller.home(wait=False)
        recorder.close()
        driver.close()
        camera.close()
        logger.close()
        cv2.destroyAllWindows()
        if logger.enabled:
            print(f"Збережено: {logger.path}. Метрики: python analyze.py run {logger.path}")


if __name__ == "__main__":
    main()
