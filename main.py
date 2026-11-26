import argparse

import cv2

from tracker import clock
from tracker.pipeline import PipelineOptions, build_pipeline, draw_overlay
from tracker.sim import settings as sim_settings


def parse_resolution(text):
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("роздільність у форматі WxH, напр. 640x480")
    return w, h


def main():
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
    sim.add_argument("--scenario", choices=sim_settings.SCENARIOS, default=sim_settings.DEFAULT_SCENARIO,
                     help="Траєкторія цілі")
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
    parser.add_argument("--duration", type=float, help="Тривалість роботи, с (потім вихід)")
    parser.add_argument("--no-display", action="store_true", help="Без вікна з відео")
    args = parser.parse_args()
    if args.driver == "serial" and not args.port:
        parser.error("--port обов'язковий для --driver serial")

    from tracker.sim import SimParams
    sim_params = SimParams(width=args.sim_res[0], height=args.sim_res[1], hfov_deg=args.sim_hfov,
                           distance_m=args.sim_distance, speed_m_s=args.sim_speed,
                           height_m=args.sim_height, target_size_m=args.target_size,
                           latency_s=args.sim_latency)
    opts = PipelineOptions(source=args.source, driver=args.driver, port=args.port,
                           camera_index=args.camera, calibrate=args.calibrate,
                           scenario=args.scenario, sim_params=sim_params)

    # Компоненти конвеєра (камера, детектор, предиктор, драйвер, контролер)
    # створює build_pipeline -- кожен можна замінити іншою реалізацією
    # того самого інтерфейсу (напр. YoloDetector замість RedBlobDetector).
    pipeline = build_pipeline(opts)
    camera, driver, controller = pipeline.camera, pipeline.driver, pipeline.controller

    controller.home()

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
        controller.home(wait=False)
        driver.close()
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
