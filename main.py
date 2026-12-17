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
from tracker.sim.trajectory import MAX_SPEED_VAR

# Aiming modes and filters from the experiment spec plus everything registered in
# tracker.prediction.PREDICTORS (a new predictor adds its mode/filter by itself).
# Implemented -- those that have a predictor; the pair (--mode, --filter) is checked by parse_args.
IMPLEMENTED_MODES = tuple(implemented_modes())
IMPLEMENTED_FILTERS = tuple(implemented_filters())
MODES = tuple(dict.fromkeys(("reactive", "pred_img", "pred_ang") + IMPLEMENTED_MODES))
FILTERS = tuple(dict.fromkeys(("ema", "ab", "kalman") + IMPLEMENTED_FILTERS))


def parse_resolution(text):
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("resolution in the format WxH, e.g. 640x480")
    return w, h


def parse_horizon(text):
    """A number of seconds or "auto" (resolved in parse_args after --runs-dir)."""
    if text.strip().lower() == "auto":
        return "auto"
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("horizon -- a number of seconds or auto")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Target tracking with a pan-tilt camera (real or virtual)")
    parser.add_argument("--source", choices=["sim", "camera"], default="sim",
                        help="Frame source: virtual scene (default) or USB camera. "
                             "The servos are always real (Arduino)")
    parser.add_argument("--port", required=True, help="Arduino serial port, e.g. COM5")
    parser.add_argument("--camera", type=int, default=0, help="USB camera index")
    parser.add_argument("--camera-delay", type=float, default=None, metavar="S",
                        help="How much earlier the frame was taken than received, s. Default for the real camera "
                             "REAL_CAMERA_DELAY_S (0.16, estimated from runs: analyze.py camdelay), for the simulation "
                             "CAMERA_DELAY_S (0.05)")
    parser.add_argument("--no-search", action="store_true",
                        help="Do not search for a lost target: the camera stands still until the target appears "
                             "(by default after SEARCH_DELAY_S it scans the front hemisphere in a serpentine, like a radar)")
    parser.add_argument("--calibrate", action="store_true",
                        help="Calibrate the servo potentiometers before the start (the servos go through their limits in turn)")

    sim = parser.add_argument_group("simulation (--source sim)")
    sim.add_argument("--scenario", choices=sim_settings.SCENARIOS, default=None,
                     help=f"Target trajectory (default {sim_settings.DEFAULT_SCENARIO}); "
                          "for the real camera -- only a label in config.json")
    sim.add_argument("--sim-res", type=parse_resolution, default=sim_settings.DEFAULT_RES,
                     help="Frame resolution of the virtual camera, WxH (default 640x480)")
    sim.add_argument("--sim-hfov", type=float, default=sim_settings.DEFAULT_HFOV_DEG,
                     help="Horizontal field of view of the virtual camera, °; vertical -- from the frame aspect ratio")
    sim.add_argument("--sim-speed", type=float, default=sim_settings.DEFAULT_SPEED_M_S,
                     help="Mean linear speed of the target, m/s (C1 does not use it)")
    sim.add_argument("--sim-distance", type=float, default=sim_settings.DEFAULT_DISTANCE_M,
                     help="Mean distance from the rig to the target, m")
    sim.add_argument("--sim-height", type=float, default=sim_settings.DEFAULT_HEIGHT_M,
                     help="Height of the trajectory center above the ground, m")
    sim.add_argument("--sim-latency", type=float, default=sim_settings.DEFAULT_LATENCY_S,
                     help="Simulated camera latency, s")
    sim.add_argument("--target-size", type=float, default=sim_settings.DEFAULT_TARGET_SIZE_M,
                     help="Span of the drone target, m")
    sim.add_argument("--sim-speed-var", type=float, default=0.0, metavar="FRACTION",
                     help=f"Change of the target speed during motion, 0..{MAX_SPEED_VAR:g}: the speed varies within "
                          "--sim-speed·(1 ± fraction) with accelerations and decelerations (default 0 -- constant pace; "
                          "C1 does not use it)")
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

    comp = parser.add_argument_group("pipeline components (registries tracker/registry.py)")
    comp.add_argument("--detector", choices=DETECTORS.names(), default="red_blob",
                      help="Detector: " + "; ".join(f"{n} -- {DETECTORS.meta(n)['title']}"
                                                    for n in DETECTORS.names()))
    comp.add_argument("--detector-param", action="append", default=[], metavar="KEY=VALUE",
                      help="Detector constructor parameter (may be given several times)")
    comp.add_argument("--selector", choices=SELECTORS.names(), default="primary",
                      help="Target choice among several objects: " + "; ".join(
                          f"{n} -- {SELECTORS.meta(n)['title']}" for n in SELECTORS.names()))
    comp.add_argument("--selector-param", action="append", default=[], metavar="KEY=VALUE",
                      help="Selector constructor parameter (may be given several times)")

    exp = parser.add_argument_group("experiment and logging (docs/METRICS.md)")
    exp.add_argument("--mode", choices=MODES, default="reactive", help="Aiming mode")
    exp.add_argument("--horizon", type=parse_horizon, default=0.0,
                     help="Prediction horizon, s, or auto -- horizon_recommended_s from "
                          "<runs-dir>/_latency/latency.json (analyze.py latency)")
    exp.add_argument("--filter", choices=FILTERS, default="ema", help="State estimation filter")
    exp.add_argument("--filter-q", type=float, default=None,
                     help="Filter parameter q (passed to the predictor as q=, if it accepts it)")
    exp.add_argument("--filter-r", type=float, default=None,
                     help="Filter parameter R (passed to the predictor as r=, if it accepts it)")
    exp.add_argument("--predictor-param", action="append", default=[], metavar="KEY=VALUE",
                     help="Additional predictor constructor parameter (may be given several times)")
    exp.add_argument("--repeat", type=int, default=None, help="Repeat number in a series")
    exp.add_argument("--run-id", default=None, help="Run name; default date_scenario_mode_rN")
    exp.add_argument("--runs-dir", default="runs", help="Where to write the runs")
    exp.add_argument("--no-log", action="store_true", help="Do not write the run files")
    exp.add_argument("--duration", type=float, default=None, help="Stop after this many seconds")
    exp.add_argument("--no-display", action="store_true", help="Without the video window (experiment series)")
    exp.add_argument("--note", default="", help="Arbitrary note in config.json")
    args = parser.parse_args(argv)

    if args.horizon == "auto":
        from tracker.prediction.horizon import recommended_horizon
        try:
            args.horizon, path = recommended_horizon(args.runs_dir)
        except (OSError, KeyError, ValueError) as exc:
            parser.error(str(exc).strip("'\""))
        print(f"Prediction horizon from {path}: {args.horizon:.3f} s")
    if args.mode not in IMPLEMENTED_MODES:
        parser.error(f"mode {args.mode} is not implemented yet (available: {', '.join(IMPLEMENTED_MODES)})")
    args.predictor = predictor_for(args.mode, args.filter)
    if args.predictor is None:
        parser.error(f"filter {args.filter} for mode {args.mode} is not implemented yet "
                     f"(available: {', '.join(implemented_filters(args.mode))})")
    try:
        args.detector_params = parse_params(args.detector_param)
        args.selector_params = parse_params(args.selector_param)
        args.predictor_params = parse_params(args.predictor_param)
    except ValueError as exc:
        parser.error(str(exc))
    for key, value in (("q", args.filter_q), ("r", args.filter_r)):
        if value is not None:
            args.predictor_params.setdefault(key, value)
    if not 0.0 <= args.sim_speed_var <= MAX_SPEED_VAR:
        parser.error(f"--sim-speed-var must be within 0..{MAX_SPEED_VAR:g}")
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
                           latency_s=args.sim_latency, speed_var=args.sim_speed_var,
                           video_path=args.sim_video,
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
                           horizon_s=args.horizon, camera_delay_s=args.camera_delay,
                           search=not args.no_search)

    # The pipeline components (camera, detector, predictor, driver, controller)
    # are created by build_pipeline -- each can be replaced by another implementation
    # of the same interface (e.g. YoloDetector instead of RedBlobDetector).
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
            print(f"Run: {logger.path}")
        pipeline.home(details="start")
    except BaseException:
        finish_run_logging(pipeline, logger)
        driver.close()
        camera.close()
        raise

    def show(state):
        if args.no_display:
            return True
        # Overlays -- on a copy: the frame for the detector is not changed.
        frame = draw_overlay(state["frame"], state["detection"], state["target"],
                             state["pan"], state["tilt"], state["measured"], state["detections"],
                             ctx=state["ctx"], searching=state.get("searching", False))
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
            print(f"Frames processed: {pipeline.frames} in {elapsed:.1f} s "
                  f"({pipeline.frames / elapsed:.1f} fps).")
        # Return the camera home before exiting.
        pipeline.home(wait=False, details="exit")
        finish_run_logging(pipeline, logger)
        driver.close()
        camera.close()
        cv2.destroyAllWindows()
        if logger is not None:
            print(f"Saved: {logger.path}. Metrics: python analyze.py run {logger.path}")


if __name__ == "__main__":
    main()
