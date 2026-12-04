"""Test series without the GUI: the same loop as "🧪 Test…" (SeriesWorker in gui_testmode.py), with real servos.

Each predictor is a separate series (iteration) in the group folder: <group>/<NN>_<predictor>/ with plan.json, runs
and summary.csv (run_metrics, as in the GUI; the results window and the viewer open it). The predictors
are run in turn; the servo driver is opened once per launch.

Runs of one predictor: speeds × repeats without speed change (speed_var = 0), plus
--accel-var > 0 -- --accel-repeats runs for each speed with a speed change of ±accel-var %
(the target accelerates and decelerates, SpeedProfile). Order: repeat -> speed (as in the GUI), then acceleration.

  python tools/run_series.py --port COM3 --scenario complex_front --predictors ema taimm \\
      --speeds 2 6 --repeats 5 --duration 60 --accel-var 50 --group runs/front60_20261202
  python tools/run_series.py ... --predictors pred_ang_ab --index 6   # one iteration with number 06
  python tools/run_series.py ... --predictors taimm --predictor-param sigma_tau=0.05 --tag old   # -> NN_taimm_old
  python tools/run_series.py ... --latencies 100 200 --known-delay --tag known   # the camera delay is set correctly

An invalid run (servo stall -- the run is stopped immediately, frame loss, mcu_reset,
feedback_fault; analysis/validity.py) is repeated up to config.SERIES_MAX_RETRIES times, the attempts remain
with the suffix __invalid<k>.

Run from the project root. COM3 must not be occupied by the GUI or another process.
"""

import argparse
import json
import os
import sys
import threading
import traceback
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.series import (StallGuard, retire_invalid, run_verdict, summarize_series,  # noqa: E402
                             wait_servo_ready)
from gui_testmode import run_name  # noqa: E402
from tracker import config  # noqa: E402
from tracker.pipeline import PipelineOptions, build_pipeline  # noqa: E402
from tracker.prediction import PREDICTORS  # noqa: E402
from tracker.registry import parse_params  # noqa: E402
from tracker.runlog import finish_run_logging, run_config, start_run_logging  # noqa: E402
from tracker.sim import SimParams, settings  # noqa: E402

# Predictors compared in the GUI (without box -- it is for people, gui.HIDDEN_PREDICTORS).
DEFAULT_PREDICTORS = ["ema", "pred_img_ema", "pred_img_ab", "pred_img_kalman", "pred_ang_ema", "pred_ang_ab",
                      "pred_ang_kalman", "taimm"]
SUMMARY_COLUMNS = ["run", "speed", "speed_var", "latency_ms", "known_delay", "repeat", "e_mean_abs", "e_p95", "fov_ratio", "center_ratio",
                   "n_losses", "valid", "invalid_reason"]


def plan_runs(args, predictor):
    """Runs of one predictor: dicts as in TestPlan.runs()."""
    base = {"scenario": args.scenario, "predictor": predictor, "distance": args.distance, "height": args.height,
            "horizon_ms": int(round(args.horizon * 1000))}
    runs = [dict(base, speed=v, speed_var=0, latency_ms=lat, repeat=rep)
            for rep in range(1, args.repeats + 1) for v in args.speeds for lat in args.latencies]
    if args.accel_var > 0:
        runs += [dict(base, speed=v, speed_var=args.accel_var, latency_ms=lat, repeat=rep)
                 for rep in range(1, args.accel_repeats + 1) for v in args.speeds for lat in args.latencies]
    for r in runs:
        # known_delay -- the controller and the predictor know the true camera delay (CAMERA_DELAY_S = latency),
        # otherwise they assume CAMERA_DELAY_S of the simulation (50 ms), as in the GUI test series.
        r["known_delay"] = bool(args.known_delay)
    return runs


def run_predictor(args, series_dir, predictor, driver, stop):
    """One iteration: all runs of a predictor in series_dir; returns (driver, completed runs)."""
    runs = plan_runs(args, predictor)
    os.makedirs(series_dir, exist_ok=True)
    with open(os.path.join(series_dir, "plan.json"), "w", encoding="utf-8") as fh:
        json.dump({"scenarios": [args.scenario], "predictors": [predictor], "speeds": args.speeds,
                   "speed_vars": [0] + ([args.accel_var] if args.accel_var > 0 else []),
                   "distances": [args.distance], "heights": [args.height], "horizon_s": args.horizon,
                   "duration_s": args.duration, "repeats": args.repeats, "accel_repeats": args.accel_repeats,
                   "latencies_ms": args.latencies, "known_delay": bool(args.known_delay),
                   "predictor_params": args.params,
                   "tool": "tools/run_series.py", "runs": runs}, fh, ensure_ascii=False, indent=2)
    base_sim = SimParams(640, 480, 60.0, 30.0, args.distance, args.speeds[0], args.height,
                         settings.DEFAULT_TARGET_SIZE_M, args.latencies[0] / 1000.0, 0.0)
    meta = PREDICTORS.meta(predictor)
    done, pipe, logger = [], None, None
    try:
        for i, r in enumerate(runs, 1):
            if stop.is_set():
                break
            sim = base_sim.with_(speed_m_s=r["speed"], speed_var=r["speed_var"] / 100.0,
                                 latency_s=r["latency_ms"] / 1000.0)
            opts = PipelineOptions(source="sim", driver=args.driver, port=args.port, scenario=args.scenario,
                                   sim_params=sim, detector="red_blob", selector="primary", predictor=predictor,
                                   predictor_params=dict(args.params), horizon_s=args.horizon,
                                   camera_delay_s=r["latency_ms"] / 1000.0 if args.known_delay else None)
            # An invalid run (servo stall, frame loss, mcu_reset, feedback_fault) -- a repeat,
            # as in the GUI test series (analysis/series.py).
            for attempt in range(1, config.SERIES_MAX_RETRIES + 2):
                pipe = build_pipeline(opts, log=lambda *a: None, driver=driver)
                driver = pipe.driver
                cfg = run_config(pipe, source="sim", driver=args.driver, mode=meta.get("mode", "reactive"),
                                 horizon_s=args.horizon, filter_name=meta.get("filter", "ema"),
                                 scenario=args.scenario, repeat=r["repeat"], sim_params=sim, port=args.port,
                                 duration_s=args.duration,
                                 note=f"test {os.path.basename(os.path.dirname(series_dir))}/{predictor}", opts=opts)
                cfg["test"] = dict(r, index=i, attempt=attempt,
                                   series=os.path.relpath(series_dir, os.path.dirname(args.group)))
                logger = start_run_logging(pipe, series_dir, cfg, run_name(i, r))
                pipe.home(details="start")
                guard = StallGuard(driver)
                n = pipe.run(stop, on_frame=guard, duration=args.duration)
                finish_run_logging(pipe, logger)
                # The driver lives on -- detach it from the closed log until the next run.
                driver.sample_listener = driver.echo_listener = driver.event_listener = None
                path = logger.path
                logger = None
                pipe.camera.close()
                pipe = None
                if stop.is_set():
                    break
                verdict = run_verdict(path, guard)
                if verdict["valid"] or attempt > config.SERIES_MAX_RETRIES:
                    extra = {} if verdict["valid"] else {"_invalid_reason": verdict["invalid_reason"]}
                    done.append((path, dict(r, attempt=attempt, **extra)))
                    bad = "" if verdict["valid"] else f" -- INVALID ({verdict['invalid_reason']})"
                    print(f"  {i}/{len(runs)} {run_name(i, r)}: {n} frames{bad}", flush=True)
                    break
                retired = retire_invalid(path, attempt)
                print(f"  {i}/{len(runs)} {run_name(i, r)}: invalid ({verdict['invalid_reason']}) -> "
                      f"{os.path.basename(retired)}, repeat {attempt}/{config.SERIES_MAX_RETRIES}", flush=True)
                if not wait_servo_ready(driver, settings.SIM_HOME, stop=stop):
                    print(f"     the servos did not get home within {config.SERIES_RETRY_PAUSE_S:.0f} s -- repeating anyway",
                          flush=True)
    finally:
        if pipe is not None:
            for action in (lambda: finish_run_logging(pipe, logger), pipe.camera.close):
                try:
                    action()
                except Exception:
                    traceback.print_exc()
    if done:
        df = summarize_series(series_dir, done)
        print(df[[c for c in SUMMARY_COLUMNS if c in df]].round(3).to_string(index=False), flush=True)
    return driver, done


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="Test series without the GUI: predictor by predictor, real servos")
    p.add_argument("--port", default=None, help="Arduino COM port (required for real servos)")
    p.add_argument("--virtual", action="store_true",
                   help="Virtual servos instead of the Arduino -- only for checking the script without hardware")
    p.add_argument("--scenario", default="complex_front", choices=settings.SCENARIOS)
    p.add_argument("--predictors", nargs="+", default=DEFAULT_PREDICTORS,
                   help="Predictors in iteration order (default: the 8 GUI predictors)")
    p.add_argument("--index", type=int, default=1, help="Number of the first iteration (NN in the subfolder name)")
    p.add_argument("--speeds", nargs="+", type=float, default=[2.0, 6.0], help="m/s")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--duration", type=float, default=60.0, help="s per run")
    p.add_argument("--accel-var", type=int, default=0,
                   help="Speed change ±%% for additional runs with acceleration (0 -- without them)")
    p.add_argument("--accel-repeats", type=int, default=1, help="Runs with acceleration for each speed")
    p.add_argument("--distance", type=float, default=12.0, help="m")
    p.add_argument("--height", type=float, default=3.0, help="m")
    p.add_argument("--horizon", type=float, default=0.274, help="Prediction horizon, s")
    p.add_argument("--latency", type=float, default=0.05, help="Virtual camera latency, s (single)")
    p.add_argument("--latencies", nargs="+", type=int, default=None, metavar="MS",
                   help="Several virtual camera latencies, ms (a factor, like \"Camera latency\" of the test window); "
                        "replaces --latency")
    p.add_argument("--known-delay", action="store_true",
                   help="The controller and the predictor know the true camera delay (CAMERA_DELAY_S = the run's "
                        "latency); without the flag they assume 50 ms, as in the GUI test series (block G)")
    p.add_argument("--group", default=None, help="Group folder (default runs/series_<time>)")
    p.add_argument("--predictor-param", nargs="*", default=[], metavar="K=V",
                   help="Predictor constructor parameters, e.g. sigma_tau=0.05 sigma_m=150 (as in main.py)")
    p.add_argument("--tag", default="", help="Iteration name suffix: <NN>_<predictor>_<tag>")
    args = p.parse_args(argv)
    args.params = parse_params(args.predictor_param)
    args.latencies = args.latencies or [int(round(args.latency * 1000))]
    args.driver = "virtual" if args.virtual else "serial"
    if not args.virtual and not args.port:
        p.error("--port is required (or --virtual for checking without hardware)")
    args.group = args.group or os.path.join("runs", "series_" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    unknown = [x for x in args.predictors if x not in PREDICTORS.names()]
    if unknown:
        p.error(f"unknown predictors: {unknown}")

    stop, driver = threading.Event(), None
    try:
        for k, pred in enumerate(args.predictors, args.index):
            series_dir = os.path.join(args.group, f"{k:02d}_{pred}" + (f"_{args.tag}" if args.tag else ""))
            print(f"iteration {k:02d}: {pred} -> {series_dir}", flush=True)
            driver, done = run_predictor(args, series_dir, pred, driver, stop)
            print(f"done: {series_dir}, {len(done)} of {len(plan_runs(args, pred))} runs", flush=True)
    except KeyboardInterrupt:
        stop.set()
    finally:
        if driver is not None:
            try:
                driver.park(*settings.SIM_HOME)  # home slowly, like pipeline.home(wait=False)
                driver.close()
            except Exception:
                traceback.print_exc()


if __name__ == "__main__":
    main()
