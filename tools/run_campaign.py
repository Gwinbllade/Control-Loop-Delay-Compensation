"""Experiment campaign: conditions × methods × repeats in a randomized order, on the twin or on real servos.

    python tools/run_campaign.py plan.json --twin runs/twin/twin_model.npz --jobs 6   # offline, simulated time
    python tools/run_campaign.py plan.json --port COM3                               # HIL, one run after another
    python tools/run_campaign.py plan.json --dry-run                                 # only the order and the count

The order is a randomized complete block design: within a repeat the conditions are shuffled, and within a
condition all methods run one after another in random order, so compared methods are close in time.
Plan file (JSON):
    {"seed": 1, "repeats": 3,
     "defaults":   {"scenario": "complex_front", "speed": 4, "duration_s": 30, "horizon_ms": 250},
     "conditions": [{"id": "base"}, {"id": "c1", "scenario": "C1", "duration_s": 60}],
     "methods":    [{"id": "taimm", "predictor": "taimm"},
                    {"id": "taimm_noimm", "predictor": "taimm", "params": {"imm": false}}]}
Condition keys: see CONDITION, plus "block" (a label for the analysis) and "methods" (ids of the methods run in this
condition; default -- all). A method may set horizon_ms and "controller" (PanTiltController parameters: ki, feedback).
Results: <group>/results.csv (a row per run): metrics by the raw and by the glitch-filtered potentiometer angle, and
the "view" error -- from the angles the frame was rendered with (truth.csv), i.e. the true optical axis.
Re-running the same command resumes.
"""

import argparse
import json
import os
import random
import sys
import threading
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.io import load_run  # noqa: E402
from analysis.metrics import run_geometry, run_metrics, servo_direction, sphere_angle  # noqa: E402
from analysis.series import StallGuard, retire_invalid, run_verdict, wait_servo_ready  # noqa: E402
from tracker import clock, config  # noqa: E402
from tracker.pipeline import PipelineOptions, build_pipeline  # noqa: E402
from tracker.prediction import PREDICTORS  # noqa: E402
from tracker.runlog import finish_run_logging, run_config, start_run_logging  # noqa: E402
from tracker.sim import SimParams, settings  # noqa: E402

CONDITION = {"scenario": "complex_front", "speed": 4.0, "speed_var": 0, "distance": 12.0, "height": 3.0,
             "latency_ms": 50, "latency_profile": "const", "assumed_delay_ms": None, "fps": 30.0,
             "duration_s": 30.0, "horizon_ms": 250, "latency_seed": 23, "render_scale": 0.0,
             "render_backlash_deg": 0.0}
METRICS = ("e_mean_abs", "e_rms", "e_p95", "n_losses", "fov_ratio", "omega_max", "lost_frac_fast",
           "t_reacq_mean", "pred_err_rms")


def expand(plan):
    """Runs of the plan in execution order."""
    defaults = dict(CONDITION, **plan.get("defaults", {}))
    conditions = [dict(defaults, **c) for c in plan["conditions"]]
    for name, items in (("condition", conditions), ("method", plan["methods"])):
        ids = [x["id"] for x in items]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate {name} id")
    unknown = set().union(*conditions) - set(CONDITION) - {"id", "block", "methods", "repeats"}
    if unknown:
        raise ValueError(f"unknown condition keys: {sorted(unknown)}")
    methods = {m["id"]: m for m in plan["methods"]}
    for c in conditions:
        missing = set(c.get("methods", ())) - set(methods)
        if missing:
            raise ValueError(f"condition {c['id']}: unknown methods {sorted(missing)}")
    seed, runs = int(plan.get("seed", 1)), []
    rng = random.Random(seed)
    for rep in range(1, int(plan.get("repeats", 1)) + 1):
        active = [c for c in conditions if rep <= int(c.get("repeats", plan.get("repeats", 1)))]
        for c in rng.sample(active, len(active)):
            chosen = [methods[k] for k in c.get("methods", methods)]
            for m in rng.sample(chosen, len(chosen)):
                if m["predictor"] not in PREDICTORS.names():
                    raise ValueError(f"unknown predictor {m['predictor']}")
                r = {k: c[k] for k in CONDITION}
                if "horizon_ms" in m:
                    r["horizon_ms"] = m["horizon_ms"]
                # The same noise seed for all methods of a (condition, repeat): common random numbers on the twin.
                r.update(condition=c["id"], block=c.get("block", ""), method=m["id"], predictor=m["predictor"],
                         params=m.get("params", {}), controller=m.get("controller", {}),
                         repeat=rep, index=len(runs) + 1,
                         noise_seed=zlib.crc32(f"{seed}|{c['id']}|{rep}".encode()))
                runs.append(r)
    return runs


def run_name(r):
    return f"{r['index']:04d}_{r['condition']}_{r['method']}_r{r['repeat']}"


def make_options(r, driver_kind, port):
    sim = SimParams(width=640, height=480, hfov_deg=60.0, fps=float(r["fps"]), distance_m=r["distance"],
                    speed_m_s=r["speed"], height_m=r["height"], target_size_m=settings.DEFAULT_TARGET_SIZE_M,
                    latency_s=r["latency_ms"] / 1000.0, speed_var=r["speed_var"] / 100.0,
                    latency_profile=r["latency_profile"], latency_seed=int(r["latency_seed"]),
                    render_scale=float(r["render_scale"]), render_backlash_deg=float(r["render_backlash_deg"]))
    assumed = r["assumed_delay_ms"]
    return PipelineOptions(source="sim", driver=driver_kind, port=port, scenario=r["scenario"], sim_params=sim,
                           detector="red_blob", selector="primary", predictor=r["predictor"],
                           predictor_params=dict(r["params"]), horizon_s=r["horizon_ms"] / 1000.0,
                           camera_delay_s=None if assumed is None else assumed / 1000.0,
                           controller_params=dict(r.get("controller") or {}))


def record(group, r, opts, driver, driver_name, attempt, port=None, prepare=None):
    """One run into group/<name>; returns (path, StallGuard)."""
    pipe = build_pipeline(opts, log=lambda *a: None, driver=driver)
    logger = None
    try:
        if prepare is not None:
            prepare(pipe)
        meta = PREDICTORS.meta(r["predictor"])
        cfg = run_config(pipe, source="sim", driver=driver_name, mode=meta.get("mode", "reactive"),
                         horizon_s=r["horizon_ms"] / 1000.0, filter_name=meta.get("filter", "ema"),
                         scenario=r["scenario"], repeat=r["repeat"], sim_params=opts.sim_params, port=port,
                         duration_s=r["duration_s"], note=f"campaign {os.path.basename(group)}", opts=opts)
        cfg["test"] = dict(r, attempt=attempt, series=os.path.basename(group))
        logger = start_run_logging(pipe, group, cfg, run_name(r))
        pipe.home(details="start")
        guard = StallGuard(pipe.driver)
        pipe.run(threading.Event(), on_frame=guard, duration=r["duration_s"])
        flush = getattr(pipe.driver, "flush", None)
        if flush is not None:
            flush()
        return logger.path, guard
    finally:
        if logger is not None:
            finish_run_logging(pipe, logger)
        pipe.driver.sample_listener = pipe.driver.echo_listener = pipe.driver.event_listener = None
        pipe.camera.close()


def view_metrics(run):
    """Error of the true optical axis: φ_ref and the angles the frame was rendered with (truth.csv), at t_display.

    Independent of the potentiometer glitches and of the raw/filtered choice; with render_scale / render_backlash it is
    the only correct error. Frames where the target is hidden on purpose (C5) are skipped.
    """
    tr = run.truth
    if len(tr) < 2 or "cam_pan" not in tr or tr["cam_pan"].isna().all():
        return {}
    tr = tr[tr["visible"].fillna(1) > 0.5].dropna(subset=["phi_ref_p", "cam_pan"])
    geom = run_geometry(run)
    e = sphere_angle(servo_direction(tr["phi_ref_p"], tr["phi_ref_t"], geom),
                     servo_direction(tr["cam_pan"], tr["cam_tilt"], geom))
    if not len(e):
        return {}
    t = tr["t_display"].to_numpy(float)
    first = e[t - t[0] <= 10.0]
    later = e[t - t[0] > 10.0]
    inside = (tr["x_screen_px"].notna() & tr["y_screen_px"].notna()).to_numpy(bool)
    return {"e_view_mean": float(np.mean(e)), "e_view_rms": float(np.sqrt(np.mean(e ** 2))),
            "e_view_p95": float(np.percentile(e, 95)), "e_view_max": float(np.max(e)),
            "e_view_first10": float(np.mean(first)) if len(first) else None,
            "e_view_after10": float(np.mean(later)) if len(later) else None,
            "in_frame_ratio": float(inside.mean())}


def measure(path):
    """Metrics by the raw and by the glitch-filtered angle (identical on the twin) and by the true optical axis."""
    run = load_run(path)
    out = view_metrics(run)
    raw = run_metrics(run)[0]
    out.update({f"{k}_raw": raw.get(k) for k in METRICS})
    sv = run.servo
    if "theta_p_filt" in sv:
        out["gl_p"] = float(((sv.theta_p_meas - sv.theta_p_filt).abs() > 5).mean() * 100)
        out["gl_t"] = float(((sv.theta_t_meas - sv.theta_t_filt).abs() > 5).mean() * 100)
        sv = sv.copy()
        sv["theta_p_meas"], sv["theta_t_meas"] = sv.theta_p_filt, sv.theta_t_filt
        run.servo = sv
        flt = run_metrics(run)[0]
    else:
        flt = raw
    out.update({f"{k}_filt": flt.get(k) for k in METRICS})
    return out


def result_row(r, path, verdict, attempt):
    row = {k: v for k, v in r.items() if k not in ("params", "controller")}
    row.update(params=json.dumps(r["params"]), controller=json.dumps(r.get("controller") or {}),
               run=os.path.basename(path), attempt=attempt,
               valid=verdict["valid"], invalid_reason=verdict.get("invalid_reason", ""),
               finished=datetime.now().isoformat(timespec="seconds"))
    row.update(measure(path))
    return row


def twin_run(job):
    """One run in simulated time (also the worker of the process pool)."""
    group, r, model = job
    import cv2
    from tracker.sim.servo_twin import TwinData, TwinServoDriver, add_processing_time
    cv2.setNumThreads(1)
    data = TwinData(model)
    virtual = clock.VirtualClock()
    clock.install(virtual)
    try:
        driver = TwinServoDriver(data, settings.SIM_HOME, seed=r["noise_seed"])
        opts = make_options(r, "virtual", None)
        path, guard = record(group, r, opts, driver, "twin", 1,
                             prepare=lambda p: add_processing_time(p, data, virtual, r["noise_seed"]))
        driver.close()
    finally:
        clock.restore()
    return result_row(r, path, run_verdict(path, guard), 1)


class Results:
    """<group>/results.csv, rewritten after every run (resume = skip the indices already there)."""

    def __init__(self, group):
        self.path = os.path.join(group, "results.csv")
        self.rows = pd.read_csv(self.path).to_dict("records") if os.path.isfile(self.path) else []

    def done(self):
        return {int(x["index"]) for x in self.rows}

    def add(self, row):
        self.rows.append(row)
        # Atomic: an interruption while writing must not damage the list of finished runs.
        tmp = self.path + ".tmp"
        pd.DataFrame(self.rows).sort_values("index").to_csv(tmp, index=False)
        os.replace(tmp, self.path)
        e = row.get("e_view_mean", row.get("e_mean_abs_filt"))
        print(f"  {len(self.rows)} {row['run']}: e={e if e is None else round(e, 2)}"
              f"{'' if row['valid'] else ' INVALID (' + str(row['invalid_reason']) + ')'}", flush=True)


def set_aside_unfinished(group, runs, done):
    """Folders of runs that are not in results.csv (interrupted) -> <name>__aborted<k>; they are run again."""
    for r in runs:
        path = os.path.join(group, run_name(r))
        if r["index"] in done or not os.path.isdir(path):
            continue
        k = 1
        while os.path.exists(f"{path}__aborted{k}"):
            k += 1
        os.rename(path, f"{path}__aborted{k}")
        print(f"  interrupted run set aside: {os.path.basename(path)}__aborted{k}", flush=True)


def prepare_group(group, plan, runs):
    os.makedirs(group, exist_ok=True)
    path = os.path.join(group, "campaign.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            if json.load(fh)["runs"] != runs:
                raise SystemExit(f"{group} holds a campaign with a different plan -- use another --group")
    else:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"plan": plan, "runs": runs}, fh, ensure_ascii=False, indent=2)
    results = Results(group)
    set_aside_unfinished(group, runs, results.done())
    if results.rows:
        print(f"resuming: {len(results.rows)} of {len(runs)} runs already done", flush=True)
    return results


def run_twin(group, runs, results, model, jobs):
    todo = [(group, r, model) for r in runs if r["index"] not in results.done()]
    if jobs <= 1:
        for job in todo:
            results.add(twin_run(job))
        return
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for future in as_completed([pool.submit(twin_run, job) for job in todo]):
            results.add(future.result())


def run_hil(group, runs, results, port):
    """Real servos, sequentially; calibration once at the start, invalid runs are repeated."""
    todo = [r for r in runs if r["index"] not in results.done()]
    driver = None
    try:
        for r in todo:
            for attempt in range(1, config.SERIES_MAX_RETRIES + 2):
                opts = make_options(r, "serial", port)
                if driver is None:
                    opts.calibrate = True
                    first = build_pipeline(opts, log=print)
                    driver = first.driver
                    first.camera.close()
                    if not driver.calibrated:
                        raise SystemExit("calibration failed -- is the servo power on?")
                path, guard = record(group, r, opts, driver, "serial", attempt, port=port)
                verdict = run_verdict(path, guard)
                if verdict["valid"] or attempt > config.SERIES_MAX_RETRIES:
                    results.add(result_row(r, path, verdict, attempt))
                    break
                retired = retire_invalid(path, attempt)
                print(f"  {run_name(r)}: invalid ({verdict['invalid_reason']}) -> {os.path.basename(retired)}",
                      flush=True)
                wait_servo_ready(driver, settings.SIM_HOME)
    finally:
        if driver is not None:
            try:
                driver.park(*settings.SIM_HOME)
                driver.close()
            except Exception:  # noqa: BLE001
                traceback.print_exc()


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="Experiment campaign in a randomized order (twin or real servos)")
    p.add_argument("plan", help="Plan file (JSON)")
    target = p.add_mutually_exclusive_group()
    target.add_argument("--twin", metavar="MODEL", help="Servo twin model (tools/fit_twin.py), simulated time")
    target.add_argument("--port", help="Arduino COM port: real servos")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2), help="Parallel twin runs")
    p.add_argument("--group", default=None, help="Results folder (default runs/campaigns/<plan>_<twin|hil>)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    with open(args.plan, encoding="utf-8") as fh:
        plan = json.load(fh)
    runs = expand(plan)
    seconds = sum(r["duration_s"] + 5 for r in runs)
    print(f"{len(runs)} runs, {seconds / 3600:.1f} h in real time")
    if args.dry_run:
        for r in runs:
            print(" ", run_name(r))
        return
    if not args.twin and not args.port:
        p.error("--twin MODEL or --port COMx is required")
    name = os.path.splitext(os.path.basename(args.plan))[0]
    group = args.group or os.path.join("runs", "campaigns", f"{name}_{'twin' if args.twin else 'hil'}")
    results = prepare_group(group, plan, runs)
    if args.twin:
        run_twin(group, runs, results, args.twin, args.jobs)
    else:
        run_hil(group, runs, results, args.port)
    print("results:", results.path)


if __name__ == "__main__":
    main()
