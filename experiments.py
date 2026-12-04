"""Experiment matrix (item 5 of the spec): runs main.py sequentially for each combination.

  python experiments.py --tau 0.25 --main-args "--port COM3" --dry-run   show the plan
  python experiments.py --tau 0.25 --main-args "--port COM3"             run

Each run is a separate main.py process with --duration and --no-display in
runs/<series>/<scenario>_<mode>_h<horizon>_<filter>_rNN. Already completed
runs (runtime.json present) are skipped, so a series can be interrupted and
continued. Pairs (mode, filter) that have no predictor in
tracker.prediction.PREDICTORS are skipped with a warning. After the series: python analyze.py all runs/<series> --tau <τ>.
"""

import argparse
import os
import shlex
import subprocess
import sys

from tracker.prediction import implemented_filters, predictor_for

SCENARIOS = ["C1", "C2", "C3", "C4", "C5"]
MODES = ["reactive", "pred_img", "pred_ang"]
HORIZON_FACTORS = [0.0, 0.5, 1.0, 1.5]  # fractions of τ for pred_ang
# For pred_ang with horizon τ: the filters from the spec plus all others registered for pred_ang
# (custom methods from tracker/prediction/ get into the matrix automatically).
FILTERS = list(dict.fromkeys(["ema", "ab", "kalman"] + implemented_filters("pred_ang")))
# C1: ω steps of 5 s each -- the duration determines which ω the scenario reaches.
DURATIONS = {"C1": 90.0, "C2": 60.0, "C3": 60.0, "C4": 60.0, "C5": 60.0, "complex": 60.0,
             "complex_front": 60.0}
LONG_RUN = {"scenario": "C2", "mode": "pred_ang", "duration": 30 * 60.0}
# Filter for pred_img, the pred_ang horizon sweep and the long run (--pred-filter).
PRED_FILTER = "kalman"


def plan(tau, repeats, scenarios, long_run=True, default_filter=PRED_FILTER):
    """List of runs: dict(scenario, mode, horizon, filter, repeat, duration).

    reactive -- always with ema (baseline); pred_img and the pred_ang horizon
    sweep -- with default_filter (a filter with velocity, otherwise the horizon affects
    nothing); the remaining filters -- pred_ang with horizon τ.
    """
    runs = []
    for scenario in scenarios:
        combos = [("reactive", 0.0, "ema"), ("pred_img", tau, default_filter)]
        combos += [("pred_ang", round(k * tau, 4), default_filter) for k in HORIZON_FACTORS]
        combos += [("pred_ang", round(tau, 4), f) for f in FILTERS if f != default_filter]
        for rep in range(1, repeats + 1):
            for mode, h, flt in combos:
                runs.append({"scenario": scenario, "mode": mode, "horizon": h, "filter": flt,
                             "repeat": rep, "duration": DURATIONS.get(scenario, 60.0)})
    if long_run:
        runs.append({"scenario": LONG_RUN["scenario"], "mode": LONG_RUN["mode"], "horizon": round(tau, 4),
                     "filter": default_filter, "repeat": 1, "duration": LONG_RUN["duration"], "long": True})
    return runs


def run_id(r):
    prefix = "long_" if r.get("long") else ""
    return f"{prefix}{r['scenario']}_{r['mode']}_h{r['horizon']:g}_{r['filter']}_r{r['repeat']:02d}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Experiment matrix")
    parser.add_argument("--tau", type=float, required=True, help="Total latency τ_Σ, s (analyze.py latency)")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--scenarios", nargs="+", default=SCENARIOS,
                        help="Simulation scenarios (tracker/sim/settings.SCENARIOS: complex, complex_front, "
                             "C1–C5, sweep, overhead, dome, random); default C1–C5")
    parser.add_argument("--series", default="matrix", help="Series name (subfolder of runs/)")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--main-args", default="", help='Additional main.py arguments, e.g. "--port COM3"')
    parser.add_argument("--duration", type=float, default=None, help="Override the duration of each run, s")
    parser.add_argument("--no-long", action="store_true", help="Without the 30-minute run")
    parser.add_argument("--dry-run", action="store_true", help="Only show the plan")
    parser.add_argument("--pred-filter", default=PRED_FILTER,
                        help=f"Filter of pred_img and of the pred_ang horizon sweep (default {PRED_FILTER})")
    args = parser.parse_args(argv)

    series_dir = os.path.join(args.runs_dir, args.series)
    runs = plan(args.tau, args.repeats, args.scenarios, not args.no_long, args.pred_filter)
    todo, skipped = [], {}
    for r in runs:
        if predictor_for(r["mode"], r["filter"]) is None:
            key = f"{r['mode']}/{r['filter']}"
            skipped[key] = skipped.get(key, 0) + 1
            continue
        if args.duration is not None and not r.get("long"):
            r["duration"] = args.duration
        todo.append(r)
    for key, n in skipped.items():
        print(f"Skipped {n} runs {key}: no such predictor yet (tracker/prediction).")
    total_s = sum(r["duration"] + 8 for r in todo)  # + start, home, closing
    print(f"To run: {len(todo)} runs, ~{total_s / 3600:.1f} h. Series: {series_dir}")

    for i, r in enumerate(todo, 1):
        rid = run_id(r)
        done = os.path.exists(os.path.join(series_dir, rid, "runtime.json"))
        cmd = [sys.executable, "main.py", *shlex.split(args.main_args),
               "--scenario", r["scenario"], "--mode", r["mode"], "--horizon", str(r["horizon"]),
               "--filter", r["filter"], "--repeat", str(r["repeat"]), "--duration", str(r["duration"]),
               "--no-display", "--runs-dir", series_dir, "--run-id", rid]
        if args.dry_run:
            print(f"[{i}/{len(todo)}] {'(done) ' if done else ''}{' '.join(cmd[1:])}")
            continue
        if done:
            continue
        if os.path.exists(os.path.join(series_dir, rid)):
            print(f"[{i}/{len(todo)}] {rid}: unfinished run -- rename or delete the folder, skipping.")
            continue
        print(f"[{i}/{len(todo)}] {rid}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"  main.py exited with code {result.returncode} -- stopping the series.")
            return result.returncode
    if not args.dry_run:
        print(f"Done. Analysis: python analyze.py all {series_dir} --tau {args.tau}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
