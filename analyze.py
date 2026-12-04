"""Run analysis (item 6 of the spec). Description of the metrics -- docs/METRICS.md.

  python analyze.py run runs/<run_id> [--plot]        summary.json of one run
  python analyze.py all runs [--latency latency.json] results.csv, groups, comparison, hypotheses, plots
  python analyze.py latency --runs runs/A runs/B --flash runs/F --steps runs/S
                                                      latency tables for section 4
  python analyze.py export <run|series> [--out file.xlsx]
                                                      export to Excel (analysis/export.py)
  python analyze.py summary runs/test_<time> [...]    recompute summary.csv of a GUI test series
                                                      (original -> summary.orig.csv, if it does not exist yet)
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from analysis import plots
from analysis.io import find_runs, load_run
from analysis.latency import latency_report, latency_table
from analysis.metrics import DEFAULT_CENTER_DEG, run_metrics
from analysis.stats import comparison_table, group_table, hypotheses, hypotheses_markdown


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _clean(o):
    """NaN -> None recursively (so that the JSON is valid)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_clean(data), fh, ensure_ascii=False, indent=2, default=_json_default)


def center_arg(value):
    return value if value == "fov6" else float(value)


def analyze_run(path, center_deg=DEFAULT_CENTER_DEG, plot=False):
    run = load_run(path)
    summary, tables = run_metrics(run, center_deg)
    write_json(os.path.join(path, "summary.json"), summary)
    for name in ("omega", "drift"):
        if name in tables:
            tables[name].to_csv(os.path.join(path, f"{name}.csv"), index=False)
    if plot:
        plots.plot_run_angles(run, tables["frame_errors"], os.path.join(path, "figures"))
    return run, summary, tables


def cmd_run(args):
    for path in args.paths:
        _, s, _ = analyze_run(path, args.center_deg, args.plot)
        keys = ["e_rms", "e_mean_abs", "e_p95", "e_max", "center_ratio", "fov_ratio", "n_losses",
                "t_reacq_mean", "omega_max", "e_img_rms", "fps", "cmd_rate_hz", "servo_rate_hz", "cpu_load",
                "tau_det_mean", "tau_proc_mean", "tau_tx_mean",
                # target identity (analysis/identity.py) -- only with distractors / the memory selector
                "wrong_target_ratio", "id_switches", "track_id_changes", "lock_time_s"]
        print(f"== {s['run_id']}")
        for k in keys:
            if s.get(k) is not None:
                v = s[k]
                print(f"  {k:16s} {v:.4g}" if isinstance(v, float) else f"  {k:16s} {v}")
        print(f"  -> {os.path.join(path, 'summary.json')}")


def _tau(args):
    if args.tau is not None:
        return args.tau
    if args.latency and os.path.exists(args.latency):
        with open(args.latency, encoding="utf-8") as fh:
            return json.load(fh).get("horizon_recommended_s")
    return None


def cmd_all(args):
    out = args.out or os.path.join(args.runs_dir, "_report")
    fig_dir = os.path.join(out, "figures")
    os.makedirs(out, exist_ok=True)
    tau = _tau(args)

    rows, omega_tables, errors, runs = [], [], {}, []
    for path in find_runs(args.runs_dir):
        run = load_run(path)
        if run.is_identify or len(run.frames) == 0:
            continue
        run, s, tables = analyze_run(path, args.center_deg, args.plot_runs)
        rows.append(s)
        if s.get("valid") is False:
            # An invalid run (analysis/validity.py) -- present in results.csv, absent in groups and hypotheses.
            print(f"  skipped, invalid: {s['run_id']} ({s.get('invalid_reason')})")
            continue
        runs.append(run)
        errors[run.run_id] = (s, tables["frame_errors"])
        if "omega" in tables and len(tables["omega"]):
            t = tables["omega"].copy()
            t["mode"], t["run_id"] = s["mode"], s["run_id"]
            t["label"] = s["mode"] if s["mode"] != "pred_ang" else f"pred_ang h={s['horizon_s']}"
            omega_tables.append(t)
    if not rows:
        print("No runs with frames found.")
        return
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(out, "results.csv"), index=False)
    if "valid" in results:
        results = results[results["valid"] != False]  # noqa: E712 -- None (old runs) are kept
    if results.empty:
        print("All runs are invalid -- nothing to group.")
        return
    groups = group_table(results)
    groups.to_csv(os.path.join(out, "groups.csv"), index=False)
    comp = pd.concat([comparison_table(results, m) for m in ("e_rms", "pred_err_rms", "omega_max")
                      if m in results], ignore_index=True)
    comp.to_csv(os.path.join(out, "comparisons.csv"), index=False)
    hyp = hypotheses(results, omega_tables, tau)
    write_json(os.path.join(out, "hypotheses.json"), hyp)
    with open(os.path.join(out, "hypotheses.md"), "w", encoding="utf-8") as fh:
        fh.write(hypotheses_markdown(hyp))

    # Plots.
    for scenario in sorted(results["scenario"].dropna().unique()):
        series = {}
        part = results[results["scenario"] == scenario].sort_values("repeat", na_position="last")
        for (mode, h, flt), g in part.groupby(["mode", "horizon_s", "filter"], dropna=False):
            if mode == "pred_ang" and tau is not None and len(part[part["mode"] == "pred_ang"]["horizon_s"].unique()) > 1:
                nearest = min(part[part["mode"] == "pred_ang"]["horizon_s"], key=lambda x: abs(x - tau))
                if not np.isclose(h, nearest):
                    continue
            run_id = g["run_id"].iat[0]
            label = mode if mode != "pred_ang" else f"pred_ang h={h} {flt}"
            series[label] = (mode, errors[run_id][1])
        if series:
            plots.plot_error_by_mode(series, scenario, fig_dir)
    if omega_tables:
        plots.plot_omega(omega_tables, fig_dir)
    plots.plot_horizon(groups, fig_dir, tau)
    rep, data = latency_report(runs)
    write_json(os.path.join(out, "latency_runs.json"), rep)
    plots.plot_hist(data["samples"]["tau_det"], fig_dir, "tau_det_hist", "τ_det")

    print(f"Runs: {len(results)}. Report: {out}")
    print(open(os.path.join(out, "hypotheses.md"), encoding="utf-8").read())


def cmd_latency(args):
    out = args.out
    os.makedirs(out, exist_ok=True)
    runs = [load_run(p) for p in args.runs]
    flash = [load_run(p) for p in args.flash]
    steps = [load_run(p) for p in args.steps]
    report, data = latency_report(runs, flash, steps, args.act_axis)
    write_json(os.path.join(out, "latency.json"), report)
    table = pd.DataFrame(latency_table(report))
    table.to_csv(os.path.join(out, "latency_table.csv"), index=False)
    md = ["| Component | mean, ms | std, ms | median, ms | p95, ms | min, ms | max, ms | N |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        md.append("| " + " | ".join(str(r[c]) if pd.notna(r[c]) else "—" for c in
                                    ("component", "mean_ms", "std_ms", "median_ms", "p95_ms", "min_ms", "max_ms", "N")) + " |")
    if report["actuation"]:
        md += ["", "| Axis | a, ms | b, ms/° | R² | dead time (mean), ms |", "|---|---|---|---|---|"]
        for axis, d in report["actuation"].items():
            fit = d["fit"]
            r2 = "—" if fit["r2"] is None else f"{fit['r2']:.3f}"
            md.append(f"| {axis} | {_ms(fit['a'])} | {_ms(fit['b'])} | {r2} | {_ms(d['dead_time']['mean'])} |")
    if report["tau_sum_missing"]:
        md += ["", f"Not included in τ_Σ (no data): {', '.join(report['tau_sum_missing'])}."]
    md += ["", f"Recommended prediction horizon: mean(τ_Σ) = {_ms(report['horizon_recommended_s'])} ms; "
               f"p95(τ_Σ) = {_ms(report['horizon_p95_s'])} ms."]
    with open(os.path.join(out, "latency_table.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    fig_dir = os.path.join(out, "figures")
    plots.plot_hist(data["samples"]["tau_det"], fig_dir, "tau_det_hist", "τ_det")
    plots.plot_hist(data["total"], fig_dir, "tau_sum_hist", "τ_Σ")
    if data["steps"] is not None:
        plots.plot_actuation(data["steps"], data["act"], fig_dir)
    print("\n".join(md))
    print(f"\n-> {out}")


def _ms(x):
    return "—" if x is None else f"{x * 1000:.2f}"


def cmd_camdelay(args):
    """Camera latency from runs with a real camera (analysis/camdelay.py)."""
    from analysis.camdelay import estimate_camera_delay
    from analysis.io import find_runs
    paths = []
    for p in args.paths:
        paths += [p] if os.path.isfile(os.path.join(p, "frames.csv")) else [str(r) for r in find_runs(p)]
    good = []
    for p in paths:
        r = estimate_camera_delay(p)
        if r["best_s"] is None or r["reason"]:
            print(f"{r['run']}: --  ({r['reason']})")
            continue
        good.append(r["best_s"])
        curve = dict(r["curve"])
        print(f"{r['run']}: {r['best_s'] * 1000:.0f} ms  (detections {r['n']}, contrast {r['contrast']:.1f}; "
              f"|Δφ| {curve[r['best_s']]:.2f}° vs {curve.get(0.05, float('nan')):.2f}° at 50 ms)")
    if good:
        print()
        print(f"Median over {len(good)} runs: {np.median(good) * 1000:.0f} ms "
              f"(spread {min(good) * 1000:.0f}–{max(good) * 1000:.0f} ms). Set it in "
              "tracker/config.py: REAL_CAMERA_DELAY_S or --camera-delay.")
    else:
        print()
        print("No estimate: runs with a real camera are needed where the person is visible and the camera moved.")


def resummarize_series(series_dir, backup=True):
    """Recomputes the metrics and validity in summary.csv of a GUI test series with the current formulas.

    Only the metric columns (analysis.series.SUMMARY_METRICS) and validity columns
    (VALIDITY_COLUMNS) are recomputed -- new ones are added; the run parameters (horizon_ms, latency_ms, block, …)
    stay as they were. (Before 02.12.2026 everything was recomputed except a fixed list of parameters,
    and columns added later -- horizon_ms, latency_ms, block -- were overwritten with blanks.)
    The original is kept as summary.orig.csv (if there is none yet -- the first original is not overwritten).
    """
    import shutil
    from analysis.series import SUMMARY_METRICS, VALIDITY_COLUMNS
    path = os.path.join(series_dir, "summary.csv")
    orig = os.path.join(series_dir, "summary.orig.csv")
    df = pd.read_csv(orig if os.path.exists(orig) else path)
    if backup and not os.path.exists(orig):
        shutil.copy2(path, orig)
    keys = [k for k, *_ in SUMMARY_METRICS] + list(VALIDITY_COLUMNS)
    for k in keys:
        if k not in df:
            df[k] = None
        df[k] = df[k].astype(object)
    for i, name in enumerate(df["run"]):
        run = load_run(os.path.join(series_dir, name))
        s, _ = run_metrics(run)
        for k in keys:
            df.at[i, k] = s.get(k)
        bad = "" if s.get("valid", True) else f"  INVALID: {s.get('invalid_reason')}"
        print(f"  {name}: e_mean_abs={s.get('e_mean_abs')}, fov_ratio={s.get('fov_ratio')}{bad}")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def cmd_summary(args):
    for series in args.series:
        print(series)
        resummarize_series(series)
        print(f"-> {os.path.join(series, 'summary.csv')}")


def cmd_export(args):
    from analysis.export import export_path
    out = export_path(args.path, args.out, args.center_deg, progress=print)
    print(f"-> {out}")


def main(argv=None):
    # The Windows console (cp1251) does not print characters like "≈", "τ", "✓" from hypotheses.md.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Run analysis: metrics, latency, hypotheses")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="Metrics of one or several runs -> summary.json")
    p.add_argument("paths", nargs="+")
    p.add_argument("--center-deg", type=center_arg, default=DEFAULT_CENTER_DEG,
                   help="Threshold of the central zone, ° (or fov6 = HFOV/6)")
    p.add_argument("--plot", action="store_true", help="Plot of the run's angles and error")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("all", help="All runs of a folder: results.csv, groups, comparison, hypotheses, plots")
    p.add_argument("runs_dir", nargs="?", default="runs")
    p.add_argument("--out", default=None, help="Where to write the report (default <runs_dir>/_report)")
    p.add_argument("--latency", default=None, help="latency.json (τ for H4 and the horizon choice)")
    p.add_argument("--tau", type=float, default=None, help="τ_Σ, s (instead of --latency)")
    p.add_argument("--center-deg", type=center_arg, default=DEFAULT_CENTER_DEG)
    p.add_argument("--plot-runs", action="store_true", help="Also a plot of each run")
    p.set_defaults(func=cmd_all)

    p = sub.add_parser("latency", help="Latency components and τ_Σ")
    p.add_argument("--runs", nargs="*", default=[], help="Regular runs (τ_det, τ_proc, τ_tx)")
    p.add_argument("--flash", nargs="*", default=[], help="identify flash runs (τ_cap)")
    p.add_argument("--steps", nargs="*", default=[], help="identify step runs (τ_act)")
    p.add_argument("--act-axis", default="pan", help="Axis whose τ_act goes into τ_Σ")
    p.add_argument("--out", default=os.path.join("runs", "_latency"))
    p.set_defaults(func=cmd_latency)

    p = sub.add_parser("camdelay", help="Real camera latency (CAMERA_DELAY_S) from runs")
    p.add_argument("paths", nargs="+", help="Folders of runs or series")
    p.set_defaults(func=cmd_camdelay)

    p = sub.add_parser("export", help="A run or a series -> .xlsx for the report")
    p.add_argument("path", help="Folder of a run (with config.json) or of a series")
    p.add_argument("--out", default=None, help=".xlsx file (default: in the folder itself)")
    p.add_argument("--center-deg", type=center_arg, default=DEFAULT_CENTER_DEG)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("summary", help="Recompute summary.csv of a GUI test series (original -> summary.orig.csv)")
    p.add_argument("series", nargs="+", help="Series folders runs/test_<time>")
    p.set_defaults(func=cmd_summary)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
