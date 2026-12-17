"""Checks the servo twin against HIL on conditions that were not used to fit it.

    python tools/validate_twin.py --model runs/twin/twin_model.npz

Reference: runs/final_20261204/all_runs.csv (metrics by the filtered angle). The twin repeats the same
conditions (tools/run_campaign.py) and the per-condition means are compared. Criterion, fixed in
docs/EXPERIMENT_PLAN.md (1.3) before the first comparison:
  1) for every condition and method |twin − HIL| of the mean error ≤ max(0.3°, 10 %);
  2) the order of two methods within a condition is the same in ≥ 90 % of the pairs whose HIL means differ
     by more than 0.3°.
"""

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.run_campaign import expand, prepare_group, run_twin  # noqa: E402

BASIC = ["ema", "pred_img_kalman", "pred_ang_ab", "pred_ang_kalman", "taimm"]
ANGLE = ["pred_ang_ab", "pred_ang_kalman", "taimm"]
J = {"latency_ms": 185, "assumed_delay_ms": 185, "duration_s": 60}
# (block of full_evaluation or dynamic_delay, condition for the plan, methods)
HELD_OUT = (
    [("B", {"id": f"B_v{v}", "scenario": "complex", "speed": v}, BASIC) for v in (2, 6)]
    + [("C", {"id": f"C_{s}", "scenario": s}, BASIC) for s in ("C2", "C3", "C4", "C5")]
    + [("D", {"id": "D_C1", "scenario": "C1", "duration_s": 60}, BASIC)]
    + [("G", {"id": f"G_{ms}", "latency_ms": ms}, BASIC) for ms in (100, 200)]
    + [("J", dict(J, id=f"J_{pr}", latency_profile=pr), ANGLE) for pr in ("const", "drift", "steps", "real")]
)


def reference(data, block, cond, method):
    set_name = "dynamic_delay" if block == "J" else "full_evaluation"
    d = data[(data["set"] == set_name) & (data.block == block) & (data.predictor == method)]
    d = d[d.scenario == cond.get("scenario", "complex_front")]
    d = d[np.isclose(d.speed, cond.get("speed", 4))]
    if block == "G":
        d = d[d.latency_ms == cond["latency_ms"]]
    if block == "J":
        d = d[d.latency_profile == cond["latency_profile"]]
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare the servo twin with HIL")
    ap.add_argument("--model", default=os.path.join("runs", "twin", "twin_model.npz"))
    ap.add_argument("--dataset", default=os.path.join("runs", "final_20261204"))
    ap.add_argument("--group", default=os.path.join("runs", "twin", "validation"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = ap.parse_args(argv)
    os.makedirs(args.group, exist_ok=True)

    runs = []
    for block, cond, methods in HELD_OUT:  # a separate method list per condition
        plan = {"seed": 1, "repeats": args.repeats, "conditions": [cond],
                "methods": [{"id": m, "predictor": m} for m in methods]}
        for r in expand(plan):
            runs.append(dict(r, index=len(runs) + 1))
    results = prepare_group(args.group, {"held_out": [c["id"] for _, c, _ in HELD_OUT]}, runs)
    run_twin(args.group, runs, results, args.model, args.jobs)

    data = pd.read_csv(os.path.join(args.dataset, "all_runs.csv"), encoding="utf-8-sig")
    data = data[data.valid.astype(str).str.lower() == "true"]
    twin = pd.DataFrame(results.rows)
    twin = twin[twin.valid.astype(str).str.lower() == "true"]
    rows = []
    for block, cond, methods in HELD_OUT:
        for m in methods:
            h, t = reference(data, block, cond, m), twin[(twin.condition == cond["id"]) & (twin.method == m)]
            row = {"condition": cond["id"], "method": m, "n_hil": len(h), "n_twin": len(t)}
            for key in ("e_mean_abs", "e_p95", "n_losses"):
                row[f"{key}_hil"] = h[f"{key}_filt"].mean()
                row[f"{key}_twin"] = t[f"{key}_filt"].mean()
            row["diff"] = row["e_mean_abs_twin"] - row["e_mean_abs_hil"]
            row["ok"] = bool(abs(row["diff"]) <= max(0.3, 0.1 * row["e_mean_abs_hil"]))
            rows.append(row)
    table = pd.DataFrame(rows)
    pairs = agree = 0
    for _, g in table.groupby("condition", sort=False):
        for a, b in itertools.combinations(g.itertuples(), 2):
            d_hil = a.e_mean_abs_hil - b.e_mean_abs_hil
            if abs(d_hil) > 0.3:
                pairs += 1
                agree += int(np.sign(d_hil) == np.sign(a.e_mean_abs_twin - b.e_mean_abs_twin))
    summary = {"cells": len(table), "cells_ok": int(table.ok.sum()), "pairs": pairs, "pairs_agree": agree,
               "order_agreement": agree / pairs if pairs else None,
               "mean_abs_diff": float(table["diff"].abs().mean()), "mean_diff": float(table["diff"].mean()),
               "median_ratio": float((table.e_mean_abs_twin / table.e_mean_abs_hil).median()),
               "correlation": float(table.e_mean_abs_hil.corr(table.e_mean_abs_twin))}
    summary["passed"] = bool(table.ok.all() and pairs and agree / pairs >= 0.9)
    table.to_csv(os.path.join(args.group, "validation.csv"), index=False)
    with open(os.path.join(args.group, "validation.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(table.round(2).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
