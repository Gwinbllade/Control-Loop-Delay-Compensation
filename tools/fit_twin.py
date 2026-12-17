"""Identifies the servo twin (tracker/sim/servo_twin.py) from recorded HIL runs.

    python tools/fit_twin.py                      # -> runs/twin/twin_model.npz

Training runs: runs/final_20261204/full_evaluation, blocks A, E, F (all_runs.csv). Blocks B, C, D, G, J are
not used here: tools/validate_twin.py compares the twin with HIL on them.
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracker.sim.servo_twin import (CMD_CHANGE, RES_BINS, RES_CHUNK, RES_SPEED_WIN, RES_STATIC,  # noqa: E402
                                    respond, speed_class)

DT = 0.01


def training_runs(dataset, blocks):
    d = pd.read_csv(os.path.join(dataset, "all_runs.csv"), encoding="utf-8-sig")
    d = d[(d["set"] == "full_evaluation") & d.block.isin(blocks) & (d.valid.astype(str).str.lower() == "true")]
    paths = [os.path.join(dataset, "full_evaluation", r) for r in d.run]
    return [p for p in paths if os.path.isfile(os.path.join(p, "servo.csv"))]


def load_axis(path, ax):
    d = pd.read_csv(os.path.join(path, "servo.csv"),
                    usecols=["t_mcu", f"theta_{ax}_cmd", f"theta_{ax}_filt"]).dropna()
    t = np.maximum.accumulate(d.t_mcu.to_numpy(float) / 1e6)
    t = t + np.arange(len(t)) * 1e-9
    g = np.arange(0.0, t[-1] - t[0], DT)
    return g, np.interp(g, t - t[0], d[f"theta_{ax}_cmd"]), np.interp(g, t - t[0], d[f"theta_{ax}_filt"])


NO_CURVE = (np.array([0.0, 180.0]), np.array([0.0, 0.0]))
KNOT_STEP = 15.0  # bins of the static error curve, °


def residual_of(params, run, curve=NO_CURVE):
    g, u, y = run
    s = respond(params, g, u, u[0])
    r = y - s - np.interp(s, *curve)
    offset = float(np.median(r[50:]))
    return r - offset, offset


def static_curve(params, runs):
    """Static error as a function of the angle: median of (measured − model) in bins of the model angle."""
    angle, error = [], []
    for g, u, y in runs:
        s = respond(params, g, u, u[0])
        angle.append(s[50:])
        error.append(y[50:] - s[50:])
    angle, error = np.concatenate(angle), np.concatenate(error)
    bins = np.floor(angle / KNOT_STEP).astype(int)
    x, y = [], []
    for k in np.unique(bins):
        m = bins == k
        if m.sum() >= 1000:  # at least 10 s of data
            x.append(float(np.median(angle[m])))
            y.append(float(np.median(error[m])))
    return np.array(x), np.array(y)


def cost(params, runs, curve=NO_CURVE):
    params = (max(params[0], 0.0), max(params[1], 1e-3), max(params[2], 20.0), max(params[3], 0.0))
    total, n = 0.0, 0
    for run in runs:
        r = residual_of(params, run, curve)[0][50:]
        r = r[np.abs(r) < 8]  # leftover potentiometer glitches
        total += float(r @ r)
        n += len(r)
    return math.sqrt(total / n)


def fit_axis(runs, curve=NO_CURVE, start=(0.048, 0.045, 210.0, 0.5)):
    start = list(start)
    simplex = [start] + [[v + (d if i == j else 0) for j, v in enumerate(start)]
                         for i, d in enumerate((0.02, 0.03, -50.0, 0.8))]
    best = minimize(cost, start, args=(runs, curve), method="Nelder-Mead",
                    options={"maxfev": 350, "xatol": 1e-3, "fatol": 1e-4, "initial_simplex": simplex})
    p = best.x
    return (max(p[0], 0.0), max(p[1], 1e-3), max(p[2], 20.0), max(p[3], 0.0)), float(best.fun)


def command_history(u):
    """(samples since the last command change, direction of that change) for every sample."""
    still, direction = np.empty(len(u), int), np.empty(len(u))
    n, d, previous = RES_STATIC, 1.0, u[0]
    for i, value in enumerate(u):
        if abs(value - previous) > CMD_CHANGE:
            n, d = 0, (1.0 if value > previous else -1.0)
        else:
            n += 1
        still[i], direction[i], previous = n, d, value
    return still, direction


def residual_library(params, runs, curve):
    """(chunks per speed class, static episodes per direction, offsets per run) of one axis -- see
    servo_twin._Residual."""
    chunks = [[] for _ in range(len(RES_BINS) + 1)]
    static, offsets = [[], []], []
    for run in runs:
        r, offset = residual_of(params, run, curve)
        offsets.append(offset)
        u = run[1]
        still, direction = command_history(u)
        for i in range(100, len(r) - RES_CHUNK, RES_CHUNK):
            piece = r[i:i + RES_CHUNK]
            if still[i] >= RES_STATIC or np.abs(piece).max() > 20:  # static, or a stall / gross glitch
                continue
            k = speed_class(u[i - RES_SPEED_WIN + 1:i + 1].tolist())
            chunks[k].append(piece * direction[i])
        rest = np.r_[False, still[100:] >= RES_STATIC, False]
        edges = np.flatnonzero(rest[1:] != rest[:-1])
        for a, b in zip(edges[::2] + 100, edges[1::2] + 100):
            if b - a >= 10 and np.abs(r[a:b]).max() <= 20:
                static[int(direction[a] > 0)].append(r[a:b].astype(np.float32))
    return [np.array(c, np.float32).reshape(-1, RES_CHUNK) for c in chunks], static, np.array(offsets)


def timing(paths):
    frame_times, tx, feedback, period = [], [], [], []
    for p in paths:
        f = pd.read_csv(os.path.join(p, "frames.csv"), usecols=["t_cap", "t_det_start", "t_cmd_ready"]).dropna()
        frame_times.append(np.c_[f.t_det_start - f.t_cap, f.t_cmd_ready - f.t_det_start])
        c = pd.read_csv(os.path.join(p, "cmds.csv"), usecols=["t_cmd_sent", "t_cmd_mcu"]).dropna()
        tx.append((c.t_cmd_mcu - c.t_cmd_sent).to_numpy())
        s = pd.read_csv(os.path.join(p, "servo.csv"), usecols=["t_mcu", "t_pc_recv", "t_mcu_pc"]).dropna()
        feedback.append((s.t_pc_recv - s.t_mcu_pc).to_numpy())
        period.append(s.t_mcu.diff().dropna().to_numpy() / 1e6)

    def thin(parts, low, high, n=5000):
        a = np.concatenate(parts)
        keep = (a >= low) & (a <= high) if a.ndim == 1 else ((a >= low) & (a <= high)).all(axis=1)
        a = a[keep]
        return a[np.random.default_rng(0).choice(len(a), min(n, len(a)), replace=False)].astype(np.float32)

    return (thin(frame_times, 0.0, 0.1), thin(tx, 0.0, 0.05), thin(feedback, 0.0, 0.05), thin(period, 0.005, 0.03))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Identify the servo twin from recorded HIL runs")
    ap.add_argument("--dataset", default=os.path.join("runs", "final_20261204"))
    ap.add_argument("--blocks", nargs="+", default=["A", "E", "F"], help="Blocks of full_evaluation used for training")
    ap.add_argument("--fit-runs", type=int, default=24, help="Runs used to fit the smooth model")
    ap.add_argument("--out", default=os.path.join("runs", "twin", "twin_model.npz"))
    args = ap.parse_args(argv)
    paths = training_runs(args.dataset, args.blocks)
    if not paths:
        ap.error("no training runs found")
    subset = [paths[i] for i in np.random.default_rng(0).permutation(len(paths))[:args.fit_runs]]
    store, meta = {}, {"created": datetime.now().isoformat(timespec="seconds"), "dataset": args.dataset,
                       "blocks": args.blocks, "n_runs": len(paths), "fit_runs": len(subset),
                       "runs": [os.path.basename(p) for p in paths]}
    for ax in ("p", "t"):
        fit_set = [load_axis(p, ax) for p in subset]
        runs = [load_axis(p, ax) for p in paths]
        params, _ = fit_axis(fit_set)
        curve = static_curve(params, runs)
        params, rmse = fit_axis(fit_set, curve, params)  # the dynamics again, with the curve removed
        curve = static_curve(params, runs)
        chunks, static, offsets = residual_library(params, runs, curve)
        store[f"params_{ax}"], store[f"offsets_{ax}"] = np.array(params), offsets
        store[f"curve_x_{ax}"], store[f"curve_y_{ax}"] = curve
        for d in (0, 1):
            store[f"static_{ax}_{d}"] = np.concatenate(static[d])
            store[f"static_len_{ax}_{d}"] = np.array([len(s) for s in static[d]])
        for k, c in enumerate(chunks):
            store[f"res_{ax}_{k}"] = c
        meta[f"fit_{ax}"] = {"delay_s": params[0], "tau_s": params[1], "max_speed": params[2],
                             "backlash_deg": params[3], "rmse_deg": rmse,
                             "residual_rms_by_class": [float(np.sqrt(np.mean(c ** 2))) if len(c) else None
                                                       for c in chunks],
                             "chunks_by_class": [len(c) for c in chunks],
                             "curve": {f"{x:.0f}": round(float(y), 2) for x, y in zip(*curve)},
                             "static_episodes": [len(s) for s in static],
                             "static_rms_deg": float(np.sqrt(np.mean(np.concatenate(static[0] + static[1]) ** 2)))}
        print(ax, meta[f"fit_{ax}"], flush=True)
    store["frame_times"], store["tx"], store["feedback"], store["period"] = timing(paths)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, meta=json.dumps(meta, ensure_ascii=False), **store)
    print("saved", args.out, f"({os.path.getsize(args.out) / 1024:.0f} KiB, training runs: {len(paths)})")


if __name__ == "__main__":
    main()
