"""Prediction horizon from the latency identification results (--horizon auto)."""

import json
import os

LATENCY_FILE = os.path.join("_latency", "latency.json")


def latency_path(runs_dir="runs"):
    return os.path.join(runs_dir, LATENCY_FILE)


def recommended_horizon(runs_dir="runs"):
    """horizon_recommended_s = mean(τ_Σ) from runs/_latency/latency.json (analyze.py latency).

    Returns (horizon, s; path). If the file or the key is missing -- FileNotFoundError /
    KeyError with a hint on how to obtain it.
    """
    path = latency_path(runs_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"--horizon auto: {path} not found. Measure the latency first: identify.py flash/step "
            "and python analyze.py latency ... (docs/METRICS.md, section 10), or set --horizon to a number.")
    with open(path, encoding="utf-8") as fh:
        value = json.load(fh).get("horizon_recommended_s")
    if value is None:
        raise KeyError(f"--horizon auto: {path} has no horizon_recommended_s (τ_Σ not computed).")
    return float(value), path
