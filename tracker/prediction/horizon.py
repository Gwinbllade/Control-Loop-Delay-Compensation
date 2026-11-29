"""Горизонт прогнозу з результатів ідентифікації затримки (--horizon auto)."""

import json
import os

LATENCY_FILE = os.path.join("_latency", "latency.json")


def latency_path(runs_dir="runs"):
    return os.path.join(runs_dir, LATENCY_FILE)


def recommended_horizon(runs_dir="runs"):
    """horizon_recommended_s = mean(τ_Σ) з runs/_latency/latency.json (analyze.py latency).

    Повертає (горизонт, с; шлях). Якщо файлу чи ключа немає -- FileNotFoundError /
    KeyError з підказкою, як його отримати.
    """
    path = latency_path(runs_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"--horizon auto: немає {path}. Спершу виміряйте затримку: identify.py flash/step "
            "і python analyze.py latency ... (docs/METRICS.md, розділ 10), або задайте --horizon числом.")
    with open(path, encoding="utf-8") as fh:
        value = json.load(fh).get("horizon_recommended_s")
    if value is None:
        raise KeyError(f"--horizon auto: у {path} немає horizon_recommended_s (τ_Σ не пораховано).")
    return float(value), path
