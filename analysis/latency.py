"""Складові затримки контуру (п. 2 ТЗ): τ_cap, τ_det, τ_proc, τ_tx, τ_act, τ_Σ."""

import numpy as np

BOOTSTRAP_N = 20000
NAMES_UA = {
    "tau_cap": "τ_cap, захоплення кадру",
    "tau_det": "τ_det, детекція",
    "tau_proc": "τ_proc, оцінка і регулятор",
    "tau_tx": "τ_tx, передавання команди на МК",
    "tau_act": "τ_act, стала частина відпрацювання серво (a)",
    "tau_sum": "τ_Σ, сумарна",
}


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"mean": None, "std": None, "median": None, "p95": None, "min": None, "max": None, "N": 0}
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "median": float(np.median(x)), "p95": float(np.percentile(x, 95)),
            "min": float(x.min()), "max": float(x.max()), "N": int(len(x))}


def tx_samples(cmds, baud=115200):
    """τ_tx по кожній команді.

    З echo: t_cmd_mcu − t_cmd_ready (echo-мітка МК ставиться після прийому
    всього рядка, тож передавання по UART уже враховано). Без echo:
    (t_cmd_sent − t_cmd_ready) + довжина рядка / швидкість UART.
    """
    if len(cmds) == 0:
        return np.array([])
    ready = cmds["t_cmd_ready"].to_numpy(float)
    sent = cmds["t_cmd_sent"].to_numpy(float)
    length = np.array([len(f"{int(p)},{int(t)}#{int(i)}\n") for p, t, i in
                       zip(cmds["cmd_p"].fillna(0), cmds["cmd_t"].fillna(0), cmds["cmd_id"].fillna(0))])
    wire = (sent - ready) + length * 10.0 / baud
    if "t_cmd_mcu" in cmds:
        mcu = cmds["t_cmd_mcu"].to_numpy(float)
        return np.where(np.isfinite(mcu), mcu - ready, wire)
    return wire


def run_samples(run):
    """Вибірки τ_det, τ_proc, τ_tx з frames.csv і cmds.csv одного прогону."""
    f = run.frames
    out = {}
    if len(f):
        out["tau_det"] = (f["t_det_end"] - f["t_det_start"]).to_numpy(float)
        out["tau_proc"] = (f["t_cmd_ready"] - f["t_det_end"]).to_numpy(float)
    baud = run.cfg("SERIAL_BAUD", 115200)
    out["tau_tx"] = tx_samples(run.cmds, baud)
    return out


def run_latency(run):
    return {k: stats(v) for k, v in run_samples(run).items() if len(v)}


def flash_samples(flash):
    return flash["tau_cap"].to_numpy(float) if len(flash) else np.array([])


def fit_actuation(steps):
    """τ_act = a + b·|Δθ| по кожній осі (t_end − t_cmd); також мертвий час t_start − t_cmd."""
    out = {}
    for axis, part in steps.groupby("axis"):
        amp = part["amp"].abs().to_numpy(float)
        total = (part["t_end"] - part["t_cmd"]).to_numpy(float)
        dead = (part["t_start"] - part["t_cmd"]).to_numpy(float)
        ok = np.isfinite(total)
        fit = {"a": None, "b": None, "r2": None}
        if ok.sum() >= 3 and len(np.unique(amp[ok])) >= 2:
            b, a = np.polyfit(amp[ok], total[ok], 1)
            pred = a + b * amp[ok]
            ss_res = float(((total[ok] - pred) ** 2).sum())
            ss_tot = float(((total[ok] - total[ok].mean()) ** 2).sum())
            fit = {"a": float(a), "b": float(b), "r2": 1 - ss_res / ss_tot if ss_tot > 0 else None}
        per_amp = {}
        for a_val in sorted(np.unique(amp)):
            m = amp == a_val
            per_amp[f"{a_val:g}"] = {"total": stats(total[m]), "dead": stats(dead[m]),
                                     "not_settled": int((~np.isfinite(total[m])).sum())}
        # Оцінка сталої частини по кожному кроку: t_end − t_cmd − b·|Δθ| (для τ_Σ).
        const = total - (fit["b"] or 0.0) * amp if fit["b"] is not None else dead
        out[axis] = {"fit": fit, "dead_time": stats(dead), "per_amp": per_amp,
                     "const_samples": const[np.isfinite(const)].tolist()}
    return out


def total_delay(samples, seed=0):
    """τ_Σ = сума незалежних складових: розподіл бутстрепом (випадкова вибірка з кожної)."""
    rng = np.random.default_rng(seed)
    parts = {k: np.asarray(v, float)[np.isfinite(v)] for k, v in samples.items()}
    parts = {k: v for k, v in parts.items() if len(v)}
    if not parts:
        return np.array([]), []
    total = np.zeros(BOOTSTRAP_N)
    for v in parts.values():
        total += rng.choice(v, BOOTSTRAP_N)
    return total, sorted(parts)


def latency_report(run_list=(), flash_runs=(), step_runs=(), act_axis="pan"):
    """Звіт про затримку з кількох джерел -> (dict для latency.json, вибірки для графіків)."""
    samples = {"tau_cap": [], "tau_det": [], "tau_proc": [], "tau_tx": []}
    for run in run_list:
        for k, v in run_samples(run).items():
            samples[k].extend(np.asarray(v, float).tolist())
    for run in flash_runs:
        samples["tau_cap"].extend(flash_samples(run.extra.get("flash", [])).tolist())
    act = {}
    steps_all = []
    for run in step_runs:
        if "steps" in run.extra:
            steps_all.append(run.extra["steps"])
    if steps_all:
        import pandas as pd
        steps = pd.concat(steps_all, ignore_index=True)
        act = fit_actuation(steps)
        axis = act_axis if act_axis in act else next(iter(act))
        samples["tau_act"] = act[axis]["const_samples"]
    else:
        steps = None

    report = {"components": {k: stats(v) for k, v in samples.items()}}
    total, used = total_delay(samples)
    report["tau_sum"] = stats(total)
    report["tau_sum_components"] = used
    missing = [k for k in ("tau_cap", "tau_det", "tau_proc", "tau_tx", "tau_act") if k not in used]
    report["tau_sum_missing"] = missing
    report["horizon_recommended_s"] = report["tau_sum"]["mean"]
    report["horizon_p95_s"] = report["tau_sum"]["p95"]
    report["actuation"] = {ax: {k: v for k, v in d.items() if k != "const_samples"} for ax, d in act.items()}
    report["actuation_axis_for_sum"] = act_axis if act else None
    return report, {"samples": samples, "total": total, "steps": steps, "act": act}


def latency_table(report):
    """Рядки таблиці для розділу 4: складова, mean, std, median, p95, min, max, N (мс)."""
    rows = []
    comps = dict(report["components"])
    comps["tau_sum"] = report["tau_sum"]
    for key, st in comps.items():
        row = {"складова": NAMES_UA.get(key, key), "key": key}
        for f in ("mean", "std", "median", "p95", "min", "max"):
            row[f"{f}_ms"] = None if st[f] is None else round(st[f] * 1000, 2)
        row["N"] = st["N"]
        rows.append(row)
    return rows
