"""Aggregation of runs (item 6 of the spec) and testing of hypotheses H1–H4 (item 7)."""

import math

import numpy as np
import pandas as pd
from scipy import stats as sps

GROUP_KEYS = ["scenario", "mode", "horizon_s", "filter"]
MAIN_METRICS = ["e_rms", "e_mean_abs", "e_p95", "e_max", "center_ratio", "fov_ratio", "n_losses",
                "t_reacq_mean", "pred_err_rms", "overshoot_deg", "settle_s", "n_osc", "omega_max",
                "e_img_rms", "fps", "loop_hz", "frame_drops", "cmd_rate_hz", "cpu_load"]
ALPHA = 0.05


def _key(df):
    df = df.copy()
    for k in GROUP_KEYS:
        if k not in df:
            df[k] = None
    df["horizon_s"] = pd.to_numeric(df["horizon_s"], errors="coerce").fillna(0.0).round(4)
    df[["scenario", "mode", "filter"]] = df[["scenario", "mode", "filter"]].fillna("-")
    return df


def ci95(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return None
    return float(sps.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n))


def group_table(results, metrics=MAIN_METRICS):
    """mean, std, 95 % CI (t-distribution), N for each group (scenario, mode, horizon, filter)."""
    df = _key(results)
    rows = []
    for key, part in df.groupby(GROUP_KEYS, dropna=False):
        row = dict(zip(GROUP_KEYS, key))
        row["N"] = len(part)
        for m in metrics:
            if m not in part:
                continue
            x = pd.to_numeric(part[m], errors="coerce").dropna()
            if len(x) == 0:
                continue
            row[f"{m}_mean"] = float(x.mean())
            row[f"{m}_std"] = float(x.std(ddof=1)) if len(x) > 1 else 0.0
            row[f"{m}_ci95"] = ci95(x)
            row[f"{m}_n"] = len(x)
        rows.append(row)
    return pd.DataFrame(rows)


def paired(results, scenario, a_sel, b_sel, metric="e_rms"):
    """Pairs of repeats (repeat) of two configurations of one scenario -> (a, b)."""
    df = _key(results)
    df = df[df["scenario"] == scenario]

    def pick(sel):
        part = df
        for k, v in sel.items():
            part = part[np.isclose(part[k], v)] if k == "horizon_s" else part[part[k] == v]
        return part.set_index("repeat")[metric]
    a, b = pick(a_sel), pick(b_sel)
    common = a.index.intersection(b.index).dropna()
    a = pd.to_numeric(a.loc[common], errors="coerce")
    b = pd.to_numeric(b.loc[common], errors="coerce")
    ok = a.notna() & b.notna()
    return a[ok].to_numpy(float), b[ok].to_numpy(float)


def wilcoxon(a, b, alternative="less"):
    """Paired Wilcoxon test: H_alt -- a < b (alternative='less')."""
    if len(a) < 2:
        return None
    d = a - b
    if np.allclose(d, 0):
        return 1.0
    try:
        return float(sps.wilcoxon(a, b, alternative=alternative).pvalue)
    except ValueError:
        return None


def _configs(df, mode):
    """All (horizon, filter) of a mode in a scenario."""
    part = df[df["mode"] == mode]
    return sorted({(h, f) for h, f in zip(part["horizon_s"], part["filter"])})


def comparison_table(results, metric="e_rms", baselines=("reactive", "pred_img")):
    """pred_ang (each horizon and filter) vs reactive and pred_img: Δ %, Wilcoxon."""
    df = _key(results)
    rows = []
    for scenario in sorted(df["scenario"].unique()):
        sdf = df[df["scenario"] == scenario]
        for h, flt in _configs(sdf, "pred_ang"):
            for base in baselines:
                for bh, bf in _configs(sdf, base):
                    a, b = paired(results, scenario, {"mode": "pred_ang", "horizon_s": h, "filter": flt},
                                  {"mode": base, "horizon_s": bh, "filter": bf}, metric)
                    if len(a) == 0:
                        continue
                    rows.append({"scenario": scenario, "metric": metric,
                                 "pred_ang_horizon_s": h, "pred_ang_filter": flt,
                                 "baseline": base, "baseline_horizon_s": bh, "baseline_filter": bf,
                                 "n_pairs": len(a), "pred_ang_mean": a.mean(), "baseline_mean": b.mean(),
                                 "delta_pct": (a.mean() - b.mean()) / b.mean() * 100 if b.mean() else None,
                                 "wilcoxon_p_less": wilcoxon(a, b, "less"),
                                 "wilcoxon_p_two_sided": wilcoxon(a, b, "two-sided")})
    return pd.DataFrame(rows)


def _verdict(ok, p):
    if ok is None:
        return "no data"
    if ok and p is not None and p < ALPHA:
        return "confirmed"
    if ok:
        return "trend present, not statistically significant"
    return "not confirmed"


def _main_filter(part):
    """Filter of the pred_ang horizon sweep: the one with the most distinct horizons
    (on a tie -- the most runs). The matrix has other filters only at h = τ,
    so they must not be mixed with the sweep in H1–H4."""
    if part.empty:
        return None
    counts = part.groupby("filter")["horizon_s"].agg(["nunique", "size"])
    return counts.sort_values(["nunique", "size"], ascending=False, kind="stable").index[0]


def _best_horizon(df, scenario, tau):
    """pred_ang horizon nearest to τ (for H1–H3, so as not to iterate over all);
    filter -- the filter of the horizon sweep (_main_filter)."""
    part = df[(df["scenario"] == scenario) & (df["mode"] == "pred_ang")]
    if part.empty:
        return None, None
    part = part[part["filter"] == _main_filter(part)]
    combos = sorted({(h, f) for h, f in zip(part["horizon_s"], part["filter"])})
    if tau is None:
        return combos[0]
    return min(combos, key=lambda c: (abs(c[0] - tau), c[1]))


def hypotheses(results, omega_tables=None, tau=None):
    """Verdicts H1–H4. Returns a list of dicts (for hypotheses.md and JSON)."""
    df = _key(results)
    out = []

    # H1: e_rms pred_ang < reactive.
    for scenario in sorted(df["scenario"].unique()):
        h, f = _best_horizon(df, scenario, tau)
        base = _configs(df[df["scenario"] == scenario], "reactive")
        if h is None or not base:
            out.append({"id": "H1", "scenario": scenario, "verdict": "no data"})
            continue
        a, b = paired(results, scenario, {"mode": "pred_ang", "horizon_s": h, "filter": f},
                      {"mode": "reactive", "horizon_s": base[0][0], "filter": base[0][1]})
        p = wilcoxon(a, b)
        ok = None if len(a) == 0 else a.mean() < b.mean()
        out.append({"id": "H1", "scenario": scenario, "pred_ang": f"h={h} {f}", "n_pairs": len(a),
                    "pred_ang_e_rms": a.mean() if len(a) else None,
                    "reactive_e_rms": b.mean() if len(b) else None, "p": p, "verdict": _verdict(ok, p)})

    # H2: e_rms and pred_err_rms pred_ang < pred_img; the difference grows with ω (C1).
    for scenario in sorted(df["scenario"].unique()):
        h, f = _best_horizon(df, scenario, tau)
        img = _configs(df[df["scenario"] == scenario], "pred_img")
        if h is None or not img:
            out.append({"id": "H2", "scenario": scenario, "verdict": "no data"})
            continue
        same = [c for c in img if c[1] == f]  # pred_img with the same filter, if present
        img = same or img
        res = {"id": "H2", "scenario": scenario}
        verdicts = []
        for metric in ("e_rms", "pred_err_rms"):
            a, b = paired(results, scenario, {"mode": "pred_ang", "horizon_s": h, "filter": f},
                          {"mode": "pred_img", "horizon_s": img[0][0], "filter": img[0][1]}, metric)
            p = wilcoxon(a, b)
            ok = None if len(a) == 0 else a.mean() < b.mean()
            res[f"{metric}_p"] = p
            res[f"{metric}_pred_ang"] = a.mean() if len(a) else None
            res[f"{metric}_pred_img"] = b.mean() if len(b) else None
            verdicts.append(_verdict(ok, p))
        res["verdict"] = verdicts[0] if verdicts[0] == verdicts[1] else f"e_rms: {verdicts[0]}; pred_err: {verdicts[1]}"
        out.append(res)
    if omega_tables:
        growth = omega_growth(_c1_tables(df, omega_tables, tau), tau)
        if growth is not None:
            out.append({"id": "H2", "scenario": "C1 (growth with ω)", **growth})

    # H3: omega_max pred_ang > reactive (C1).
    c1 = df[df["scenario"].astype(str).str.upper() == "C1"]
    if not c1.empty and "omega_max" in c1:
        h, f = _best_horizon(df, c1["scenario"].iat[0], tau)
        base = _configs(c1, "reactive")
        if h is not None and base:
            a, b = paired(results, c1["scenario"].iat[0], {"mode": "pred_ang", "horizon_s": h, "filter": f},
                          {"mode": "reactive", "horizon_s": base[0][0], "filter": base[0][1]}, "omega_max")
            p = wilcoxon(b, a)  # reactive < pred_ang
            ok = None if len(a) == 0 else a.mean() > b.mean()
            out.append({"id": "H3", "scenario": "C1", "n_pairs": len(a),
                        "pred_ang_omega_max": a.mean() if len(a) else None,
                        "reactive_omega_max": b.mean() if len(b) else None, "p": p, "verdict": _verdict(ok, p)})
        else:
            out.append({"id": "H3", "scenario": "C1", "verdict": "no data"})
    else:
        out.append({"id": "H3", "scenario": "C1", "verdict": "no data"})

    # H4: minimum of e_rms(horizon) near τ.
    for scenario in sorted(df["scenario"].unique()):
        part = df[(df["scenario"] == scenario) & (df["mode"] == "pred_ang")]
        part = part[part["filter"] == _main_filter(part)]
        curve = part.groupby("horizon_s")["e_rms"].mean().dropna()
        if len(curve) < 3 or tau is None:
            out.append({"id": "H4", "scenario": scenario, "verdict": "no data"
                        + ("" if tau is not None else " (τ not given: --latency)")})
            continue
        h_min = float(curve.idxmin())
        nearest = float(min(curve.index, key=lambda x: abs(x - tau)))
        ok = h_min == nearest or abs(h_min - tau) <= 0.25 * tau
        out.append({"id": "H4", "scenario": scenario, "tau_s": tau, "horizon_argmin_s": h_min,
                    "curve": {f"{k:g}": float(v) for k, v in curve.items()},
                    "verdict": "confirmed" if ok else "not confirmed"})
    return out


def _c1_tables(df, omega_tables, tau):
    """ω tables of only those pred_ang / pred_img runs that are compared in H2
    (pred_ang -- the horizon nearest to τ, the sweep filter; pred_img -- the same filter)."""
    c1 = df[df["scenario"].astype(str).str.upper() == "C1"]
    if c1.empty or "run_id" not in c1:
        return omega_tables
    h, f = _best_horizon(df, c1["scenario"].iat[0], tau)
    ang = c1[(c1["mode"] == "pred_ang") & (c1["horizon_s"] == h) & (c1["filter"] == f)]
    img = c1[c1["mode"] == "pred_img"]
    if (img["filter"] == f).any():
        img = img[img["filter"] == f]
    keep = set(ang["run_id"]) | set(img["run_id"])
    return [t for t in omega_tables
            if t["mode"].iat[0] not in ("pred_ang", "pred_img") or t["run_id"].iat[0] in keep]


def omega_growth(omega_tables, tau=None):
    """C1: difference e_rms(pred_img) − e_rms(pred_ang) per ω step and its Spearman correlation with ω."""
    df = pd.concat(omega_tables, ignore_index=True) if omega_tables else pd.DataFrame()
    if df.empty or not {"pred_ang", "pred_img"} <= set(df["mode"]):
        return None
    mean = df.groupby(["mode", "omega_step"])["e_rms"].mean().unstack(0)
    if "pred_ang" not in mean or "pred_img" not in mean:
        return None
    diff = (mean["pred_img"] - mean["pred_ang"]).dropna()
    if len(diff) < 3:
        return None
    rho, p = sps.spearmanr(diff.index, diff.to_numpy())
    return {"rho": float(rho), "p": float(p), "diff_by_omega": {f"{k:g}": float(v) for k, v in diff.items()},
            "verdict": _verdict(rho > 0, p / 2 if rho > 0 else 1.0)}


def hypotheses_markdown(items):
    names = {"H1": "e_rms pred_ang < reactive",
             "H2": "e_rms and pred_err_rms pred_ang < pred_img, the difference grows with ω",
             "H3": "omega_max pred_ang > reactive",
             "H4": "minimum of e_rms(horizon) near τ"}
    lines = ["# Hypothesis testing", "",
             f"Significance level α = {ALPHA}; paired Wilcoxon test over repeats of one scenario.", ""]
    for hid in ("H1", "H2", "H3", "H4"):
        lines += [f"## {hid}: {names[hid]}", "", "| scenario | verdict | details |", "|---|---|---|"]
        for it in (i for i in items if i["id"] == hid):
            details = ", ".join(f"{k}={_fmt(v)}" for k, v in it.items() if k not in ("id", "scenario", "verdict"))
            lines.append(f"| {it['scenario']} | {it['verdict']} | {details} |")
        lines.append("")
    return "\n".join(lines)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items()) + "}"
    return str(v)
