"""Pre-registered analysis of the final campaign (docs/FINAL_CAMPAIGN.md): tables and the report for the thesis.

    python tools/analyze_campaign.py runs/campaigns/final_campaign_hil

Writes <group>/report/report.md and the tables (*.csv). Only valid runs are used; the invalid ones are counted.
Primary metric: e_view_mean -- the angle between the true optical axis and the direction to the target (truth.csv).
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.io import load_run  # noqa: E402
from analysis.metrics import run_geometry, servo_direction, sphere_angle  # noqa: E402

PRIMARY = "e_view_mean"
MARGIN = 0.3  # equivalence margin for the primary metric, °
SECONDARY = ["e_view_rms", "e_view_p95", "n_losses_filt", "in_frame_ratio", "e_view_first10", "e_view_after10",
             "e_mean_abs_filt", "e_mean_abs_raw"]
LOWER_IS_BETTER = {"in_frame_ratio": False}
N_BOOT = 10000
MAIN = ["ema", "ema_nofb", "ema_pi", "img_kalman", "ab", "kalman", "taimm"]
NAMES = {"ema": "реактивний (EMA)", "ema_nofb": "реактивний без потенціометрів", "ema_pi": "реактивний + ПІ",
         "img_kalman": "Калман у кадрі", "ab": "α-β у кутах", "kalman": "Калман у кутах", "taimm": "TA-IMM-FF",
         "taimm_fixed": "TA-IMM-FF, затримка задана", "abl_no_imm": "без IMM (лише CV)",
         "abl_no_ff": "без прямого зв'язку", "abl_ff_always": "прямий зв'язок завжди повний",
         "abl_fixed_horizon": "сталий горизонт 250 мс", "abl_fixed_lag": "запізнення приводу задане",
         "abl_no_interval": "без інтервальної прив'язки", "abl_no_coast_clamp": "без межі ведення наосліп",
         "ab_lab": "α-β у кутах", "kalman_lab": "Калман у кутах", "img_kalman_lab": "Калман у кадрі",
         "taimm_lab": "TA-IMM-FF"}
R_FAMILY = [("taimm", "ab"), ("taimm", "kalman"), ("taimm", "ema_pi"), ("taimm", "ema"), ("taimm", "ema_nofb"),
            ("taimm", "img_kalman"), ("ab", "ema_pi"), ("kalman", "ema_pi"), ("ab", "kalman"), ("ema_pi", "ema"),
            ("ema", "ema_nofb"), ("img_kalman", "ema")]
L_FAMILY = [("taimm_lab", "ab_lab"), ("taimm_lab", "kalman_lab"), ("taimm_lab", "ema"), ("ab_lab", "ema"),
            ("img_kalman_lab", "ema")]
ABLATION = ["taimm_fixed", "abl_no_imm", "abl_no_ff", "abl_ff_always", "abl_fixed_horizon", "abl_fixed_lag",
            "abl_no_interval", "abl_no_coast_clamp"]
ABL_CONDITIONS = ["R_cf5", "R_c3", "R_c1", "U_t240_once"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def boot_ci(x, rng):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    means = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def wilcoxon_p(d):
    d = np.asarray(d, float)
    if len(d) < 2 or np.allclose(d, 0):
        return np.nan
    return float(stats.wilcoxon(d).pvalue)


def verdict(mean, lo, hi, p_adj, margin):
    """Classification of a difference a − b (lower is better)."""
    if np.isfinite(hi) and hi < 0 and p_adj < 0.05:
        better = "краще"
        return better + (" (у межах ±%.1f°)" % margin if margin and lo > -margin else "")
    if np.isfinite(lo) and lo > 0 and p_adj < 0.05:
        return "гірше" + (" (у межах ±%.1f°)" % margin if margin and hi < margin else "")
    if margin and np.isfinite(lo) and lo > -margin and hi < margin:
        return "рівноцінно (±%.1f°)" % margin
    return "не встановлено"


def contrasts(cell, pairs, metric, unit_label, rng, margin=None):
    """Paired differences a − b over units (rows of `cell`: unit × method), Holm within the family."""
    rows = []
    for a, b in pairs:
        if a not in cell or b not in cell:
            continue
        d = (cell[a] - cell[b]).dropna()
        lo, hi = boot_ci(d, rng)
        rows.append({"a": a, "b": b, "n": len(d), "mean_a": cell[a].reindex(d.index).mean(),
                     "mean_b": cell[b].reindex(d.index).mean(), "diff": d.mean(), "ci_lo": lo, "ci_hi": hi,
                     "wins_a": int((d < 0).sum()), "p": wilcoxon_p(d), "unit": unit_label})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].fillna(1.0))
        sign = 1 if LOWER_IS_BETTER.get(metric, True) else -1
        out["verdict"] = [verdict(sign * r["diff"], *sorted((sign * r["ci_lo"], sign * r["ci_hi"])),
                                  r["p_holm"], margin) for _, r in out.iterrows()]
        out.insert(0, "metric", metric)
    return out


def md_table(df, floatfmt=".2f"):
    if df is None or not len(df):
        return "_немає даних_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("—" if not np.isfinite(v) else (f"{v:.2g}" if c.startswith("p") else format(v, floatfmt)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def readable(df):
    df = df.copy()
    for c in ("a", "b", "method"):
        if c in df:
            df[c] = df[c].map(lambda m: NAMES.get(m, m))
    return df


def minute_slopes(group, runs):
    """Long runs: e_view per minute and its trend, °/min."""
    rows = []
    for _, r in runs.iterrows():
        path = os.path.join(group, r["run"])
        if not os.path.isdir(path):
            continue
        run = load_run(path)
        tr = run.truth
        tr = tr[tr["visible"].fillna(1) > 0.5].dropna(subset=["phi_ref_p", "cam_pan"])
        geom = run_geometry(run)
        e = sphere_angle(servo_direction(tr["phi_ref_p"], tr["phi_ref_t"], geom),
                         servo_direction(tr["cam_pan"], tr["cam_tilt"], geom))
        minute = ((tr["t_display"] - tr["t_display"].iloc[0]) // 60).astype(int).to_numpy()
        per = pd.Series(e).groupby(minute).mean()
        slope = float(np.polyfit(per.index.to_numpy(float), per.to_numpy(), 1)[0]) if len(per) >= 3 else np.nan
        row = {"method": r["method"], "repeat": r["repeat"], "slope_deg_per_min": slope,
               "first_min": per.iloc[0], "last_min": per.iloc[-1]}
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Analysis of the final campaign")
    ap.add_argument("group")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out_dir = args.out or os.path.join(args.group, "report")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    res = pd.read_csv(os.path.join(args.group, "results.csv"))
    res["valid"] = res["valid"].astype(str).str.lower() == "true"
    with open(os.path.join(args.group, "campaign.json"), encoding="utf-8") as fh:
        planned = json.load(fh)["runs"]
    ok = res[res["valid"]].copy()
    rep = []
    w = rep.append
    w("# Підсумкова кампанія: результати\n")
    w(f"Папка: `{args.group}`. Заплановано прогонів: {len(planned)}, записано: {len(res)}, справних: {len(ok)}"
      f" (зіпсованих після повторів: {int((~res['valid']).sum())}). Основна метрика — `{PRIMARY}`: кут між справжньою "
      f"оптичною віссю і напрямом на ціль, °. Одиниця аналізу — умова (середнє за повторами), різниця «a − b»: "
      f"від'ємна — a точніший. 95 % ДІ — бутстреп за одиницями; p — Вілкоксон (двобічний), поправка Холма в межах "
      f"сімейства; межа рівноцінності ±{MARGIN}°.\n")
    bad = res[~res["valid"]].groupby(["block", "method"]).size().rename("n").reset_index()
    if len(bad):
        w("Зіпсовані прогони (не входять до аналізу):\n\n" + md_table(readable(bad)))
    missing = pd.DataFrame(planned)[["index", "condition", "method"]]
    missing = missing[~missing["index"].isin(ok["index"])]
    if len(missing):
        w(f"Без справного прогону: {len(missing)} комірок «умова × метод × повтор».\n")

    means = ok.groupby(["block", "condition", "method"]).mean(numeric_only=True).reset_index()
    means.to_csv(os.path.join(out_dir, "condition_means.csv"), index=False)
    tables = {}

    # ---------------- R: realistic camera
    r = means[means.block == "R"]
    if len(r):
        cell = r.pivot(index="condition", columns="method", values=PRIMARY)[[m for m in MAIN if m in set(r.method)]]
        w("\n## 1. Реалістична камера (блок R): 8 кадр/с, затримка 130–240 мс, регулятор вважає 160 мс\n")
        w("Середня похибка за умовами, °:\n\n" + md_table(readable(cell.reset_index().rename(columns=NAMES))))
        summary = pd.DataFrame({"method": cell.columns, "mean": cell.mean().values,
                                "mean_rank": cell.rank(axis=1).mean().values})
        for m2 in ("e_view_p95", "n_losses_filt", "in_frame_ratio", "e_view_first10"):
            summary[m2] = [r[r.method == m][m2].mean() for m in cell.columns]
        w("\nПідсумок (середнє за умовами, середній ранг; 1 — найкращий):\n\n" + md_table(readable(summary)))
        complete = cell.dropna()
        if len(complete) >= 3 and complete.shape[1] >= 3:
            fr = stats.friedmanchisquare(*[complete[c] for c in complete.columns])
            w(f"\nКритерій Фрідмана ({complete.shape[1]} методів, {len(complete)} умов): χ² = {fr.statistic:.1f}, "
              f"p = {fr.pvalue:.2g}.\n")
        con = contrasts(cell, R_FAMILY, PRIMARY, "умова", rng, MARGIN)
        w("\nПорівняння (сімейство R):\n\n" + md_table(readable(con[["a", "b", "n", "mean_a", "mean_b", "diff",
                                                                     "ci_lo", "ci_hi", "wins_a", "p", "p_holm",
                                                                     "verdict"]])))
        sec = []
        for metric in SECONDARY:
            c2 = r.pivot(index="condition", columns="method", values=metric)
            sec.append(contrasts(c2, [p for p in R_FAMILY if p[0] == "taimm"][:3], metric, "умова", rng))
        sec = pd.concat(sec)
        w("\nДругорядні метрики, TA-IMM-FF проти α-β, Калмана і ПІ (Холм у межах метрики):\n\n"
          + md_table(readable(sec[["metric", "a", "b", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi", "p_holm",
                                   "verdict"]])))
        tables["R_contrasts"] = pd.concat([con, sec])

    # ---------------- C1: angular speed limit
    c1 = ok[ok.condition.isin(["R_c1", "L_c1"])]
    if len(c1):
        t = c1.groupby(["condition", "method"])[["e_view_mean", "omega_max_filt", "lost_frac_fast_filt",
                                                 "n_losses_filt"]].mean().reset_index()
        w("\n## 2. Розвороти і межа кутової швидкості (C1)\n\n" + md_table(readable(t)))
        tables["C1"] = t

    # ---------------- U: knowledge of the delay
    u = ok[ok.block == "U"]
    if len(u):
        w("\n## 3. Що регулятор знає про затримку (блок U)\n\n"
          "`exact` — задано справжню, `once` — 160 мс (виміряно один раз), `none` — 50 мс (не вимірювали); "
          "`var` — затримка змінна 130–240 мс.\n\n")
        t = u.groupby(["condition", "method"])[PRIMARY].agg(["mean", "std", "count"]).reset_index()
        w(md_table(readable(t)))
        pairs = [("taimm", "ab"), ("taimm", "kalman"), ("taimm", "taimm_fixed")]
        rows = []
        for cond, g in u.groupby("condition"):
            piv = g.pivot_table(index="repeat", columns="method", values=PRIMARY)
            for a, b in pairs:
                if a in piv and b in piv:
                    d = (piv[a] - piv[b]).dropna()
                    ci = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d)) if len(d) > 1 else (np.nan,) * 2
                    rows.append({"condition": cond, "a": a, "b": b, "n": len(d), "diff": d.mean(),
                                 "ci_lo": ci[0], "ci_hi": ci[1]})
        ut = pd.DataFrame(rows)
        w("\nРізниці в межах умови (пари за повтором, ДІ Стьюдента, n = 3 — орієнтовно):\n\n" + md_table(readable(ut)))
        exact = u[u.condition.str.endswith("_exact") & (u.method == "taimm_fixed")]
        rows = []
        for cond, g in u[u.method == "taimm"].groupby("condition"):
            T = cond.split("_")[1]
            ref = exact[exact.condition == f"U_{T}_exact"][PRIMARY]
            if len(ref) and T.startswith("t"):
                rows.append({"condition": cond, "taimm_online": g[PRIMARY].mean(),
                             "taimm_exact_delay": ref.mean(), "cost_of_not_knowing": g[PRIMARY].mean() - ref.mean()})
        w("\nЦіна незнання затримки для самого TA-IMM-FF (онлайн-оцінка проти точно заданої затримки):\n\n"
          + md_table(pd.DataFrame(rows)))
        tables["U"] = ut

    # ---------------- ablation
    ab = ok[ok.condition.isin(ABL_CONDITIONS)]
    if len(ab) and "abl_no_imm" in set(ab.method):
        piv = ab.pivot_table(index=["condition", "repeat"], columns="method", values=PRIMARY)
        con = contrasts(piv, [(v, "taimm") for v in ABLATION], PRIMARY, "умова × повтор", rng, MARGIN)
        w("\n## 4. Абляція TA-IMM-FF (умови " + ", ".join(ABL_CONDITIONS) + ")\n\n"
          "Різниця «варіант − повний метод»: додатна — складова допомагає. Одиниця — пара «умова × повтор» "
          "(повтори однієї умови не незалежні, тому p орієнтовні).\n\n"
          + md_table(readable(con[["a", "n", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi", "p_holm", "verdict"]])))
        per = ab.groupby(["condition", "method"])[PRIMARY].mean().unstack()
        per = per.sub(per["taimm"], axis=0).drop(columns="taimm")
        w("\nЗа умовами (варіант − повний), °:\n\n" + md_table(per.reset_index().rename(columns=NAMES)))
        tables["ablation"] = con

    # ---------------- L: laboratory camera
    lab = means[means.block == "L"]
    if len(lab):
        cell = lab.pivot(index="condition", columns="method", values=PRIMARY)
        w("\n## 5. Лабораторна камера (блок L): 30 кадр/с, 50 мс, затримка відома\n\n"
          + md_table(cell.reset_index().rename(columns=NAMES)))
        con = contrasts(cell, L_FAMILY, PRIMARY, "умова", rng, MARGIN)
        w("\n" + md_table(readable(con[["a", "b", "n", "diff", "ci_lo", "ci_hi", "p_holm", "verdict"]]))
          + "\nЧотири умови: мінімальне p Вілкоксона 0.125, тож «краще/гірше» тут недосяжне, лише межі ефекту.\n")
        tables["L"] = con

    # ---------------- S: potentiometer vs optical axis
    s = ok[ok.block == "S"]
    base = ok[ok.condition == "R_cf5"]
    if len(s) and len(base):
        rows = []
        for (cond, m), g in s.groupby(["condition", "method"]):
            b = base[base.method == m].set_index("repeat")[PRIMARY]
            d = (g.set_index("repeat")[PRIMARY] - b).dropna()
            rows.append({"condition": cond, "method": m, "e_view": g[PRIMARY].mean(), "nominal": b.mean(),
                         "degradation": d.mean(), "pot_metric": g["e_mean_abs_filt"].mean(),
                         "pot_minus_view": (g["e_mean_abs_filt"] - g[PRIMARY]).mean()})
        st = pd.DataFrame(rows)
        w("\n## 6. Розбіжність потенціометра й оптичної осі (блок S, умова R_cf5)\n\n"
          "`degradation` — приріст похибки справжньої осі проти номінальної умови; `pot_minus_view` — наскільки "
          "метрика за потенціометром відрізняється від справжньої.\n\n" + md_table(readable(st)))
        tables["S"] = st

    # ---------------- D: long runs
    d = ok[ok.block == "D"]
    if len(d):
        sl = minute_slopes(args.group, d)
        if len(sl):
            w("\n## 7. Тривала робота (блок D, 10 хв)\n\n" + md_table(readable(sl)))
            tables["D"] = sl

    # ---------------- metric agreement
    if {"e_mean_abs_filt", "e_mean_abs_raw"} <= set(ok.columns):
        w("\n## 8. Узгодженість метрик\n\n")
        for other in ("e_mean_abs_filt", "e_mean_abs_raw"):
            x = ok[[PRIMARY, other]].dropna()
            w(f"- `{other}` проти `{PRIMARY}`: кореляція {x.corr().iloc[0, 1]:.3f}, середня різниця "
              f"{(x[other] - x[PRIMARY]).mean():+.2f}°.\n")

    for name, t in tables.items():
        t.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("".join(rep))
    print("report:", os.path.join(out_dir, "report.md"))


if __name__ == "__main__":
    main()
