"""Post-hoc checks of the final campaign (not pre-registered, docs/FINAL_CAMPAIGN.md, section 7).

1. Potentiometer glitch share by method and the R family without runs with glitches > 10 % (pan or tilt).
2. Session split: runs before / after the pause (by `finished`), method differences within each session.

    python tools/campaign_sensitivity.py runs/campaigns/final_campaign_hil [--pause 2026-12-05T08:00]
Writes <group>/report/sensitivity.txt.
"""
import argparse
import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import analyze_campaign as ac  # noqa: E402

GLITCH_MAX = 10.0  # % of samples with |raw - filtered| > 5°


def r_family(df, out, label):
    m = df[df.block == "R"].groupby(["condition", "method"])[ac.PRIMARY].mean().unstack()
    res = ac.contrasts(m, ac.R_FAMILY, ac.PRIMARY, "condition", np.random.default_rng(0), ac.MARGIN)
    print(f"\n== Сімейство R, {label}", file=out)
    cols = ["a", "b", "n", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi", "p_holm", "verdict"]
    print(res[cols].round(3).to_string(index=False), file=out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("group")
    ap.add_argument("--pause", default="2026-12-05T08:00", help="time between the two sessions")
    args = ap.parse_args(argv)
    res = pd.read_csv(os.path.join(args.group, "results.csv"))
    res = res[res["valid"].astype(str).str.lower() == "true"].copy()
    res["session"] = np.where(pd.to_datetime(res["finished"]) < pd.Timestamp(args.pause), 1, 2)
    res["gl"] = res[["gl_p", "gl_t"]].max(axis=1)
    out = io.StringIO()

    r = res[res.block == "R"]
    t = r.groupby("method").agg(gl_t=("gl_t", "mean"), gl_p=("gl_p", "mean"),
                                over_10=("gl", lambda x: (x > GLITCH_MAX).mean()), n=("gl", "size"))
    print("== Частка глітчів потенціометрів у блоці R, % відліків; over_10 — частка прогонів > 10 %", file=out)
    print(t.round(3).to_string(), file=out)

    r_family(res, out, "усі справні (як зареєстровано)")
    clean = res[res.gl <= GLITCH_MAX]
    print(f"\nВиключено за глітчами > {GLITCH_MAX:.0f} %: {(res.gl > GLITCH_MAX).sum()} прогонів", file=out)
    r_family(clean, out, f"без прогонів із глітчами > {GLITCH_MAX:.0f} % (post hoc)")

    print(f"\n== Сесії: {res.groupby('session').size().to_dict()} (межа {args.pause})", file=out)
    p = r.pivot_table(index=["condition", "repeat"], columns="method", values=ac.PRIMARY)
    p["session"] = r.groupby(["condition", "repeat"]).session.max()
    for a, b in [("taimm", "kalman"), ("taimm", "ab"), ("kalman", "ab"), ("kalman", "ema_pi")]:
        d = (p[a] - p[b]).groupby(p["session"]).agg(["mean", "count"]).round(2)
        print(f"{a} − {b} за сесіями (пари умова × повтор):\n{d.to_string()}", file=out)
    s = r.groupby(["condition", "method", "session"])[ac.PRIMARY].mean().unstack().dropna()
    diff = s[2] - s[1]
    print(f"Сесія 2 − сесія 1 (комірки умова × метод в обох сесіях): середнє {diff.mean():.2f}°, "
          f"медіана {diff.median():.2f}°, n = {len(diff)}, Вілкоксон p = {ac.wilcoxon_p(diff.values):.2f}", file=out)

    path = os.path.join(args.group, "report", "sensitivity.txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(out.getvalue())
    print("written:", path)


if __name__ == "__main__":
    main()
