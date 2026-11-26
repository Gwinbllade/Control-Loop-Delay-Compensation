"""Графіки для звіту: PNG 300 dpi + SVG (п. 6 ТЗ)."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODE_COLORS = {"reactive": "#7f7f7f", "pred_img": "#1f77b4", "pred_ang": "#d62728"}
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    paths = []
    for ext in ("png", "svg"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, dpi=300 if ext == "png" else None)
        paths.append(p)
    plt.close(fig)
    return paths


def plot_run_angles(run, err, out_dir, name="angles"):
    """phi_ref, theta_meas і phi_pred у часі (по осях) + сумарна похибка e(t)."""
    t = err["t"] - err["t"].iat[0]
    f = run.frames
    fig, axes = plt.subplots(3, 1, figsize=(7, 6.5), sharex=True)
    for ax, axis, label in ((axes[0], "p", "pan"), (axes[1], "t", "tilt")):
        if f"phi_ref_{axis}" in err:
            ax.plot(t, err[f"phi_ref_{axis}"], color="k", lw=1.2, label="φ_ref (еталон)")
        ax.plot(t, err[f"theta_{axis}"], color="#1f77b4", lw=1, label="θ_meas (потенціометр)")
        if f"phi_pred_{axis}" in f and f[f"phi_pred_{axis}"].notna().any():
            ax.plot(t, f[f"phi_pred_{axis}"], color="#2ca02c", lw=0.8, ls="--", label="φ_pred (прогноз)")
        if f"phi_{axis}" in f:
            ax.plot(t, f[f"phi_{axis}"], ".", color="#ff7f0e", ms=1.5, label="φ = θ + α (вимір)")
        ax.set_ylabel(f"{label}, °")
        ax.legend(loc="upper right", fontsize=7)
    if "e" in err:
        axes[2].plot(t, err["e"], color="#d62728", lw=0.9, label="e (еталон)")
    axes[2].plot(t, err["e_img"], ".", color="#9467bd", ms=1.5, label="e_img (детекція)")
    axes[2].set_ylabel("похибка, °")
    axes[2].set_xlabel("час, с")
    axes[2].legend(loc="upper right", fontsize=7)
    fig.suptitle(run.run_id, fontsize=9)
    return save(fig, out_dir, name)


def plot_error_by_mode(series, scenario, out_dir):
    """e(t) кількох режимів на одному сценарії. series: {мітка: (mode, DataFrame frame_errors)}."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for label, (mode, err) in series.items():
        if "e" not in err:
            continue
        ax.plot(err["t"] - err["t"].iat[0], err["e"], lw=0.9, label=label, color=MODE_COLORS.get(mode))
    ax.set_xlabel("час, с")
    ax.set_ylabel("e, °")
    ax.set_title(f"Похибка утримання, сценарій {scenario}")
    ax.legend(fontsize=7)
    return save(fig, out_dir, f"e_t_{scenario}")


def plot_omega(omega_tables, out_dir):
    """e_rms(ω) для С1 по режимах (середнє ± std по повторах)."""
    df = pd.concat(omega_tables, ignore_index=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    labels = sorted(df["label"].unique())
    ang = [lb for lb in labels if lb.startswith("pred_ang")]
    markers = "osD^v<>"
    for label in labels:
        part = df[df["label"] == label]
        g = part.groupby("omega_step")["e_rms"].agg(["mean", "std"])
        if label in ang:  # кілька горизонтів pred_ang -- відтінки червоного
            k = ang.index(label)
            color, marker = plt.cm.Reds(0.4 + 0.6 * k / max(1, len(ang) - 1)), markers[k % len(markers)]
        else:
            color, marker = MODE_COLORS.get(part["mode"].iat[0]), "o"
        ax.errorbar(g.index, g["mean"], yerr=g["std"].fillna(0), marker=marker, ms=3, capsize=2,
                    label=label, color=color)
    ax.set_xlabel("ω, °/с")
    ax.set_ylabel("e_rms, °")
    ax.set_title("С1: похибка від кутової швидкості цілі")
    ax.legend(fontsize=7)
    return save(fig, out_dir, "e_rms_omega")


def plot_horizon(groups, out_dir, tau=None):
    """e_rms(горизонт) для pred_ang по сценаріях, з 95 % CI."""
    part = groups[groups["mode"] == "pred_ang"]
    if part.empty or "e_rms_mean" not in part:
        return []
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for (scenario, flt), g in part.groupby(["scenario", "filter"]):
        g = g.sort_values("horizon_s")
        if len(g) < 2:
            continue
        ax.errorbar(g["horizon_s"], g["e_rms_mean"], yerr=g["e_rms_ci95"].fillna(0), marker="o", ms=3,
                    capsize=2, label=f"{scenario}, {flt}")
    if tau:
        ax.axvline(tau, color="k", ls=":", lw=1, label=f"τ = {tau * 1000:.0f} мс")
    ax.set_xlabel("горизонт прогнозу, с")
    ax.set_ylabel("e_rms, °")
    ax.set_title("pred_ang: похибка від горизонту")
    ax.legend(fontsize=7)
    return save(fig, out_dir, "e_rms_horizon")


def plot_hist(samples, out_dir, name, title):
    x = np.asarray(samples, float) * 1000
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return []
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(x, bins=min(60, max(10, len(x) // 20)), color="#1f77b4", alpha=0.8)
    for q, ls in ((np.mean(x), "-"), (np.percentile(x, 95), "--")):
        ax.axvline(q, color="k", ls=ls, lw=1)
    ax.set_xlabel("мс")
    ax.set_ylabel("кількість")
    ax.set_title(f"{title}: mean {np.mean(x):.1f} мс, p95 {np.percentile(x, 95):.1f} мс")
    return save(fig, out_dir, name)


def plot_actuation(steps, act, out_dir):
    """τ_act від амплітуди кроку з апроксимацією a + b·|Δθ|."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for (axis, part), color in zip(steps.groupby("axis"), ("#1f77b4", "#d62728")):
        amp = part["amp"].abs()
        ax.plot(amp, (part["t_end"] - part["t_cmd"]) * 1000, "o", ms=3, alpha=0.5, color=color,
                label=f"{axis}: t_end − t_cmd")
        ax.plot(amp, (part["t_start"] - part["t_cmd"]) * 1000, "x", ms=3, alpha=0.5, color=color,
                label=f"{axis}: t_start − t_cmd")
        fit = act.get(axis, {}).get("fit", {})
        if fit.get("a") is not None:
            xs = np.linspace(0, amp.max(), 50)
            ax.plot(xs, (fit["a"] + fit["b"] * xs) * 1000, color=color, lw=1.2,
                    label=f"{axis}: {fit['a'] * 1000:.0f} мс + {fit['b'] * 1000:.2f} мс/° · |Δθ|")
    ax.set_xlabel("|Δθ|, °")
    ax.set_ylabel("час, мс")
    ax.set_title("Відпрацювання ступінчастого входу")
    ax.legend(fontsize=7)
    return save(fig, out_dir, "tau_act")
