"""Графіки прогону на matplotlib.Figure (без pyplot): для вбудованого полотна Qt і для звіту.

Дані -- RunData з analysis.runinfo: frame_errors (analysis/metrics.py) для φ_ref, θ, e,
e_img; servo.csv і cmds.csv для команд серво; latency.run_samples для τ. Формули тут
не повторюються, лише малюються готові величини. Кожна функція draw_*(fig, data, theme, opts)
малює на порожній фігурі й повертає None або текст «немає даних».
"""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from analysis.latency import fit_actuation, flash_samples, run_samples
from analysis.metrics import servo_time

from .style import EVENT_COLORS

MAX_SPANS_LABELED = 40  # більше фаз -- без підписів
FREQUENT_EVENTS = 12  # подій одного типу більше -- риски внизу замість ліній


# ---------------------------------------------------------------- оформлення
def style_figure(fig, theme):
    fig.set_facecolor(theme["bg"])
    for ax in fig.axes:
        style_axes(ax, theme)


def style_axes(ax, theme):
    ax.set_facecolor(theme["ax"])
    ax.grid(True, color=theme["grid"], alpha=0.6, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(theme["grid"])
    ax.tick_params(colors=theme["muted"], labelsize=8)
    ax.xaxis.label.set_color(theme["fg"])
    ax.yaxis.label.set_color(theme["fg"])
    ax.title.set_color(theme["fg"])
    leg = ax.get_legend()
    if leg is not None:
        leg.get_frame().set_facecolor(theme["ax"])
        leg.get_frame().set_edgecolor(theme["grid"])
        for t in leg.get_texts():
            t.set_color(theme["fg"])


def _legend(ax, **kw):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc=kw.pop("loc", "upper right"), fontsize=7, ncols=kw.pop("ncols", 1), **kw)


def _message(fig, text, theme):
    ax = fig.add_subplot(111)
    ax.set_axis_off()
    ax.text(0.5, 0.5, text, ha="center", va="center", color=theme["muted"], fontsize=11, wrap=True,
            transform=ax.transAxes)
    return text


# ---------------------------------------------------------------- час, події, фази
def time_origin(data):
    """Нуль часової осі: перший t_cap кадру, інакше перший відлік серво, інакше 0."""
    run = data.run
    if len(run.frames) and run.frames["t_cap"].notna().any():
        return float(run.frames["t_cap"].min())
    if len(run.servo) and "t_pc_recv" in run.servo:
        return float(np.nanmin(servo_time(run.servo).to_numpy(float)))
    return 0.0


def segment_spans(err):
    """Неперервні ділянки однакового segment: [(t_start, t_end, мітка)]."""
    if err is None or "segment" not in err or len(err) == 0:
        return []
    seg = err["segment"].astype(object).where(err["segment"].notna(), None).to_numpy()
    t = err["t"].to_numpy(float)
    spans, start = [], 0
    for i in range(1, len(seg) + 1):
        if i == len(seg) or seg[i] != seg[start]:
            if seg[start] is not None:
                spans.append((t[start], t[i - 1] if i == len(seg) else t[i], seg[start]))
            start = i
    return spans


def _label(v):
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return f"{int(v)}"
    return str(v)


def draw_spans(axes, data, t0, theme, label_ax=None):
    """Фази сценарію (truth.segment) -- тонування фону, підписи над першою віссю."""
    spans = segment_spans(data.err)
    if len(spans) < 2 and not any(str(s[2]) in ("stop", "hidden") for s in spans):
        return
    numeric = all(isinstance(s[2], (int, float, np.integer, np.floating)) for s in spans)
    for k, (a, b, lab) in enumerate(spans):
        name = str(lab)
        if name in ("stop", "hidden"):
            color, alpha = theme["stop"], 0.16
        elif name in ("move", "visible"):
            continue
        else:
            color, alpha = theme["span"], 0.10 if k % 2 == 0 else 0.0
        for ax in axes:
            if alpha:
                ax.axvspan(a - t0, b - t0, color=color, alpha=alpha, lw=0, zorder=0)
    target = label_ax or (axes[0] if axes else None)
    if target is None or len(spans) > MAX_SPANS_LABELED:
        return
    trans = target.get_xaxis_transform()
    for a, b, lab in spans:
        if str(lab) in ("move", "visible"):
            continue
        text = f"ω={_label(lab)}" if numeric else _label(lab)
        target.text(a - t0, 0.985, " " + text, transform=trans, ha="left", va="top",
                    fontsize=6.5, color=theme["muted"], clip_on=True)


def draw_events(axes, data, t0, theme, legend_ax=None):
    """Події events.csv -- вертикальні лінії; кольори за типом, легенда типів на legend_ax."""
    ev = data.run.events
    if ev is None or len(ev) == 0 or "t" not in ev:
        return
    t = pd.to_numeric(ev["t"], errors="coerce") - t0
    types = ev["type"].astype(str)
    for typ in types.unique():
        ts = t[(types == typ) & t.notna()].to_numpy(float)
        if len(ts) == 0:
            continue
        color = EVENT_COLORS.get(typ, theme["muted"])
        label = f"{typ} ({len(ts)})"
        for ax in axes:
            lab = label if ax is legend_ax else None
            if len(ts) > FREQUENT_EVENTS:
                # Часті події (напр. frame_drop) -- риски внизу осі, щоб не закривати криві.
                ax.plot(ts, np.zeros_like(ts), "|", ms=9, mew=1.0, color=color, alpha=0.9, label=lab,
                        transform=ax.get_xaxis_transform(), clip_on=False, zorder=3)
            else:
                ax.axvline(ts[0], color=color, lw=0.9, ls=(0, (3, 2)), alpha=0.85, label=lab, zorder=1)
                for x in ts[1:]:
                    ax.axvline(x, color=color, lw=0.9, ls=(0, (3, 2)), alpha=0.85, zorder=1)


def _overlays(axes, data, t0, theme, opts):
    if opts.get("segments", True):
        draw_spans(axes, data, t0, theme)
    if opts.get("events", True):
        draw_events(axes, data, t0, theme, legend_ax=axes[-1])


# ---------------------------------------------------------------- графіки прогону
def draw_angles(fig, data, theme, opts):
    """φ_ref, θ, φ = θ + α, φ_pred по осях pan і tilt."""
    err, f = data.err, data.run.frames
    if err is None or len(err) == 0:
        return _message(fig, "Немає кадрів (frames.csv) -- кутів для показу немає.", theme)
    t0 = time_origin(data)
    t = err["t"] - t0
    axes = fig.subplots(2, 1, sharex=True)
    for ax, axis, name in ((axes[0], "p", "pan"), (axes[1], "t", "tilt")):
        if f"phi_ref_{axis}" in err:
            ax.plot(t, err[f"phi_ref_{axis}"], color=theme["ref"], lw=1.3, label="φ_ref (еталон)")
        if err[f"theta_{axis}"].notna().any():
            ax.plot(t, err[f"theta_{axis}"], color=theme["theta"], lw=1.0, label="θ (потенціометр)")
        if f"phi_{axis}" in f and f[f"phi_{axis}"].notna().any():
            ax.plot(f["t_cap"] - t0, f[f"phi_{axis}"], ".", color=theme["phi"], ms=2, label="φ = θ + α (вимір)")
        if f"phi_pred_{axis}" in f and pd.to_numeric(f[f"phi_pred_{axis}"], errors="coerce").notna().any():
            ax.plot(f["t_cap"] - t0, f[f"phi_pred_{axis}"], color=theme["pred"], lw=0.9, ls="--",
                    label="φ_pred (прогноз)")
        if opts.get("cmd") and f"cmd_{axis}" in f:
            ax.plot(f["t_cap"] - t0, f[f"cmd_{axis}"], color=theme["cmd"], lw=0.8, drawstyle="steps-post",
                    label="команда регулятора")
        ax.set_ylabel(f"{name}, °")
    _overlays(list(axes), data, t0, theme, opts)
    for ax in axes:
        _legend(ax, ncols=2)
    axes[-1].set_xlabel("час від першого кадру, с")
    fig.suptitle(f"{data.run.run_id}: кути цілі і камери", fontsize=9, color=theme["fg"])
    return None


def draw_errors(fig, data, theme, opts):
    """e(t), e_x(t), e_y(t) (еталон) і e_img(t) (детекція); втрати цілі -- червона смуга."""
    err = data.err
    if err is None or len(err) == 0:
        return _message(fig, "Немає кадрів (frames.csv) -- похибку не пораховано.", theme)
    t0 = time_origin(data)
    t = err["t"] - t0
    has_e = "e" in err and err["e"].notna().any()
    axes = list(fig.subplots(2 if has_e else 1, 1, sharex=True, squeeze=False)[:, 0])
    if has_e:
        ax = axes[0]
        ax.plot(t, err["e"], color=theme["e"], lw=1.1, label="e = ∠(ціль, вісь камери)")
        if "e_x" in err:
            ax.plot(t, err["e_x"], color=theme["e_p"], lw=0.7, alpha=0.8, label="e_x -- по горизонталі кадру")
            ax.plot(t, err["e_y"], color=theme["e_t"], lw=0.7, alpha=0.8, label="e_y -- по вертикалі кадру")
        ax.axhline(0, color=theme["muted"], lw=0.6)
        ax.set_ylabel("похибка, °")
        rms = data.summary.get("e_rms")
        ax.set_title("Похибка утримання за еталоном" + (f" (e_rms = {rms:.2f}°)" if rms is not None else ""),
                     fontsize=9)
    ax = axes[-1]
    ax.plot(t, err["e_img"], ".", color=theme["e_img"], ms=2.2, label="e_img = √(α² + β²)")
    ax.set_ylabel("e_img, °")
    ax.set_title("Похибка з детекції (без еталону)", fontsize=9)
    if "lost" in err and err["lost"].any():
        lost = err["lost"].to_numpy(bool)
        for a in axes:
            a.fill_between(t, 0, 1, where=lost, transform=a.get_xaxis_transform(), color=theme["lost"],
                           alpha=0.18, lw=0, label="втрата цілі" if a is axes[0] else None)
    _overlays(axes, data, t0, theme, opts)
    for a in axes:
        _legend(a, ncols=2)
    axes[-1].set_xlabel("час від першого кадру, с")
    return None


def draw_servo(fig, data, theme, opts):
    """Команди vs виміряні кути: завдання регулятора, надіслані команди, кут серво (servo.csv)."""
    run = data.run
    s, f, c = run.servo, run.frames, run.cmds
    if len(s) == 0 and len(f) == 0:
        return _message(fig, "Немає servo.csv і frames.csv.", theme)
    t0 = time_origin(data)
    axes = fig.subplots(2, 1, sharex=True)
    ts = servo_time(s) - t0 if len(s) and "t_pc_recv" in s else None
    for ax, axis, name in ((axes[0], "p", "pan"), (axes[1], "t", "tilt")):
        if len(f) and f"cmd_{axis}" in f and f[f"cmd_{axis}"].notna().any():
            ax.plot(f["t_cap"] - t0, f[f"cmd_{axis}"], color=theme["cmd"], lw=0.9, drawstyle="steps-post",
                    label="завдання регулятора (frames.cmd)")
        if len(c) and f"cmd_{axis}" in c and c["t_cmd_sent"].notna().any():
            ax.plot(c["t_cmd_sent"] - t0, c[f"cmd_{axis}"], "o", ms=2.2, color=theme["phi"], alpha=0.8,
                    label="надіслано (cmds.csv)")
        if ts is not None and f"theta_{axis}_cmd" in s and s[f"theta_{axis}_cmd"].notna().any():
            ax.plot(ts, s[f"theta_{axis}_cmd"], color=theme["pred"], lw=0.8, drawstyle="steps-post",
                    label="уставка на МК (servo.theta_cmd)")
        if ts is not None and s[f"theta_{axis}_meas"].notna().any():
            ax.plot(ts, s[f"theta_{axis}_meas"], color=theme["theta"], lw=1.0, label="виміряно (servo.theta_meas)")
        elif len(f) and f[f"theta_{axis}_meas"].notna().any():
            ax.plot(f["t_cap"] - t0, f[f"theta_{axis}_meas"], color=theme["theta"], lw=1.0,
                    label="виміряно (frames.theta_meas)")
        ax.set_ylabel(f"{name}, °")
    _overlays(list(axes), data, t0, theme, opts)
    for ax in axes:
        _legend(ax, ncols=2)
    axes[-1].set_xlabel("час від першого кадру, с")
    fig.suptitle(f"{run.run_id}: команди і виміряні кути серво", fontsize=9, color=theme["fg"])
    return None


def _hist(ax, x_s, title, theme):
    x = np.asarray(x_s, float) * 1000
    x = x[np.isfinite(x)]
    if len(x) == 0:
        ax.set_title(f"{title}: немає даних", fontsize=9)
        return
    ax.hist(x, bins=min(60, max(10, len(x) // 20)), color=theme["hist"], alpha=0.85)
    mean, p95 = np.mean(x), np.percentile(x, 95)
    ax.axvline(mean, color=theme["fg"], lw=1, label=f"mean {mean:.2f} мс")
    ax.axvline(p95, color=theme["fg"], lw=1, ls="--", label=f"p95 {p95:.2f} мс")
    ax.set_title(f"{title} (N = {len(x)})", fontsize=9)
    ax.set_xlabel("мс")
    ax.set_ylabel("кількість")
    _legend(ax)


def draw_latency(fig, data, theme, opts):
    """Гістограми τ_det, τ_proc, τ_tx (analysis.latency.run_samples)."""
    samples = run_samples(data.run)
    if not any(len(v) for v in samples.values()):
        return _message(fig, "Немає frames.csv і cmds.csv -- затримок для показу немає.", theme)
    axes = fig.subplots(1, 3)
    for ax, key, title in zip(axes, ("tau_det", "tau_proc", "tau_tx"),
                              ("τ_det, детекція", "τ_proc, оцінка і регулятор", "τ_tx, передавання на МК")):
        _hist(ax, samples.get(key, []), title, theme)
    return None


def draw_flash(fig, data, theme, opts):
    """identify flash: гістограма τ_cap і τ_cap за номером спалаху."""
    flash = data.run.extra.get("flash")
    if flash is None or len(flash) == 0:
        return _message(fig, "Немає flash.csv.", theme)
    axes = fig.subplots(1, 2)
    _hist(axes[0], flash_samples(flash), "τ_cap", theme)
    axes[1].plot(flash["flash_id"], flash["tau_cap"] * 1000, ".", color=theme["theta"], ms=3)
    axes[1].set_xlabel("спалах")
    axes[1].set_ylabel("τ_cap, мс")
    axes[1].set_title("τ_cap за номером спалаху", fontsize=9)
    return None


def draw_steps(fig, data, theme, opts):
    """identify step: τ_act від |Δθ| з апроксимацією a + b·|Δθ| (analysis.latency.fit_actuation)."""
    steps = data.run.extra.get("steps")
    if steps is None or len(steps) == 0:
        return _message(fig, "Немає steps.csv.", theme)
    act = fit_actuation(steps)
    ax = fig.add_subplot(111)
    for (axis, part), color in zip(steps.groupby("axis"), (theme["theta"], theme["e"])):
        amp = part["amp"].abs()
        ax.plot(amp, (part["t_end"] - part["t_cmd"]) * 1000, "o", ms=3, alpha=0.6, color=color,
                label=f"{axis}: t_end − t_cmd")
        ax.plot(amp, (part["t_start"] - part["t_cmd"]) * 1000, "x", ms=3, alpha=0.6, color=color,
                label=f"{axis}: t_start − t_cmd")
        fit = act.get(axis, {}).get("fit", {})
        if fit.get("a") is not None:
            xs = np.linspace(0, amp.max(), 50)
            ax.plot(xs, (fit["a"] + fit["b"] * xs) * 1000, color=color, lw=1.2,
                    label=f"{axis}: {fit['a'] * 1000:.0f} мс + {fit['b'] * 1000:.2f} мс/° · |Δθ|")
    ax.set_xlabel("|Δθ|, °")
    ax.set_ylabel("час, мс")
    ax.set_title("Відпрацювання ступінчастого входу", fontsize=9)
    _legend(ax, loc="upper left")
    return None


# (ключ, назва в списку, функція, чи потрібні опції «події/фази»)
RUN_PLOTS = [
    ("angles", "Кути: φ_ref, θ, φ, φ_pred (pan і tilt)", draw_angles),
    ("errors", "Похибка e(t) і e_img(t)", draw_errors),
    ("servo", "Серво: команди vs виміряні кути", draw_servo),
    ("latency", "Затримки: гістограми τ_det, τ_proc, τ_tx", draw_latency),
    ("flash", "identify flash: τ_cap", draw_flash),
    ("steps", "identify step: τ_act від амплітуди", draw_steps),
]


def plots_for(data):
    """Графіки, що мають сенс для прогону (identify -- свої)."""
    run = data.run
    keys = [k for k in ("flash", "steps") if k in run.extra]
    if len(run.frames):
        keys += ["angles", "errors", "servo", "latency"]
    elif len(run.servo):
        keys += ["servo"]
    by_key = {p[0]: p for p in RUN_PLOTS}
    return [by_key[k] for k in keys] or [by_key["angles"]]


# ---------------------------------------------------------------- порівняння
def draw_compare(fig, datas, theme, opts):
    """Кілька прогонів: e(t) і її компоненти в кадрі e_x, e_y (або e_img, якщо еталону немає)."""
    datas = [d for d in datas if d.err is not None and len(d.err)]
    if not datas:
        return _message(fig, "Оберіть у дереві прогони з кадрами (Ctrl/Shift + клік).", theme)
    has_truth = any("e" in d.err for d in datas)
    if has_truth:
        axes = fig.subplots(3, 1, sharex=True)
        rows = (("e", "e, °", "Похибка утримання e(t), кут по сфері"),
                ("e_x", "e_x, °", "по горизонталі кадру: e_x"), ("e_y", "e_y, °", "по вертикалі кадру: e_y"))
    else:
        axes = [fig.add_subplot(111)]
        rows = (("e_img", "e_img, °", "Похибка з детекції e_img(t)"),)
    cycle = theme["cycle"]
    for k, d in enumerate(datas):
        t = d.err["t"] - time_origin(d)
        for ax, (col, ylabel, title) in zip(axes, rows):
            if col in d.err:
                style = "." if col == "e_img" else "-"
                ax.plot(t, d.err[col], style, color=cycle[k % len(cycle)], lw=0.9, ms=2,
                        label=d.run.run_id if ax is axes[0] else None)
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=9)
    for ax in axes[1:]:
        ax.axhline(0, color=theme["muted"], lw=0.6)
    _legend(axes[0], ncols=1 if len(datas) < 4 else 2)
    axes[-1].set_xlabel("час від першого кадру, с")
    return None


def render(fig, func, data, theme, opts):
    """Очищує фігуру, малює func і застосовує тему."""
    fig.clear()
    try:
        msg = func(fig, data, theme, opts)
    except Exception as exc:  # нові колонки чи неповні файли -- повідомлення замість падіння
        fig.clear()
        msg = _message(fig, f"Не вдалося побудувати графік:\n{type(exc).__name__}: {exc}", theme)
    style_figure(fig, theme)
    try:
        fig.tight_layout()
    except Exception:
        pass
    return msg


def export_figure(func, data, theme, opts, base_path, size=(8.0, 6.0)):
    """Той самий графік у світлій темі -> base_path.png (300 dpi) і base_path.svg."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=size)
    FigureCanvasAgg(fig)
    render(fig, func, data, theme, opts)
    paths = []
    for ext, dpi in (("png", 300), ("svg", None)):
        p = f"{base_path}.{ext}"
        fig.savefig(p, dpi=dpi, facecolor=fig.get_facecolor())
        paths.append(p)
    return paths
