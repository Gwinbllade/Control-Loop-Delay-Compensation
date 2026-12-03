"""Метрики ідентичності цілі: чи камера супроводжує саме основну ціль серед кількох об'єктів.

Опис і формули -- docs/METRICS.md, розділ 5, «Ідентичність цілі», і docs/MEMORY.md.
Потрібні колонки d<i>_x_px/d<i>_y_px у truth.csv (симуляція з --distractors); без них
рахуються лише метрики з track_id і подій селектора. run_metrics викликає identity_metrics
і не падає, якщо даних немає.
"""

import re

import numpy as np
import pandas as pd

MAX_DISTRACTORS = 9  # скільки колонок d<i>_x_px шукати
MATCH_TOL_S = 0.004  # допуск зіставлення кадру з рядком truth.csv за часом, с


def _distractor_ids(truth):
    ids = []
    for col in truth.columns:
        m = re.fullmatch(r"d(\d+)_x_px", str(col))
        if m and f"d{m.group(1)}_y_px" in truth and truth[col].notna().any():
            ids.append(int(m.group(1)))
    return sorted(i for i in ids if i <= MAX_DISTRACTORS)


def _truth_per_frame(run):
    """Рядок truth.csv для кожного кадру frames.csv (той самий кадр, що бачив детектор).

    t_cap = t_display + затримка кадру (SimCamera; analysis.metrics.truth_frame_times).
    Якщо часу немає -- за порядком рядків (recorder пише truth і frames на кожному кадрі).
    """
    f, tr = run.frames, run.truth
    latency = ((run.config.get("sim") or {}).get("latency_s"))
    if (latency is not None or "latency_s" in tr) and "t_display" in tr and tr["t_display"].notna().all():
        from .metrics import truth_frame_times
        left = f[["frame_idx", "t_cap"]].sort_values("t_cap").reset_index()
        right = tr.assign(_t=truth_frame_times(run, tr)).sort_values("_t")
        merged = pd.merge_asof(left, right, left_on="t_cap", right_on="_t", direction="nearest",
                               tolerance=MATCH_TOL_S)
        return merged.set_index("index").sort_index()
    if len(tr) == len(f):
        return tr.reset_index(drop=True)
    return None


def identity_table(run):
    """По кадрах: хто обраний -- main (основна ціль), d<i> (відволікач) чи невідомо.

    Колонки: t, frame_idx, detected, track_id, who, clear, d_main_px, d_other_px.
    who -- найближчий до центру обраної рамки об'єкт серед тих, що видно в кадрі
    (основна ціль у фазі visible = 0 не видима). clear -- ідентифікація однозначна:
    найближчий об'єкт не далі R = max(bbox_w, bbox_h, 8 px), а другий -- далі R
    (інакше рамки злиті / об'єкти поруч). Повертає None, якщо еталону немає.
    """
    f, tr = run.frames, run.truth
    if len(tr) < 2 or "x_screen_px" not in tr:
        return None
    tt = _truth_per_frame(run)
    if tt is None:
        return None
    ids = _distractor_ids(tr)
    u, v = f["u_px"].to_numpy(float), f["v_px"].to_numpy(float)
    vis = tt["visible"].fillna(1).to_numpy(float) > 0.5
    names = ["main"] + [f"d{i}" for i in ids]
    xs = [np.where(vis, tt["x_screen_px"].to_numpy(float), np.nan)]
    ys = [np.where(vis, tt["y_screen_px"].to_numpy(float), np.nan)]
    for i in ids:
        xs.append(tt[f"d{i}_x_px"].to_numpy(float))
        ys.append(tt[f"d{i}_y_px"].to_numpy(float))
    dist = np.hypot(np.stack(xs, 1) - u[:, None], np.stack(ys, 1) - v[:, None])  # (кадр, об'єкт)
    dist = np.where(np.isfinite(dist), dist, np.inf)
    order = np.argsort(dist, axis=1)
    d_min = np.take_along_axis(dist, order[:, :1], 1)[:, 0]
    d_second = np.take_along_axis(dist, order[:, 1:2], 1)[:, 0] if dist.shape[1] > 1 else np.full(len(f), np.inf)
    detected = f["detected"].fillna(0).astype(bool).to_numpy()
    known = detected & np.isfinite(d_min)
    who = np.where(known, np.array(names, object)[order[:, 0]], None)
    radius = np.maximum.reduce([f["bbox_w"].fillna(0).to_numpy(float), f["bbox_h"].fillna(0).to_numpy(float),
                                np.full(len(f), 8.0)])
    clear = known & (d_min <= radius) & (d_second > radius)
    d_other = dist[:, 1:].min(axis=1) if dist.shape[1] > 1 else np.full(len(f), np.inf)
    finite = lambda a: np.where(np.isfinite(a), a, np.nan)  # noqa: E731
    out = pd.DataFrame({"t": f["t_cap"].to_numpy(float), "frame_idx": f["frame_idx"], "detected": detected,
                        "track_id": f["track_id"] if "track_id" in f else np.nan, "who": who, "clear": clear,
                        "d_main_px": finite(dist[:, 0]), "d_other_px": finite(d_other)})
    out.attrs["n_distractors"] = len(ids)
    return out


def _count_changes(values):
    vals = [x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return int(sum(a != b for a, b in zip(vals[:-1], vals[1:])))


def identity_metrics(run):
    """dict метрик ідентичності (ключі docs/METRICS.md); порожній -- даних немає."""
    s = {}
    f = run.frames
    if len(f) == 0:
        return s
    # Зміни номера супроводжуваної цілі (0 -- кандидат до захоплення -- не рахується).
    if "track_id" in f and f["track_id"].notna().any():
        tid = pd.to_numeric(f["track_id"], errors="coerce")
        s["track_id_changes"] = _count_changes([x for x in tid[f["detected"].astype(bool)] if x and x > 0])

    # Події селектора з пам'яттю.
    ev = run.events
    if len(ev):
        types = ev["type"].astype(str)
        for key, name in (("n_track_lost", "track_lost"), ("n_reidentified", "track_reidentified"),
                          ("n_switch_rejected", "switch_rejected"), ("n_track_released", "track_released")):
            s[key] = int((types == name).sum())
        locked = ev.loc[types == "track_locked", "t"]
        if len(locked):
            s["lock_time_s"] = float(locked.min() - f["t_cap"].iloc[0])
        s["n_track_locked"] = int(len(locked))

    table = identity_table(run)
    if table is None:
        return s
    s["n_distractors"] = table.attrs["n_distractors"]
    known = table["who"].notna()
    s["wrong_target_ratio"] = float((table.loc[known, "who"] != "main").mean()) if known.any() else None
    # Перемикання за еталоном: зміни ідентичності між послідовними однозначними кадрами.
    s["id_switches"] = _count_changes(list(table.loc[table["clear"], "who"]))
    s["main_selected_ratio"] = float((table["who"] == "main").sum() / len(table)) if len(table) else None
    return s
