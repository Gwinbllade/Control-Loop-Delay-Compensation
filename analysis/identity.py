"""Target identity metrics: whether the camera follows exactly the main target among several objects.

Description and formulas -- docs/METRICS.md, section 5, "Target identity", and docs/MEMORY.md.
Requires the columns d<i>_x_px/d<i>_y_px in truth.csv (simulation with --distractors); without them
only the metrics from track_id and selector events are computed. run_metrics calls identity_metrics
and does not fail if there is no data.
"""

import re

import numpy as np
import pandas as pd

MAX_DISTRACTORS = 9  # how many d<i>_x_px columns to look for
MATCH_TOL_S = 0.004  # tolerance for matching a frame with a truth.csv row by time, s


def _distractor_ids(truth):
    ids = []
    for col in truth.columns:
        m = re.fullmatch(r"d(\d+)_x_px", str(col))
        if m and f"d{m.group(1)}_y_px" in truth and truth[col].notna().any():
            ids.append(int(m.group(1)))
    return sorted(i for i in ids if i <= MAX_DISTRACTORS)


def _truth_per_frame(run):
    """truth.csv row for each frame of frames.csv (the same frame the detector saw).

    t_cap = t_display + frame latency (SimCamera; analysis.metrics.truth_frame_times).
    If there is no time -- by row order (the recorder writes truth and frames on every frame).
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
    """Per frame: who is chosen -- main (the main target), d<i> (a distractor) or unknown.

    Columns: t, frame_idx, detected, track_id, who, clear, d_main_px, d_other_px.
    who -- the object nearest to the center of the chosen box among those visible in the frame
    (the main target in the visible = 0 phase is not visible). clear -- the identification is unambiguous:
    the nearest object is no farther than R = max(bbox_w, bbox_h, 8 px), and the second one is farther than R
    (otherwise the boxes are merged / the objects are close). Returns None if there is no ground truth.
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
    dist = np.hypot(np.stack(xs, 1) - u[:, None], np.stack(ys, 1) - v[:, None])  # (frame, object)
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
    """dict of identity metrics (keys in docs/METRICS.md); empty -- no data."""
    s = {}
    f = run.frames
    if len(f) == 0:
        return s
    # Changes of the tracked target number (0 -- a candidate before lock -- is not counted).
    if "track_id" in f and f["track_id"].notna().any():
        tid = pd.to_numeric(f["track_id"], errors="coerce")
        s["track_id_changes"] = _count_changes([x for x in tid[f["detected"].astype(bool)] if x and x > 0])

    # Events of the selector with memory.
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
    # Switches by ground truth: identity changes between consecutive unambiguous frames.
    s["id_switches"] = _count_changes(list(table.loc[table["clear"], "who"]))
    s["main_selected_ratio"] = float((table["who"] == "main").sum() / len(table)) if len(table) else None
    return s
