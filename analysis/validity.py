"""Run validity: whether its metrics may be used in the comparison of methods.

A run is invalid if (reasons -- as a string in invalid_reason, separated by ";"):
  * stall -- a servo stalled: tracker.control.stall.StallDetector run over servo.csv
    (the sketch command theta_*_cmd and the filtered angle theta_*_filt, without it -- the raw one);
  * frames -- more than FRAME_LOSS_MAX frames lost (frame_loss_ratio: in the simulation -- relative to
    the nominal sim.fps, for a real camera -- by the t_cap gaps);
  * gap -- the longest gap in the frame stream exceeds FRAME_GAP_MAX_S (the PC "froze", the loop went blind);
    only if the threshold is in the run's config.json snapshot (since 03.12.2026);
  * mcu_reset -- the Arduino rebooted in the middle of the run (mcu_reset event);
  * feedback_fault -- the controller found the feedback faulty and disabled it (event).
Thresholds -- config.py of the run (snapshot in config.json), without it -- the current tracker.config.
The offline criterion also works for series recorded before the servo_stall events appeared (02.12.2026).
"""

import numpy as np

from tracker import config as _cfg
from tracker.control.stall import StallDetector

from .metrics import servo_time


def frame_loss_ratio(frames, fps=None):
    """Share of lost frames (0 -- no gaps).

    fps is known (simulation, config.json: sim.fps) -- relative to the nominal number of frames over the duration:
    when the PC is overloaded, the whole stream slows down (median period 36.5 ms instead of 33.3 in run
    180 of series test_20261202-160258), and counting from the median would underestimate the loss (6 % instead of 14 %).
    Without fps (real camera) -- by the t_cap gaps: a gap of k median periods -- k − 1 lost.
    """
    if len(frames) < 3:
        return None
    t = np.sort(frames["t_cap"].to_numpy(float))
    t = t[np.isfinite(t)]
    if len(t) < 3 or t[-1] <= t[0]:
        return None
    if fps:
        expected = (t[-1] - t[0]) * float(fps) + 1
        return float(max(0.0, expected - len(t)) / expected)
    dt = np.diff(t)
    dt = dt[dt > 0]
    period = float(np.median(dt))
    missing = float(np.clip(np.round(dt / period) - 1, 0, None).sum())
    return missing / (len(t) + missing)


def max_frame_gap(frames):
    """The longest gap between neighboring frames, s (None -- fewer than two frames)."""
    t = np.sort(frames["t_cap"].to_numpy(float)) if len(frames) else np.array([])
    t = t[np.isfinite(t)]
    return float(np.diff(t).max()) if len(t) >= 2 else None


def stall_episodes(run, gap_deg=None, window_s=None, motion_deg=None):
    """Axis stalls from servo.csv: [(axis, t_start, t_end, command, measured)] in PC time."""
    s = run.servo
    if len(s) < 3:
        return []
    get = run.cfg
    gap = get("STALL_GAP_DEG", _cfg.STALL_GAP_DEG) if gap_deg is None else gap_deg
    win = get("STALL_WINDOW_S", _cfg.STALL_WINDOW_S) if window_s is None else window_s
    mot = get("STALL_MOTION_DEG", _cfg.STALL_MOTION_DEG) if motion_deg is None else motion_deg
    t = servo_time(s).to_numpy(float)
    order = np.argsort(t)
    out = []
    for axis, key in (("pan", "p"), ("tilt", "t")):
        cmd_col = f"theta_{key}_cmd"
        meas_col = f"theta_{key}_filt" if f"theta_{key}_filt" in s and s[f"theta_{key}_filt"].notna().any() \
            else f"theta_{key}_meas"
        if cmd_col not in s or meas_col not in s or s[cmd_col].isna().all():
            continue  # old format of the A line without a command -- no criterion
        cmd = s[cmd_col].to_numpy(float)[order]
        meas = s[meas_col].to_numpy(float)[order]
        det = StallDetector(axis, gap, win, mot)
        for ti, c, m in zip(t[order], cmd, meas):
            if not np.isfinite(ti):
                continue
            if det.update(ti, None if not np.isfinite(c) else c, None if not np.isfinite(m) else m) == "end":
                t0, t1, c0, m0 = det.last
                out.append((axis, t0, t1, c0, m0))
        if det.stalled:
            out.append((axis, det.t_start, float(t[order][-1]), det._cmd, det._meas))
    return out


def run_validity(run):
    """dict: valid, invalid_reason, stall_s, n_stalls, frame_loss_ratio, max_frame_gap_s, cpu_load."""
    reasons = []
    episodes = stall_episodes(run)
    # Only stalls during the run's frames: servo.csv starts already from the return home, and
    # a stall that ended before the first frame does not spoil the run (in 118 it also lasted into the frames).
    t_cap = run.frames["t_cap"].to_numpy(float) if len(run.frames) else np.array([])
    t_cap = t_cap[np.isfinite(t_cap)]
    if len(t_cap):
        lo, hi = float(t_cap.min()), float(t_cap.max())
        episodes = [(a, max(t0, lo), min(t1, hi), c, m) for a, t0, t1, c, m in episodes if t1 > lo and t0 < hi]
    stall_s = float(sum(t1 - t0 for _, t0, t1, _, _ in episodes))
    if episodes:
        axes = sorted({a for a, *_ in episodes})
        reasons.append(f"stall {'/'.join(axes)} " + (f"{stall_s:.1f} s" if stall_s >= 0.05 else "< 0.1 s"))
    sim = run.config.get("sim") or {}
    loss = frame_loss_ratio(run.frames, sim.get("fps") if isinstance(sim, dict) else None)
    if loss is not None and loss > run.cfg("FRAME_LOSS_MAX", _cfg.FRAME_LOSS_MAX):
        reasons.append(f"frames {loss:.0%}")
    gap = max_frame_gap(run.frames)
    gap_max = run.cfg("FRAME_GAP_MAX_S")
    fps = sim.get("fps") if isinstance(sim, dict) else None
    if gap_max is not None and fps:
        # At 10 fps one period is already 100 ms: a gap is a frame period + 70 ms (at 30 fps it stays 120 ms).
        gap_max = max(gap_max, 1.0 / float(fps) + 0.07)
    if gap is not None and gap_max is not None and gap > gap_max:
        reasons.append(f"gap {gap * 1000:.0f} ms")
    ev = run.events
    if len(ev):
        for kind in ("mcu_reset", "feedback_fault"):
            n = int((ev["type"] == kind).sum())
            if n:
                reasons.append(kind if n == 1 else f"{kind} ×{n}")
    return {"valid": not reasons, "invalid_reason": "; ".join(reasons), "stall_s": stall_s,
            "n_stalls": len(episodes), "frame_loss_ratio": loss, "max_frame_gap_s": gap,
            "cpu_load": run.runtime.get("cpu_load")}


__all__ = ["frame_loss_ratio", "max_frame_gap", "stall_episodes", "run_validity"]
