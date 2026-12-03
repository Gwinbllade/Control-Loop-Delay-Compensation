"""Справність прогону: чи можна брати його метрики в порівняння методів.

Прогін зіпсований, якщо (причини -- рядком у invalid_reason, через «;»):
  * stall -- серво зависало: tracker.control.stall.StallDetector, прогнаний по servo.csv
    (команда скетча theta_*_cmd і відфільтрований кут theta_*_filt, без нього -- сирий);
  * frames -- втрачено більше FRAME_LOSS_MAX кадрів (frame_loss_ratio: у симуляції -- від
    номінальної sim.fps, для реальної камери -- за проміжками t_cap);
  * gap -- найдовший розрив потоку кадрів більший за FRAME_GAP_MAX_S (ПК «завис», контур сліпнув);
    лише якщо поріг є в знімку config.json прогону (з 03.12.2026);
  * mcu_reset -- Arduino перезавантажилась посеред прогону (подія mcu_reset);
  * feedback_fault -- регулятор визнав зворотний зв'язок хибним і вимкнув його (подія).
Пороги -- config.py прогону (знімок у config.json), без нього -- поточний tracker.config.
Офлайн-критерій працює і для серій, записаних до появи подій servo_stall (02.12.2026).
"""

import numpy as np

from tracker import config as _cfg
from tracker.control.stall import StallDetector

from .metrics import servo_time


def frame_loss_ratio(frames, fps=None):
    """Частка втрачених кадрів (0 -- жодного пропуску).

    fps відома (симуляція, config.json: sim.fps) -- від номінальної кількості кадрів за тривалість:
    коли ПК перевантажений, сповільнюється весь потік (медіанний період 36.5 мс замість 33.3 у прогоні
    180 серії test_20261202-160258), і відлік від медіани недооцінив би втрату (6 % замість 14 %).
    Без fps (реальна камера) -- за проміжками t_cap: проміжок у k медіанних періодів -- k − 1 втрачених.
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
    """Найдовший проміжок між сусідніми кадрами, с (None -- менше двох кадрів)."""
    t = np.sort(frames["t_cap"].to_numpy(float)) if len(frames) else np.array([])
    t = t[np.isfinite(t)]
    return float(np.diff(t).max()) if len(t) >= 2 else None


def stall_episodes(run, gap_deg=None, window_s=None, motion_deg=None):
    """Зависання осей за servo.csv: [(вісь, t_start, t_end, команда, виміряно)] у часі ПК."""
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
            continue  # старий формат рядка A без команди -- критерію немає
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
    # Лише зависання під час кадрів прогону: servo.csv починається ще з повернення додому, і
    # зависання, що скінчилось до першого кадру, прогону не псує (у 118 воно тривало і в кадрах).
    t_cap = run.frames["t_cap"].to_numpy(float) if len(run.frames) else np.array([])
    t_cap = t_cap[np.isfinite(t_cap)]
    if len(t_cap):
        lo, hi = float(t_cap.min()), float(t_cap.max())
        episodes = [(a, max(t0, lo), min(t1, hi), c, m) for a, t0, t1, c, m in episodes if t1 > lo and t0 < hi]
    stall_s = float(sum(t1 - t0 for _, t0, t1, _, _ in episodes))
    if episodes:
        axes = sorted({a for a, *_ in episodes})
        reasons.append(f"stall {'/'.join(axes)} " + (f"{stall_s:.1f} с" if stall_s >= 0.05 else "< 0.1 с"))
    sim = run.config.get("sim") or {}
    loss = frame_loss_ratio(run.frames, sim.get("fps") if isinstance(sim, dict) else None)
    if loss is not None and loss > run.cfg("FRAME_LOSS_MAX", _cfg.FRAME_LOSS_MAX):
        reasons.append(f"frames {loss:.0%}")
    gap = max_frame_gap(run.frames)
    gap_max = run.cfg("FRAME_GAP_MAX_S")
    if gap is not None and gap_max is not None and gap > gap_max:
        reasons.append(f"gap {gap * 1000:.0f} мс")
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
