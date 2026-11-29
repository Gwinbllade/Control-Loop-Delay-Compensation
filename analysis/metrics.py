"""Метрики якості утримання одного прогону (п. 3–4 ТЗ). Формули -- docs/METRICS.md."""

import math

import numpy as np
import pandas as pd

from .latency import run_latency

DEFAULT_CENTER_DEG = 5.0
SETTLE_BAND_DEG = 1.0  # час встановлення після зупинки -- вхід у ±1°
OSC_HYSTERESIS_DEG = 0.2  # перетин нуля рахується, лише якщо похибка відійшла від нуля на стільки
STOP_SPEED_DEG_S = 0.5  # швидше -- ціль рухається
STOP_MIN_S = 0.5  # коротші зупинки не аналізуються
DRIFT_WINDOW_S = 60.0


# ---------------------------------------------------------------- вирівнювання
def _interp(t_src, y_src, t_dst):
    """Лінійна інтерполяція; поза діапазоном джерела -- NaN."""
    t_src = np.asarray(t_src, float)
    y_src = np.asarray(y_src, float)
    ok = np.isfinite(t_src) & np.isfinite(y_src)
    if ok.sum() < 2:
        return np.full(len(t_dst), np.nan)
    t_src, y_src = t_src[ok], y_src[ok]
    order = np.argsort(t_src)
    t_src, y_src = t_src[order], y_src[order]
    t_dst = np.asarray(t_dst, float)
    out = np.interp(t_dst, t_src, y_src)
    out[(t_dst < t_src[0]) | (t_dst > t_src[-1])] = np.nan
    return out


def _previous(t_src, y_src, t_dst):
    """Значення останнього відліку не пізніше t (для ознак на кшталт visible)."""
    t_src = np.asarray(t_src, float)
    idx = np.searchsorted(t_src, np.asarray(t_dst, float), side="right") - 1
    y = np.asarray(y_src, float)
    out = np.where(idx >= 0, y[np.clip(idx, 0, len(y) - 1)], np.nan)
    return out


def servo_time(servo):
    """Час вимірювання: час МК, переведений у час ПК; без синхронізації -- час отримання."""
    if "t_mcu_pc" in servo and servo["t_mcu_pc"].notna().any():
        return servo["t_mcu_pc"].fillna(servo["t_pc_recv"])
    return servo["t_pc_recv"]


def theta_at(run, t):
    """Виміряні кути приводів на моменти t: з servo.csv, інакше з frames.csv."""
    s = run.servo
    if len(s) >= 2 and s["theta_p_meas"].notna().sum() >= 2:
        ts = servo_time(s)
        return _interp(ts, s["theta_p_meas"], t), _interp(ts, s["theta_t_meas"], t)
    f = run.frames
    return (_interp(f["t_cap"], f["theta_p_meas"], t), _interp(f["t_cap"], f["theta_t_meas"], t))


def frame_errors(run):
    """Таблиця по кадрах: еталон, виміряний кут, похибки e_p, e_t, e, e_img, ознаки втрати."""
    f = run.frames
    t = f["t_cap"].to_numpy(float)
    out = pd.DataFrame({"t": t, "frame_idx": f["frame_idx"], "detected": f["detected"].astype(bool),
                        "missed_count": f["missed_count"]})
    out["theta_p"], out["theta_t"] = theta_at(run, t)
    out["e_img"] = np.hypot(f["alpha_deg"], f["beta_deg"])  # NaN без детекції

    tr = run.truth
    has_truth = len(tr) >= 2 and tr["phi_ref_p"].notna().sum() >= 2
    out.attrs["has_truth"] = has_truth
    if has_truth:
        tr = tr.sort_values("t_display")
        out["phi_ref_p"] = _interp(tr["t_display"], tr["phi_ref_p"], t)
        out["phi_ref_t"] = _interp(tr["t_display"], tr["phi_ref_t"], t)
        out["visible"] = _previous(tr["t_display"], tr["visible"].fillna(1), t) > 0.5
        if "segment" in tr:
            idx = np.searchsorted(tr["t_display"].to_numpy(float), t, side="right") - 1
            seg = tr["segment"].to_numpy()
            out["segment"] = np.where(idx >= 0, seg[np.clip(idx, 0, len(seg) - 1)], None)
        out["e_p"] = out["phi_ref_p"] - out["theta_p"]
        out["e_t"] = out["phi_ref_t"] - out["theta_t"]
        out["e"] = np.hypot(out["e_p"], out["e_t"])
        hfov, vfov = run.cfg("CAMERA_HFOV_DEG", 60.0), run.cfg("CAMERA_VFOV_DEG", 45.0)
        # Без еталону або θ на кадрі (краї прогону) -- невідомо, NaN, а не «поза FOV».
        valid_e = out["e_p"].notna() & out["e_t"].notna()
        in_fov = (out["e_p"].abs() <= hfov / 2) & (out["e_t"].abs() <= vfov / 2)
        out["in_fov"] = in_fov.where(valid_e)
    else:
        out["visible"] = True

    # Втрата цілі: ціль видима (за еталоном), але поза FOV або не детектується
    # довше MAX_MISSED_FRAMES кадрів поспіль. Кадри, де ціль навмисно сховано (C5), не рахуються.
    max_missed = run.cfg("MAX_MISSED_FRAMES", 3)
    missed_vis = np.zeros(len(out), int)
    count = 0
    for i, (det, vis) in enumerate(zip(out["detected"], out["visible"])):
        if det:
            count = 0
        elif vis:
            count += 1
        missed_vis[i] = count
    lost = (missed_vis > max_missed) & out["visible"].to_numpy(bool)
    if has_truth:
        lost |= out["visible"].to_numpy(bool) & ~out["in_fov"].fillna(True).astype(bool).to_numpy()
    out["lost"] = lost
    return out


# ---------------------------------------------------------------- метрики
def _stats_abs(x):
    x = np.abs(np.asarray(x, float))
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(rms=None, mean_abs=None, p95=None, max=None, n=0)
    return dict(rms=float(np.sqrt(np.mean(x ** 2))), mean_abs=float(x.mean()),
                p95=float(np.percentile(x, 95)), max=float(x.max()), n=int(len(x)))


def loss_episodes(err):
    """Епізоди втрати: (t_start, t_end або None, якщо ціль так і не захоплено знову)."""
    episodes = []
    start = None
    for t, lost in zip(err["t"], err["lost"]):
        if lost and start is None:
            start = t
        elif not lost and start is not None:
            episodes.append((start, t))
            start = None
    if start is not None:
        episodes.append((start, None))
    return episodes


def reappear_times(err):
    """C5: від появи цілі (visible 0 -> 1) до першої детекції, с."""
    out = []
    vis = err["visible"].to_numpy(bool)
    for i in range(1, len(err)):
        if vis[i] and not vis[i - 1]:
            for j in range(i, len(err)):
                if err["detected"].iat[j]:
                    out.append(float(err["t"].iat[j] - err["t"].iat[i]))
                    break
    return out


def stop_intervals(err, truth):
    """Ділянки, де ціль стоїть: segment == 'stop' або кутова швидкість еталону < STOP_SPEED_DEG_S."""
    if "segment" in err and (err["segment"] == "stop").any():
        still = (err["segment"] == "stop").to_numpy()
    else:
        t = err["t"].to_numpy(float)
        dt = np.gradient(t)
        speed = np.hypot(np.gradient(err["phi_ref_p"]), np.gradient(err["phi_ref_t"])) / np.where(dt > 0, dt, np.nan)
        still = np.nan_to_num(speed, nan=np.inf) < STOP_SPEED_DEG_S
    intervals = []
    i = 0
    n = len(still)
    while i < n:
        if still[i]:
            j = i
            while j + 1 < n and still[j + 1]:
                j += 1
            if err["t"].iat[j] - err["t"].iat[i] >= STOP_MIN_S and i > 0:
                intervals.append((i, j))
            i = j + 1
        else:
            i += 1
    return intervals


def stop_response(err, intervals):
    """Перерегулювання, час встановлення в ±1° і кількість коливань після зупинки цілі."""
    overs, settles, oscs = [], [], []
    for i, j in intervals:
        k0 = max(0, i - 5)
        for axis in ("p", "t"):
            ref = err[f"phi_ref_{axis}"].to_numpy(float)
            e = err[f"e_{axis}"].to_numpy(float)[i:j + 1]
            t = err["t"].to_numpy(float)[i:j + 1]
            move = ref[i] - ref[k0]
            if abs(move) < 0.5 or not np.isfinite(e).any():
                continue  # по цій осі ціль перед зупинкою не рухалась
            s = math.copysign(1.0, move)
            # Камера відстає -- e того ж знака, що й рух; проскочила -- протилежного.
            overs.append(float(max(0.0, np.nanmax(-s * e))))
            outside = np.where(np.abs(e) > SETTLE_BAND_DEG)[0]
            if len(outside) == 0:
                settles.append(0.0)
            elif outside[-1] < len(e) - 1:
                settles.append(float(t[outside[-1] + 1] - t[0]))
            else:
                settles.append(None)  # не встановилась до кінця зупинки
            sign, crossings = 0, 0
            for v in e[np.isfinite(e)]:
                if abs(v) < OSC_HYSTERESIS_DEG:
                    continue
                cur = 1 if v > 0 else -1
                if sign and cur != sign:
                    crossings += 1
                sign = cur
            oscs.append(crossings)
    settled = [s for s in settles if s is not None]
    return {
        "n_stops": len(intervals),
        "overshoot_deg": float(np.mean(overs)) if overs else None,
        "overshoot_max_deg": float(np.max(overs)) if overs else None,
        "settle_s": float(np.mean(settled)) if settled else None,
        "settle_failed": sum(s is None for s in settles),
        "n_osc": float(np.mean(oscs)) if oscs else None,
    }


def omega_table(err):
    """C1: для кожної ступені ω (segment) -- e_rms і кількість втрат."""
    if "segment" not in err:
        return pd.DataFrame(columns=["omega_step", "e_rms", "n_losses", "duration_s"])
    seg = pd.to_numeric(err["segment"], errors="coerce")
    rows = []
    for omega in sorted(seg.dropna().unique()):
        part = err[seg == omega]
        rows.append({"omega_step": float(omega), "e_rms": _stats_abs(part["e"])["rms"],
                     "n_losses": len(loss_episodes(part)),
                     "duration_s": float(part["t"].iat[-1] - part["t"].iat[0])})
    return pd.DataFrame(rows)


def omega_max(table):
    """Найбільша ступінь ω, до якої включно жодної втрати цілі."""
    best = None
    for _, row in table.sort_values("omega_step").iterrows():
        if row["n_losses"] > 0:
            break
        best = row["omega_step"]
    return best


def drift_table(err, window_s=DRIFT_WINDOW_S):
    """Тривалий прогін: e_rms у вікнах по window_s."""
    if len(err) == 0:
        return pd.DataFrame(columns=["window", "t_start", "e_rms", "n_losses"])
    t0 = err["t"].iat[0]
    win = ((err["t"] - t0) // window_s).astype(int)
    rows = [{"window": int(w), "t_start": float(w * window_s), "e_rms": _stats_abs(part["e"])["rms"],
             "n_losses": len(loss_episodes(part))} for w, part in err.groupby(win)]
    return pd.DataFrame(rows)


def pred_error(run, err):
    """Похибка самого прогнозу: phi_pred(t) − phi_ref(t + horizon)."""
    f = run.frames
    if "phi_pred_p" not in f or f["phi_pred_p"].notna().sum() == 0 or not err.attrs.get("has_truth"):
        return None
    tr = run.truth.sort_values("t_display")
    t_future = f["t_cap"].to_numpy(float) + f["horizon_s"].fillna(0).to_numpy(float)
    ep = f["phi_pred_p"] - _interp(tr["t_display"], tr["phi_ref_p"], t_future)
    et = f["phi_pred_t"] - _interp(tr["t_display"], tr["phi_ref_t"], t_future)
    return _stats_abs(np.hypot(ep, et))["rms"]


def run_metrics(run, center_deg=DEFAULT_CENTER_DEG):
    """Усі метрики прогону -> (summary dict, таблиці для збереження)."""
    err = frame_errors(run)
    f = run.frames
    cfg = run.config
    duration = run.runtime.get("duration_s") or (float(f["t_cap"].iat[-1] - f["t_cap"].iat[0]) if len(f) > 1 else None)
    hfov = run.cfg("CAMERA_HFOV_DEG", 60.0)
    if isinstance(center_deg, str) and center_deg == "fov6":
        center_deg = hfov / 6

    s = {"run_id": run.run_id, "scenario": cfg.get("scenario"), "mode": cfg.get("mode"),
         "horizon_s": cfg.get("horizon_s"), "filter": (cfg.get("filter") or {}).get("name"),
         "repeat": cfg.get("repeat"), "n_frames": int(len(f)), "duration_s": duration,
         "has_truth": bool(err.attrs.get("has_truth"))}
    tables = {"frame_errors": err}

    if s["has_truth"]:
        tot = _stats_abs(err["e"])
        s.update(e_rms=tot["rms"], e_mean_abs=tot["mean_abs"], e_p95=tot["p95"], e_max=tot["max"])
        for axis in ("p", "t"):
            a = _stats_abs(err[f"e_{axis}"])
            s.update({f"e_rms_{axis}": a["rms"], f"e_mean_abs_{axis}": a["mean_abs"],
                      f"e_p95_{axis}": a["p95"], f"e_max_{axis}": a["max"]})
        valid = err["e"].notna()
        s["center_deg"] = center_deg
        s["center_ratio"] = float((err.loc[valid, "e"] <= center_deg).mean()) if valid.any() else None
        vis = err["visible"] & valid
        s["fov_ratio"] = float(err.loc[vis, "in_fov"].astype(float).mean()) if vis.any() else None
        s["pred_err_rms"] = pred_error(run, err)

        stops = stop_intervals(err, run.truth)
        s.update(stop_response(err, stops))

        if str(cfg.get("scenario")).upper() == "C1":
            table = omega_table(err)
            tables["omega"] = table
            s["omega_max"] = omega_max(table)
        if duration and duration >= 2 * DRIFT_WINDOW_S:
            drift = drift_table(err)
            tables["drift"] = drift
            ok = drift.dropna(subset=["e_rms"])
            if len(ok) >= 2:
                s["e_rms_drift_per_min"] = float(np.polyfit(ok["t_start"] / 60, ok["e_rms"], 1)[0])

    img = _stats_abs(err["e_img"])
    s.update(e_img_rms=img["rms"], e_img_mean=img["mean_abs"], e_img_p95=img["p95"],
             detect_ratio=float(err["detected"].mean()) if len(err) else None)

    episodes = loss_episodes(err)
    s["n_losses"] = len(episodes)
    reacq = [b - a for a, b in episodes if b is not None]
    s["t_reacq_mean"] = float(np.mean(reacq)) if reacq else None
    s["n_not_reacquired"] = sum(b is None for _, b in episodes)
    reap = reappear_times(err) if s["has_truth"] else []
    s["t_reappear_detect_mean"] = float(np.mean(reap)) if reap else None

    # Технічні показники.
    if len(f) > 1:
        t = f["t_cap"].to_numpy(float)
        s["fps"] = float((len(t) - 1) / (t[-1] - t[0]))
        busy = (f["t_cmd_ready"] - f["t_det_start"]).to_numpy(float)
        busy = busy[np.isfinite(busy)]
        s["loop_hz"] = float(1.0 / busy.mean()) if len(busy) and busy.mean() > 0 else None
    ev = run.events
    s["frame_drops"] = int((ev["type"] == "frame_drop").sum()) if len(ev) else 0
    s["serial_timeouts"] = int(((ev["type"] == "serial_timeout") &
                                ~ev["details"].astype(str).str.contains("відновлено")).sum()) if len(ev) else 0
    s["cmd_rate_hz"] = float(len(run.cmds) / duration) if duration else None
    if len(run.servo) > 1:
        ts = servo_time(run.servo).to_numpy(float)
        s["servo_rate_hz"] = float((len(ts) - 1) / (ts[-1] - ts[0])) if ts[-1] > ts[0] else None
    s["cpu_load"] = run.runtime.get("cpu_load")

    # Складові затримки, що видно з самого прогону.
    for name, st in run_latency(run).items():
        s[f"{name}_mean"] = st["mean"]
        s[f"{name}_p95"] = st["p95"]

    # Ідентичність цілі серед кількох об'єктів (analysis/identity.py): лише якщо є дані;
    # помилка тут не має зривати решту метрик прогону.
    try:
        from .identity import identity_metrics
        s.update(identity_metrics(run))
    except Exception as exc:  # noqa: BLE001
        s["identity_error"] = f"{type(exc).__name__}: {exc}"
    return s, tables
