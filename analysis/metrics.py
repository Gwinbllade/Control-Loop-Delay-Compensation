"""Holding quality metrics of one run (items 3–4 of the spec). Formulas -- docs/METRICS.md."""

import math

import numpy as np
import pandas as pd

from .latency import run_latency

DEFAULT_CENTER_DEG = 5.0
SETTLE_BAND_DEG = 1.0  # settling time after a stop -- entering ±1°
OSC_HYSTERESIS_DEG = 0.2  # a zero crossing is counted only if the error moved away from zero by this much
STOP_SPEED_DEG_S = 0.5  # faster -- the target is moving
STOP_MIN_S = 0.5  # shorter stops are not analyzed
DRIFT_WINDOW_S = 60.0
TRUTH_MATCH_S = 0.002  # a truth.csv row belongs to a frame if t_display + latency_s = t_cap with this precision
# Formula version: 2 -- the error as an angular distance on the sphere, "target in frame" from truth.csv (02.12.2026).
# 3 -- ω_max only over the first C1 cycle, omega_max_lf, lost_frac_fast, run validity (02.12.2026).
# Written into summary.json; a viewer cache with another version is considered stale.
METRICS_VERSION = 3
# Mapping of servo angles to the camera orientation (tracker/sim/settings.py) -- default values,
# if the run's config.json snapshot does not have them.
DEFAULT_GEOMETRY = {"PAN_DIR": -1, "TILT_DIR": 1, "PAN_FORWARD_DEG": 90.0, "TILT_LEVEL_DEG": 180.0}


# ---------------------------------------------------------------- alignment
def _interp(t_src, y_src, t_dst):
    """Linear interpolation; outside the source range -- NaN."""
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
    """Value of the last sample no later than t (for flags like visible)."""
    t_src = np.asarray(t_src, float)
    idx = np.searchsorted(t_src, np.asarray(t_dst, float), side="right") - 1
    y = np.asarray(y_src, float)
    out = np.where(idx >= 0, y[np.clip(idx, 0, len(y) - 1)], np.nan)
    return out


def servo_time(servo):
    """Measurement time: MCU time converted to PC time; without synchronization -- the time of receipt."""
    if "t_mcu_pc" in servo and servo["t_mcu_pc"].notna().any():
        return servo["t_mcu_pc"].fillna(servo["t_pc_recv"])
    return servo["t_pc_recv"]


# ---------------------------------------------------------------- sphere geometry
def run_geometry(run):
    """Signs and zeros of the mapping "servo angles -> camera" at the time of the run (config.json snapshot)."""
    return {k: float(run.cfg(k, v)) for k, v in DEFAULT_GEOMETRY.items()}


def camera_basis(pan, tilt, geom=None):
    """Servo angles -> camera unit vectors in the world (d -- axis, r -- right, u -- up), arrays (N, 3).

    The same as settings.map_servo_to_camera + render.basis:
        yaw = −PAN_DIR·(pan − PAN_FORWARD_DEG),  pitch = −TILT_DIR·(tilt − TILT_LEVEL_DEG),
        d = (−sin yaw·cos pitch, cos yaw·cos pitch, sin pitch),  r = (cos yaw, sin yaw, 0),  u = r × d.
    Past the zenith (pitch > 90°) the camera is "upside down" -- u points down, as in the frame rendering.
    """
    g = geom or DEFAULT_GEOMETRY
    pan = np.asarray(pan, float)
    tilt = np.asarray(tilt, float)
    yaw = np.radians(-g["PAN_DIR"] * (pan - g["PAN_FORWARD_DEG"]))
    pitch = np.radians(-g["TILT_DIR"] * (tilt - g["TILT_LEVEL_DEG"]))
    cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    d = np.stack([-sy * cp, cy * cp, sp], axis=-1)
    r = np.stack([cy, sy, np.zeros_like(cy)], axis=-1)
    u = np.cross(r, d)
    return d, r, u


def servo_direction(pan, tilt, geom=None):
    """Servo angles -> unit direction of the camera axis in the world, (N, 3)."""
    return camera_basis(pan, tilt, geom)[0]


def sphere_angle(a, b):
    """Angle between directions a and b (rows (N, 3)), degrees; atan2 -- accurate for small angles too."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = np.sum(a * b, axis=-1)
    return np.degrees(np.arctan2(cross, dot))


def camera_errors(target_dir, pan, tilt, geom=None):
    """Aiming error: direction to the target relative to the camera with servo angles (pan, tilt).

    Returns (e, e_x, e_y), degrees:
        e   = ∠(target, d) -- angular distance on the sphere (independent of the servo angle pair);
        e_x = atan2(target·r, target·d) -- horizontally in the frame, > 0 -- the target is right of the center;
        e_y = atan2(target·u, target·d) -- vertically in the frame, > 0 -- the target is above the center.
    For a pinhole camera the target is in the frame ⇔ |e_x| ≤ HFOV/2 and |e_y| ≤ VFOV/2 (pixel x = cx + f·tan e_x).
    """
    d, r, u = camera_basis(pan, tilt, geom)
    a = np.asarray(target_dir, float)
    ad = np.sum(a * d, axis=-1)
    e = sphere_angle(a, d)
    e_x = np.degrees(np.arctan2(np.sum(a * r, axis=-1), ad))
    e_y = np.degrees(np.arctan2(np.sum(a * u, axis=-1), ad))
    return e, e_x, e_y


def _interp_dir(t_src, dirs, t_dst):
    """Linear interpolation of unit directions per component with normalization; outside the range -- NaN.

    The direction is interpolated, not the servo angles: φ_ref jumps between the "front" and "over
    the zenith" angle pairs (pan by ~180°), and linear interpolation of angles between such frames would give a wrong direction.
    """
    out = np.stack([_interp(t_src, dirs[:, k], t_dst) for k in range(3)], axis=-1)
    n = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.where(n > 0, n, np.nan)


def theta_at(run, t):
    """Measured actuator angles at moments t: from servo.csv, otherwise from frames.csv."""
    s = run.servo
    if len(s) >= 2 and s["theta_p_meas"].notna().sum() >= 2:
        ts = servo_time(s)
        return _interp(ts, s["theta_p_meas"], t), _interp(ts, s["theta_t_meas"], t)
    f = run.frames
    return (_interp(f["t_cap"], f["theta_p_meas"], t), _interp(f["t_cap"], f["theta_t_meas"], t))


def truth_frame_times(run, tr):
    """t_cap of the frame of each truth.csv row: t_display + frame latency.

    The latency -- the latency_s column (since 03.12.2026, dynamic latency SimParams.latency_profile),
    in older runs -- the constant latency_s from config.json (sim) or CAMERA_DELAY_S.
    """
    t_disp = tr["t_display"].to_numpy(float)
    if "latency_s" in tr and tr["latency_s"].notna().all():
        return t_disp + tr["latency_s"].to_numpy(float)
    latency = (run.config.get("sim") or {}).get("latency_s")
    if latency is None:
        latency = run.cfg("CAMERA_DELAY_S", 0.05)
    return t_disp + float(latency)


def _truth_in_frame(run, tr, t):
    """Whether the target was in the frame itself at t: x_screen_px/y_screen_px of this frame's truth.csv row.

    1.0 / 0.0, NaN -- unknown (no column or row). The frame row is the one with
    t_display + latency_s = t_cap (SimCamera writes t_display = t_cap − latency_s; truth_frame_times).
    """
    if "x_screen_px" not in tr or "y_screen_px" not in tr or len(tr) < 2:
        return np.full(len(t), np.nan)
    t_frame = truth_frame_times(run, tr)
    inside = (tr["x_screen_px"].notna() & tr["y_screen_px"].notna()).to_numpy(float)
    idx = np.clip(np.searchsorted(t_frame, t), 1, len(t_frame) - 1)
    left, right = idx - 1, idx
    near = np.where(np.abs(t - t_frame[left]) <= np.abs(t_frame[right] - t), left, right)
    ok = np.abs(t_frame[near] - t) <= TRUTH_MATCH_S
    return np.where(ok, inside[near], np.nan)


def frame_errors(run):
    """Per-frame table: ground truth, measured angle, errors e, e_x, e_y, e_img, loss flags.

    The error is the angular distance on the sphere between the camera axis (servo angles θ at t_cap) and the direction to the target
    (φ_ref at t_cap), not the difference of servo angles per axis: that one is wrong near the zenith (a pan shift gives
    ×cos of the elevation) and behind (φ_ref and θ are different angle pairs of the same direction). docs/METRICS.md, section 3.
    """
    f = run.frames
    t = f["t_cap"].to_numpy(float)
    out = pd.DataFrame({"t": t, "frame_idx": f["frame_idx"], "detected": f["detected"].astype(bool),
                        "missed_count": f["missed_count"]})
    out["theta_p"], out["theta_t"] = theta_at(run, t)
    out["e_img"] = np.hypot(f["alpha_deg"], f["beta_deg"])  # NaN without a detection

    tr = run.truth
    has_truth = len(tr) >= 2 and tr["phi_ref_p"].notna().sum() >= 2
    out.attrs["has_truth"] = has_truth
    geom = run_geometry(run)
    out.attrs["geom"] = geom
    if has_truth:
        tr = tr.sort_values("t_display")
        # φ_ref on the servo scale -- for plots and reference; the error is computed via the direction.
        out["phi_ref_p"] = _interp(tr["t_display"], tr["phi_ref_p"], t)
        out["phi_ref_t"] = _interp(tr["t_display"], tr["phi_ref_t"], t)
        out["visible"] = _previous(tr["t_display"], tr["visible"].fillna(1), t) > 0.5
        if "segment" in tr:
            idx = np.searchsorted(tr["t_display"].to_numpy(float), t, side="right") - 1
            seg = tr["segment"].to_numpy()
            out["segment"] = np.where(idx >= 0, seg[np.clip(idx, 0, len(seg) - 1)], None)
        ref_dir = _interp_dir(tr["t_display"], servo_direction(tr["phi_ref_p"], tr["phi_ref_t"], geom), t)
        out["e"], out["e_x"], out["e_y"] = camera_errors(ref_dir, out["theta_p"], out["theta_t"], geom)
        # The old error (before 02.12.2026) -- difference of servo angles per axis; reference only, metrics do not use it.
        out["d_servo_p"] = out["phi_ref_p"] - out["theta_p"]
        out["d_servo_t"] = out["phi_ref_t"] - out["theta_t"]
        hfov, vfov = run.cfg("CAMERA_HFOV_DEG", 60.0), run.cfg("CAMERA_VFOV_DEG", 45.0)
        # Without ground truth or θ on a frame (run edges) -- unknown, NaN, not "outside the FOV".
        in_fov = (out["e_x"].abs() <= hfov / 2) & (out["e_y"].abs() <= vfov / 2)
        out["in_fov"] = in_fov.where(out["e"].notna())
        # The truth about the frame the detector saw (rendered with the camera angle at t_display).
        truth_in = pd.Series(_truth_in_frame(run, tr, t), index=out.index)
        out["in_frame_truth"] = truth_in.map({1.0: True, 0.0: False})
        out["in_view"] = out["in_frame_truth"].where(truth_in.notna(), out["in_fov"])
    else:
        out["visible"] = True

    # Target loss: the target is visible (by ground truth), but not in the frame (in_view) or not detected
    # for longer than MAX_MISSED_FRAMES frames in a row. Frames where the target is hidden on purpose (C5) are not counted.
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
        in_view = np.array([True if pd.isna(v) else bool(v) for v in out["in_view"]], bool)
        lost |= out["visible"].to_numpy(bool) & ~in_view
    out["lost"] = lost
    return out


# ---------------------------------------------------------------- metrics
def _stats_abs(x):
    x = np.abs(np.asarray(x, float))
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(rms=None, mean_abs=None, p95=None, max=None, n=0)
    return dict(rms=float(np.sqrt(np.mean(x ** 2))), mean_abs=float(x.mean()),
                p95=float(np.percentile(x, 95)), max=float(x.max()), n=int(len(x)))


def loss_episodes(err):
    """Loss episodes: (t_start, t_end or None if the target was never reacquired)."""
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
    """C5: from the target appearance (visible 0 -> 1) to the first detection, s."""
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
    """Segments where the target stands still: segment == 'stop' or the angular velocity of the ground truth on the sphere < STOP_SPEED_DEG_S."""
    if "segment" in err and (err["segment"] == "stop").any():
        still = (err["segment"] == "stop").to_numpy()
    else:
        t = err["t"].to_numpy(float)
        a = servo_direction(err["phi_ref_p"], err["phi_ref_t"], err.attrs.get("geom"))
        # Angular velocity of the direction to the target: mean of two neighboring steps (like np.gradient), °/s.
        speed = np.full(len(t), np.inf)
        if len(t) > 1:
            dt = np.diff(t)
            step = sphere_angle(a[1:], a[:-1]) / np.where(dt > 0, dt, np.nan)
            speed[0], speed[-1] = step[0], step[-1]
            speed[1:-1] = (step[:-1] + step[1:]) / 2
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
    """Overshoot, settling time to ±1° and the number of oscillations after the target stops.

    Along the frame axes (e_x, e_y). The target motion before the stop -- the shift of the direction to the target over 5 frames,
    projected onto the camera's r and u at the start of the stop (not the difference of servo angles).
    """
    overs, settles, oscs = [], [], []
    geom = err.attrs.get("geom")
    ref = servo_direction(err["phi_ref_p"], err["phi_ref_t"], geom)
    for i, j in intervals:
        k0 = max(0, i - 5)
        _, r_i, u_i = camera_basis(err["theta_p"].iat[i], err["theta_t"].iat[i], geom)
        delta = ref[i] - ref[k0]
        for axis, basis in (("x", r_i), ("y", u_i)):
            e = err[f"e_{axis}"].to_numpy(float)[i:j + 1]
            t = err["t"].to_numpy(float)[i:j + 1]
            move = float(np.degrees(np.dot(delta, basis)))
            if not np.isfinite(move) or abs(move) < 0.5 or not np.isfinite(e).any():
                continue  # the target did not move along this frame axis before the stop
            s = math.copysign(1.0, move)
            # The camera lags -- the target is ahead in the direction of motion, e has the same sign; overshot -- the opposite one.
            overs.append(float(max(0.0, np.nanmax(-s * e))))
            outside = np.where(np.abs(e) > SETTLE_BAND_DEG)[0]
            if len(outside) == 0:
                settles.append(0.0)
            elif outside[-1] < len(e) - 1:
                settles.append(float(t[outside[-1] + 1] - t[0]))
            else:
                settles.append(None)  # did not settle before the end of the stop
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
    """C1: for each ω step (segment) -- e_rms, number of losses and the share of frames without the target.

    Only the FIRST segment of each step (the first C1 cycle). After 54 s C1 starts again
    from 10 °/s, and a loss dragging on from the end of the 90 °/s step used to be attributed to the
    10 °/s step -- ω_max of the reactive methods came out empty (series test_20261202-160258).
    lost_frac -- share of the step's frames with a target loss (lost), among the frames where the target is visible.
    """
    cols = ["omega_step", "e_rms", "e_mean_abs", "n_losses", "lost_frac", "duration_s"]
    if "segment" not in err:
        return pd.DataFrame(columns=cols)
    seg = pd.to_numeric(err["segment"], errors="coerce")
    block = (seg != seg.shift()).cumsum()  # number of a continuous segment
    first = {}
    for b, omega in zip(block[seg.notna()], seg[seg.notna()]):
        first.setdefault(float(omega), b)
    rows = []
    for omega in sorted(first):
        part = err[(block == first[omega]).to_numpy()]
        if len(part) < 2:
            continue
        vis = part["visible"].to_numpy(bool) if "visible" in part else np.ones(len(part), bool)
        st = _stats_abs(part["e"])
        rows.append({"omega_step": omega, "e_rms": st["rms"], "e_mean_abs": st["mean_abs"],
                     "n_losses": len(loss_episodes(part)),
                     "lost_frac": float(part["lost"].to_numpy(bool)[vis].mean()) if vis.any() else None,
                     "duration_s": float(part["t"].iat[-1] - part["t"].iat[0])})
    return pd.DataFrame(rows, columns=cols)


OMEGA_LOST_FRAC_MAX = 0.05  # omega_max_lf: a step is "held" if without the target ≤ 5 % of its frames


def omega_max(table):
    """The largest ω step up to which (inclusive) there is no target loss (the first C1 cycle)."""
    best = None
    for _, row in table.sort_values("omega_step").iterrows():
        if row["n_losses"] > 0:
            break
        best = row["omega_step"]
    return best


def omega_max_lost_frac(table, max_frac=OMEGA_LOST_FRAC_MAX):
    """The largest ω step up to which (inclusive) the target is outside the frame no longer than max_frac of the step time.

    The prediction methods briefly overshoot the target at a C1 reversal (a loss episode of 2–3 frames),
    while the reactive one lags but keeps it in the frame -- by omega_max (no loss at all) the reactive one
    looks better, although at 90 °/s it loses the target for 17–37 % of the time vs 5–7 % (series
    test_20261202-160258). This metric compares exactly the share of time without the target.
    """
    best = None
    for _, row in table.sort_values("omega_step").iterrows():
        lf = row["lost_frac"]
        if lf is None or not np.isfinite(lf) or lf > max_frac:
            break
        best = row["omega_step"]
    return best


def drift_table(err, window_s=DRIFT_WINDOW_S):
    """Long run: e_rms in windows of window_s."""
    if len(err) == 0:
        return pd.DataFrame(columns=["window", "t_start", "e_rms", "n_losses"])
    t0 = err["t"].iat[0]
    win = ((err["t"] - t0) // window_s).astype(int)
    rows = [{"window": int(w), "t_start": float(w * window_s), "e_rms": _stats_abs(part["e"])["rms"],
             "n_losses": len(loss_episodes(part))} for w, part in err.groupby(win)]
    return pd.DataFrame(rows)


def pred_error(run, err):
    """Error of the prediction itself: angle on the sphere between φ_pred(t) and φ_ref(t + horizon)."""
    f = run.frames
    if "phi_pred_p" not in f or f["phi_pred_p"].notna().sum() == 0 or not err.attrs.get("has_truth"):
        return None
    geom = err.attrs.get("geom")
    tr = run.truth.sort_values("t_display")
    t_future = f["t_cap"].to_numpy(float) + f["horizon_s"].fillna(0).to_numpy(float)
    ref = _interp_dir(tr["t_display"], servo_direction(tr["phi_ref_p"], tr["phi_ref_t"], geom), t_future)
    pred = servo_direction(f["phi_pred_p"], f["phi_pred_t"], geom)
    return _stats_abs(sphere_angle(pred, ref))["rms"]


def run_metrics(run, center_deg=DEFAULT_CENTER_DEG):
    """All metrics of a run -> (summary dict, tables for saving)."""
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
         "has_truth": bool(err.attrs.get("has_truth")), "metrics_version": METRICS_VERSION}
    tables = {"frame_errors": err}

    if s["has_truth"]:
        tot = _stats_abs(err["e"])
        s.update(e_rms=tot["rms"], e_mean_abs=tot["mean_abs"], e_p95=tot["p95"], e_max=tot["max"])
        for axis in ("x", "y"):
            a = _stats_abs(err[f"e_{axis}"])
            s.update({f"e_rms_{axis}": a["rms"], f"e_mean_abs_{axis}": a["mean_abs"],
                      f"e_p95_{axis}": a["p95"], f"e_max_{axis}": a["max"]})
        valid = err["e"].notna()
        s["center_deg"] = center_deg
        s["center_ratio"] = float((err.loc[valid, "e"] <= center_deg).mean()) if valid.any() else None
        # Target in frame: the scene truth (in_frame_truth), where it is absent -- geometry (in_fov); see in_view.
        vis = err["visible"] & err["in_view"].notna()
        s["fov_ratio"] = float(err.loc[vis, "in_view"].astype(float).mean()) if vis.any() else None
        vis_g = err["visible"] & err["in_fov"].notna()
        s["fov_ratio_geom"] = float(err.loc[vis_g, "in_fov"].astype(float).mean()) if vis_g.any() else None
        s["pred_err_rms"] = pred_error(run, err)

        stops = stop_intervals(err, run.truth)
        s.update(stop_response(err, stops))

        if str(cfg.get("scenario")).upper() == "C1":
            table = omega_table(err)
            tables["omega"] = table
            s["omega_max"] = omega_max(table)
            s["omega_max_lf"] = omega_max_lost_frac(table)
            # Share of time without the target on the two fastest steps (80 and 90 °/s) -- where the methods diverge.
            fast = table[table["omega_step"] >= 80]
            s["lost_frac_fast"] = float(fast["lost_frac"].mean()) if len(fast) and fast["lost_frac"].notna().any() \
                else None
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

    # Technical indicators.
    if len(f) > 1:
        t = f["t_cap"].to_numpy(float)
        s["fps"] = float((len(t) - 1) / (t[-1] - t[0]))
        busy = (f["t_cmd_ready"] - f["t_det_start"]).to_numpy(float)
        busy = busy[np.isfinite(busy)]
        s["loop_hz"] = float(1.0 / busy.mean()) if len(busy) and busy.mean() > 0 else None
    ev = run.events
    s["frame_drops"] = int((ev["type"] == "frame_drop").sum()) if len(ev) else 0
    s["serial_timeouts"] = int(((ev["type"] == "serial_timeout") &
                                ~ev["details"].astype(str).str.contains("restored|\u0432\u0456\u0434\u043d\u043e\u0432\u043b\u0435\u043d\u043e")).sum()) if len(ev) else 0  # old runs logged the Ukrainian word
    s["cmd_rate_hz"] = float(len(run.cmds) / duration) if duration else None
    if len(run.servo) > 1:
        ts = servo_time(run.servo).to_numpy(float)
        s["servo_rate_hz"] = float((len(ts) - 1) / (ts[-1] - ts[0])) if ts[-1] > ts[0] else None
    s["cpu_load"] = run.runtime.get("cpu_load")
    # Run validity (servo stall, lost frames, Arduino reboot) -- validity.py.
    try:
        from .validity import run_validity
        s.update(run_validity(run))
    except Exception as exc:  # noqa: BLE001 -- the check must not break the metrics
        s["validity_error"] = f"{type(exc).__name__}: {exc}"

    # Latency components visible from the run itself.
    for name, st in run_latency(run).items():
        s[f"{name}_mean"] = st["mean"]
        s[f"{name}_p95"] = st["p95"]

    # Target identity among several objects (analysis/identity.py): only if there is data;
    # an error here must not break the rest of the run metrics.
    try:
        from .identity import identity_metrics
        s.update(identity_metrics(run))
    except Exception as exc:  # noqa: BLE001
        s["identity_error"] = f"{type(exc).__name__}: {exc}"
    return s, tables
