"""Estimating the camera delay (CAMERA_DELAY_S) from a run with a real camera.

Idea (the same as in TA-IMM-FF, but offline and over the whole run). The absolute target angle
φ = θ(t_cap − d) + α does not depend on the rotation of the camera itself only with the correct
delay d: if d is wrong, the camera motion ω_cam·(d_true − d) leaks into φ.
The target (a person) moves slowly and smoothly, the camera -- in jerks, so the correct d gives
the smoothest φ. Criterion -- the median |Δφ| between neighboring frames with a detection (the median
is robust to detector box jumps). θ -- filtered angles from servo.csv (theta_*_filt,
the potentiometer glitch filter); for old runs the filter is applied here.

The estimate makes sense only if the camera moved in the run (otherwise φ is the same for any d);
then the "contrast" is how many times φ is rougher at the worst delay than at the best one.
"""

import os

import numpy as np
import pandas as pd

DELAYS_S = np.round(np.arange(0.0, 0.401, 0.01), 3)
MIN_DETECTIONS = 60
MIN_CONTRAST = 1.3


def _theta(servo):
    """(t, pan, tilt): filtered angles as angles_at sees them."""
    s = servo.dropna(subset=["theta_p_meas", "theta_t_meas"])
    t = s["t_pc_recv"].to_numpy(float)
    if "theta_p_filt" in s and s["theta_p_filt"].notna().all():
        return t, s["theta_p_filt"].to_numpy(float), s["theta_t_filt"].to_numpy(float)
    from tracker.control.glitch import AngleGate
    out = []
    for ax in ("p", "t"):
        gate = AngleGate()
        cmd = s[f"theta_{ax}_cmd"].to_numpy(float) if f"theta_{ax}_cmd" in s else [None] * len(s)
        out.append(np.array([gate.update(m, None if c is None or np.isnan(c) else c, tt)
                             for m, c, tt in zip(s[f"theta_{ax}_meas"].to_numpy(float), cmd, t)]))
    return t, out[0], out[1]


def estimate_camera_delay(run_dir, delays=DELAYS_S, frame_size=(640, 480)):
    """dict: best_s, contrast, n, curve [(d, median |Δφ|)], reason (if there is no estimate)."""
    from tracker import config
    from tracker.geometry import pixel_to_angles

    frames = pd.read_csv(os.path.join(run_dir, "frames.csv"))
    servo = pd.read_csv(os.path.join(run_dir, "servo.csv"))
    det = frames[frames["detected"] == 1]
    res = {"run": os.path.basename(os.path.normpath(run_dir)), "n": int(len(det)), "best_s": None,
           "contrast": None, "curve": [], "reason": None}
    if len(det) < MIN_DETECTIONS or servo["theta_p_meas"].notna().sum() < 10:
        res["reason"] = f"too few frames with a detection ({len(det)} < {MIN_DETECTIONS}) or angle measurements"
        return res
    w, h = frame_size
    # Field of view of the run -- from config.json, if present (config snapshot).
    import json
    try:
        snap = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8")).get("config", {})
        config_dx, config_dy = snap.get("DEG_PER_PX_X"), snap.get("DEG_PER_PX_Y")
    except (OSError, ValueError):
        config_dx = config_dy = None
    old = (config.DEG_PER_PX_X, config.DEG_PER_PX_Y)
    if config_dx and config_dy:
        config.DEG_PER_PX_X, config.DEG_PER_PX_Y = config_dx, config_dy
    try:
        t, th_p, th_t = _theta(servo)
        tc = det["t_cap"].to_numpy(float)
        u = (det["bbox_x"] + det["bbox_w"] / 2).to_numpy(float)
        v = (det["bbox_y"] + det["bbox_h"] / 2).to_numpy(float)
        near = np.diff(tc) < 0.25
        for d in delays:
            tp, tt = np.interp(tc - d, t, th_p), np.interp(tc - d, t, th_t)
            ab = np.array([pixel_to_angles(uu, vv, ti, (w, h)) for uu, vv, ti in zip(u, v, tt)])
            phi_p, phi_t = tp + ab[:, 0], tt + ab[:, 1]
            step = np.hypot(np.diff(phi_p), np.diff(phi_t))[near]
            res["curve"].append((float(d), float(np.median(step)) if len(step) else float("nan")))
    finally:
        config.DEG_PER_PX_X, config.DEG_PER_PX_Y = old
    vals = np.array([c[1] for c in res["curve"]])
    if not np.isfinite(vals).any():
        res["reason"] = "no neighboring frames with a detection"
        return res
    i = int(np.nanargmin(vals))
    res["best_s"] = res["curve"][i][0]
    res["contrast"] = float(np.nanmax(vals) / max(vals[i], 1e-6))
    if res["contrast"] < MIN_CONTRAST:
        res["reason"] = f"the camera barely moved (contrast {res['contrast']:.2f} < {MIN_CONTRAST})"
    return res
