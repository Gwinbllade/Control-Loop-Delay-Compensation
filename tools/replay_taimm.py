"""Offline replay of TA-IMM-FF on a recorded run (simulation with ground truth truth.csv).

The predictor receives the same as live: detections from frames.csv (box), the history of the driver's measured angles
(servo.csv: t_pc_recv, theta_*_filt -- what angles_at returned), the clock.now() moments (t_det_end) and the commanded
angles. It reproduces the live run (track restarts -- 1:1, docs/LATENCY_COMPENSATION.md, section 5.10), but
open-loop: the camera moves as in the recording, so only the predictor's estimates are compared with the truth.
For comparing versions of the method without servos: the same input data, different parameters.

  python tools/replay_taimm.py runs/<series> [--glob "*taimm*"] [--param k=v ...]
  python tools/replay_taimm.py runs/<series> --param align_interval=False reinit_max_sd=none cam_memory=8  # as before 03.12.2026

Prints, per latency profile (by run name _lp<profile>), the averages after the 10th second:
reinit -- track restarts per run, e_est -- error of the φ estimate at the measurement moment, °,
e_pred / e_pred_med -- error of the φ prediction at t_cap + 0.25 s (mean / median), °, tau_err_ms -- |τ̂ − L|, ms.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")
from tracker import clock, config  # noqa
from tracker.models import Detection, FrameContext  # noqa
from tracker.registry import parse_params  # noqa
from tracker.sim import settings  # noqa
import tracker.prediction.taimm.predictor as tp  # noqa


def replay(run_dir, params):
    cfg = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8"))
    sim = cfg["sim"]
    settings.apply_camera_config(sim["width"], sim["height"], sim["hfov_deg"])
    config.CAMERA_DELAY_S = cfg["controller"]["camera_delay_s"]
    f = pd.read_csv(os.path.join(run_dir, "frames.csv"))
    sv = pd.read_csv(os.path.join(run_dir, "servo.csv"))
    tr = pd.read_csv(os.path.join(run_dir, "truth.csv")).sort_values("t_display")
    sv = sv.dropna(subset=["theta_p_filt", "theta_t_filt"])
    ts = sv.t_pc_recv.to_numpy(float)
    sp, st = sv.theta_p_filt.to_numpy(float), sv.theta_t_filt.to_numpy(float)
    state = {"now": 0.0}

    def theta_at(t):
        k = np.searchsorted(ts, state["now"], side="right")
        if k < 2 or state["now"] - ts[k - 1] > config.FEEDBACK_TIMEOUT_S:
            return None
        return float(np.interp(t, ts[:k], sp[:k])), float(np.interp(t, ts[:k], st[:k]))

    tp.clock.now = lambda: state["now"]
    pred = tp.TaimmPredictor(**params)
    events = []
    pred.event_listener = lambda typ, det: events.append((state["now"], typ, det))
    w, h = sim["width"], sim["height"]
    rows = []
    prev_cmd = None
    t_disp, refp, reft = tr.t_display.to_numpy(float), tr.phi_ref_p.to_numpy(float), tr.phi_ref_t.to_numpy(float)
    for r in f.itertuples(index=False):
        t_cap = float(r.t_cap)
        state["now"] = float(r.t_det_end) if not pd.isna(r.t_det_end) else t_cap
        det = None
        if int(r.detected) == 1 and not pd.isna(r.bbox_x):
            det = Detection(int(r.bbox_x), int(r.bbox_y), int(r.bbox_w), int(r.bbox_h), t_cap)
        theta = theta_at(t_cap - config.CAMERA_DELAY_S)
        ctx = FrameContext(t_cap=t_cap, frame_size=(w, h), theta=theta, cmd=prev_cmd, horizon_s=0.25,
                           theta_at=theta_at)
        pred.update(det, t_cap, ctx)
        prev_cmd = (float(r.cmd_p), float(r.cmd_t)) if not pd.isna(r.cmd_p) else prev_cmd
        if pred.phi_pred is not None and pred._axes[0].ready:
            est = [float(ax.estimate()[0]) for ax in pred._axes]
            ref_now = (np.interp(pred._t_filt, t_disp, refp), np.interp(pred._t_filt, t_disp, reft))
            ref_h = (np.interp(t_cap + 0.25, t_disp, refp), np.interp(t_cap + 0.25, t_disp, reft))
            c = abs(np.cos(np.radians(ref_now[1] - config.TILT_LEVEL_DEG)))
            rows.append({"t": t_cap - f.t_cap.iat[0], "tau": pred.cam_delay,
                         "e_est": np.hypot((est[0] - ref_now[0]) * c, est[1] - ref_now[1]),
                         "e_pred": np.hypot((pred.phi_pred[0] - ref_h[0]) * c, pred.phi_pred[1] - ref_h[1])})
    d = pd.DataFrame(rows)
    L = np.interp(f.t_cap.to_numpy(float), (tr.t_display + tr.latency_s).to_numpy(float), tr.latency_s)
    d["L"] = L[-len(d):] if len(d) <= len(L) else np.nan
    n_re = sum(1 for e in events if e[1] == "track_reinit")
    late = d[d.t >= 10]
    return {"reinit": n_re, "e_est": late.e_est.mean(), "e_pred": late.e_pred.mean(),
            "e_pred_med": late.e_pred.median(), "tau_err_ms": (late.tau - late.L).abs().mean() * 1000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--param", nargs="*", default=[])
    ap.add_argument("--glob", default="*taimm*")
    a = ap.parse_args()
    params = parse_params(a.param)
    runs = [a.path] if os.path.exists(os.path.join(a.path, "frames.csv")) else sorted(
        p for p in glob.glob(os.path.join(a.path, a.glob)) if "__" not in p)
    out = []
    for p in runs:
        n = os.path.basename(p)
        prof = (re.search(r"_lp([a-z]+)", n) or [None, "const"])[1]
        res = replay(p, params)
        res.update(run=n[:3], profile=prof)
        out.append(res)
    d = pd.DataFrame(out)
    print(d.groupby("profile")[["reinit", "e_est", "e_pred", "e_pred_med", "tau_err_ms"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
