"""Reference of metrics and columns, run search, cached metrics (for viewer.py and export.py).

A module without a Qt dependency. Metric formulas -- analysis/metrics.py, description -- docs/METRICS.md.
Only names, units and explanations are here, to show and export metrics clearly.
"""

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .io import find_runs, load_run
from .latency import fit_actuation, flash_samples, stats
from .metrics import DEFAULT_CENTER_DEG, METRICS_VERSION, frame_errors, run_metrics

# ---------------------------------------------------------------- metric reference
# summary.json key -> (name, units, explanation). The order is the display order.
METRIC_INFO = {
    "e_rms": ("Holding error, RMS", "°", "√mean(e²), e = ∠(direction to the target φ_ref, camera axis θ) -- angular distance on the sphere; the main metric (2.1)"),
    "e_mean_abs": ("Mean error", "°", "mean(e)"),
    "e_p95": ("Error, 95th percentile", "°", "95 % of frames have a smaller error"),
    "e_max": ("Maximum error", "°", "max(e)"),
    "e_rms_x": ("RMS error along the frame horizontal", "°", "√mean(e_x²), e_x = atan2(target·r, target·d)"),
    "e_rms_y": ("RMS error along the frame vertical", "°", "√mean(e_y²), e_y = atan2(target·u, target·d)"),
    "e_mean_abs_x": ("Mean |e_x|", "°", "along the frame horizontal"),
    "e_mean_abs_y": ("Mean |e_y|", "°", "along the frame vertical"),
    "e_p95_x": ("p95 |e_x|", "°", "along the frame horizontal"),
    "e_p95_y": ("p95 |e_y|", "°", "along the frame vertical"),
    "e_max_x": ("max |e_x|", "°", "along the frame horizontal"),
    "e_max_y": ("max |e_y|", "°", "along the frame vertical"),
    "center_deg": ("Central zone threshold", "°", "--center-deg (default 5°)"),
    "center_ratio": ("Fraction of frames in the center", "0–1", "fraction of frames with e ≤ center_deg"),
    "fov_ratio": ("Fraction of frames with the target in the frame", "0–1", "scene truth: x_screen_px of the frame is present (truth.csv); without it -- |e_x| ≤ HFOV/2 and |e_y| ≤ VFOV/2; only frames with a visible target"),
    "fov_ratio_geom": ("Fraction of frames in the field of view (geometry)", "0–1", "|e_x| ≤ HFOV/2 and |e_y| ≤ VFOV/2 by θ(t_cap); reference, differs from fov_ratio by the camera latency and θ glitches"),
    "n_losses": ("Target losses", "pcs", "episodes: the target outside the FOV or not detected > MAX_MISSED_FRAMES frames"),
    "t_reacq_mean": ("Mean loss duration", "s", "from the start of a loss to the reacquisition"),
    "n_not_reacquired": ("Losses without reacquisition", "pcs", "episodes that lasted until the end of the run"),
    "t_reappear_detect_mean": ("Detection time after reappearance", "s", "C5: from visible 0 → 1 to the first detection"),
    "pred_err_rms": ("Prediction error, RMS", "°", "√mean(∠(φ_pred(t), φ_ref(t + horizon))²), angle on the sphere"),
    "n_stops": ("Target stops", "pcs", "C4: segments segment = stop ≥ 0.5 s"),
    "overshoot_deg": ("Overshoot, mean", "°", "after target stops"),
    "overshoot_max_deg": ("Overshoot, maximum", "°", "after target stops"),
    "settle_s": ("Settling time ±1°", "s", "mean, after a target stop"),
    "settle_failed": ("Did not settle", "pcs", "stops at which |e| did not enter ±1°"),
    "n_osc": ("Oscillations after a stop", "pcs", "mean number of sign changes of e (hysteresis 0.2°)"),
    "omega_max": ("Limiting angular velocity", "°/s", "C1: the largest ω step up to which, inclusive, there is no target loss (first C1 cycle)"),
    "omega_max_lf": ("Limiting ω (≤ 5 % without target)", "°/s", "C1: the largest ω step up to which, inclusive, the target is out of the frame in ≤ 5 % of the step frames (first cycle)"),
    "lost_frac_fast": ("Without target at 80–90 °/s", "0–1", "C1: mean fraction of frames with a loss on the 80 and 90 °/s steps"),
    "e_rms_drift_per_min": ("e_rms drift", "°/min", "slope of e_rms by minutes (runs ≥ 2 min)"),
    "e_img_rms": ("Error from detection, RMS", "°", "e_img = √(α² + β²), without ground truth"),
    "e_img_mean": ("Error from detection, mean", "°", "mean(e_img)"),
    "e_img_p95": ("Error from detection, p95", "°", "95th percentile of e_img"),
    "detect_ratio": ("Fraction of frames with a detection", "0–1", "detected = 1"),
    "fps": ("Frame rate", "Hz", "(N − 1) / (t_cap,last − t_cap,first)"),
    "loop_hz": ("Pipeline throughput", "Hz", "1 / mean(t_cmd_ready − t_det_start)"),
    "frame_drops": ("Dropped frames", "pcs", "frame_drop events"),
    "serial_timeouts": ("Measurement stream interruptions", "pcs", "serial_timeout events"),
    "cmd_rate_hz": ("Command rate", "Hz", "cmds.csv rows / duration"),
    "servo_rate_hz": ("Servo measurement rate", "Hz", "servo.csv rows by MCU time"),
    "cpu_load": ("CPU load", "core fraction", "cpu_process_s / duration_s from runtime.json"),
    "valid": ("Run is valid", "", "no servo stall, frame loss > FRAME_LOSS_MAX, mcu_reset, feedback_fault (analysis/validity.py)"),
    "invalid_reason": ("Why invalid", "", "stall <axis> <s>; frames <fraction>; mcu_reset; feedback_fault"),
    "stall_s": ("Servo stall", "s", "total duration: |command − angle| > STALL_GAP_DEG, the shaft stands still (servo.csv)"),
    "n_stalls": ("Servo stalls", "pcs", "StallDetector episodes over servo.csv"),
    "frame_loss_ratio": ("Lost frames", "0–1", "by t_cap intervals: an interval of k periods -- k − 1 lost"),
    "tau_det_mean": ("τ_det, mean", "s", "t_det_end − t_det_start"),
    "tau_det_p95": ("τ_det, p95", "s", "detection"),
    "tau_proc_mean": ("τ_proc, mean", "s", "t_cmd_ready − t_det_end"),
    "tau_proc_p95": ("τ_proc, p95", "s", "state estimation and controller"),
    "tau_tx_mean": ("τ_tx, mean", "s", "from echo: t_cmd_mcu − t_cmd_ready"),
    "tau_tx_p95": ("τ_tx, p95", "s", "command transmission to the MCU"),
    "tau_cap_mean": ("τ_cap, mean", "s", "identify flash: t_cap_seen − t_flash"),
    "tau_cap_median": ("τ_cap, median", "s", "identify flash"),
    "tau_cap_p95": ("τ_cap, p95", "s", "identify flash"),
    "tau_cap_std": ("τ_cap, std", "s", "identify flash"),
    "tau_cap_N": ("Flashes", "pcs", "identify flash"),
    "act_pan_a": ("τ_act pan: constant a", "s", "identify step: t_end − t_cmd = a + b·|Δθ|"),
    "act_pan_b": ("τ_act pan: slope b", "s/°", "inverse servo speed"),
    "act_pan_r2": ("τ_act pan: R²", "", "fit quality"),
    "act_pan_dead_mean": ("Pan dead time", "s", "t_start − t_cmd, mean"),
    "act_tilt_a": ("τ_act tilt: constant a", "s", "identify step: t_end − t_cmd = a + b·|Δθ|"),
    "act_tilt_b": ("τ_act tilt: slope b", "s/°", "inverse servo speed"),
    "act_tilt_r2": ("τ_act tilt: R²", "", "fit quality"),
    "act_tilt_dead_mean": ("Tilt dead time", "s", "t_start − t_cmd, mean"),
    "n_steps": ("Steps", "pcs", "identify step: steps.csv rows"),
    "has_truth": ("Ground truth present", "", "truth.csv (simulation only)"),
    "metrics_version": ("Metric formula version", "", "3 -- ω_max by the first C1 cycle, omega_max_lf, run validity; 2 -- error on the sphere, target in frame from truth.csv (02.12.2026); no key -- old (servo angle difference)"),
    "n_frames": ("Frames", "pcs", "frames.csv rows"),
    "duration_s": ("Duration", "s", "runtime.json or t_cap"),
}
# Service keys of summary.json that are not metrics.
KEY_FIELDS = ("run_id", "scenario", "mode", "horizon_s", "filter", "repeat")

# Excel number format by units.
UNIT_FORMATS = {"°": "0.00", "°/s": "0.00", "°/min": "0.000", "s": "0.000", "s/°": "0.00000", "0–1": "0.000",
                "Hz": "0.0", "pcs": "0", "core fraction": "0.00"}


def metric_rows(summary):
    """Run metrics for the table: [(key, name, value, units, explanation)].

    Known ones first (in METRIC_INFO order), then new keys the reference does not know yet
    (other branches will add them) -- with an empty name and units.
    """
    rows = []
    for key, (name, unit, note) in METRIC_INFO.items():
        if key in summary:
            rows.append((key, name, summary[key], unit, note))
    for key, value in summary.items():
        if key not in METRIC_INFO and key not in KEY_FIELDS:
            rows.append((key, "", value, "", ""))
    return rows


# ---------------------------------------------------------------- CSV columns
def column_format(name):
    """Excel number format for a CSV column: time -- 0.000, angles -- 0.00, the rest -- None."""
    n = name.lower()
    if n == "t_mcu":
        return "0"  # MCU micros(), integer
    if n == "t_cmd_echo":
        return None  # flag 1/0
    if n in ("t", "t_rel") or n.startswith(("t_", "tau_")) or n.endswith("_s"):
        return "0.000"
    if n.endswith(("_world",)):
        return "0.000"
    if n.startswith(("theta", "phi", "alpha", "beta", "omega", "e_", "cmd_p", "cmd_t", "amp")) \
            or n in ("e", "e_img") or n.endswith("_deg"):
        return "0.00"
    if n.endswith("_px") or n.startswith("adc_"):
        return "0.0"
    return None


# ---------------------------------------------------------------- run parameters
def _fmt_params(d):
    if not d:
        return ""
    return ", ".join(f"{k}={v}" for k, v in d.items())


def key_params(config):
    """Main parameters from config.json: [(name, value)]. Missing keys are skipped."""
    c = config or {}
    flt = c.get("filter") if isinstance(c.get("filter"), dict) else {}
    det = c.get("detector") if isinstance(c.get("detector"), dict) else {}
    sel = c.get("selector") if isinstance(c.get("selector"), dict) else {}
    pred_cfg = c.get("predictor_cfg") if isinstance(c.get("predictor_cfg"), dict) else {}
    ctrl = c.get("controller") if isinstance(c.get("controller"), dict) else {}
    rows = [
        ("Run", c.get("run_id")),
        ("Start", c.get("started")),
        ("Mode", c.get("mode")),
        ("Prediction horizon, s", c.get("horizon_s")),
        ("Filter", flt.get("name")),
        ("Filter parameters", _fmt_params({k: v for k, v in flt.items() if k != "name" and v is not None})),
        ("Scenario", c.get("scenario")),
        ("Repeat", c.get("repeat")),
        ("Detector", " / ".join(str(x) for x in (det.get("key"), det.get("name")) if x)),
        ("Detector parameters", _fmt_params(det.get("params"))),
        ("Detector input, px", "×".join(str(x) for x in det.get("input_size", []) or [])),
        ("Selector", " / ".join(str(x) for x in (sel.get("key"), sel.get("name")) if x)),
        ("Selector parameters", _fmt_params(sel.get("params"))),
        ("Predictor", " / ".join(str(x) for x in (pred_cfg.get("key"), c.get("predictor")) if x)),
        ("Predictor parameters", _fmt_params(pred_cfg.get("params"))),
        ("Controller", _fmt_params(ctrl)),
        ("Frame source", c.get("source")),
        ("Servo driver", c.get("driver")),
        ("Port", c.get("port")),
        ("Simulation", _fmt_params(c.get("sim")) if isinstance(c.get("sim"), dict) else c.get("sim")),
        ("Duration (set), s", c.get("duration_s")),
        ("Note", c.get("note")),
        ("Git", " ".join(str(x) for x in (c.get("git_branch"), (c.get("git_commit") or "")[:10],
                                         "(uncommitted changes)" if c.get("git_dirty") else "") if x)),
        ("Python / OS", " / ".join(str(x) for x in (c.get("python"), c.get("platform")) if x)),
    ]
    if "identify" in c:
        rows.append(("identify.py", json.dumps(c["identify"], ensure_ascii=False)))
    return [(k, v) for k, v in rows if v not in (None, "", [])]


def runtime_params(runtime):
    """Summary of runtime.json: [(name, value)]."""
    r = runtime or {}
    rows = [("Duration, s", r.get("duration_s")), ("Process CPU, s", r.get("cpu_process_s")),
            ("CPU load, core fraction", r.get("cpu_load")), ("Cores", r.get("cpu_count")),
            ("Frames", r.get("frames")), ("Median frame period, s", r.get("median_frame_period_s"))]
    if isinstance(r.get("rows"), dict):
        rows.append(("Rows in files", _fmt_params(r["rows"])))
    if isinstance(r.get("clock_sync"), dict):
        rows.append(("Clock synchronization", _fmt_params(r["clock_sync"])))
    return [(k, v) for k, v in rows if v is not None]


def flatten(d, prefix=""):
    """Nested dict -> [(key.path, value)]; lists -- as a JSON string."""
    out = []
    for k, v in (d or {}).items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v:
            out.extend(flatten(v, key))
        elif isinstance(v, (list, tuple, dict)):
            out.append((key, json.dumps(v, ensure_ascii=False)))
        else:
            out.append((key, v))
    return out


# ---------------------------------------------------------------- metrics with a cache
@dataclass
class RunData:
    """A run together with metrics and per-frame errors (for viewing and export)."""

    run: object
    summary: dict = field(default_factory=dict)
    err: pd.DataFrame = None  # frame_errors(run) or None
    tables: dict = field(default_factory=dict)  # omega, drift
    source: str = ""  # where the metrics come from: summary.json / computed / error
    errors: list = field(default_factory=list)  # soft error messages

    @property
    def path(self):
        return self.run.path


def _newest_input(path):
    """The latest modification time of the run input files (CSV from the logger, config/runtime)."""
    names = ("config.json", "runtime.json", "frames.csv", "servo.csv", "truth.csv", "events.csv", "cmds.csv")
    times = [os.path.getmtime(os.path.join(path, n)) for n in names if os.path.exists(os.path.join(path, n))]
    return max(times) if times else 0.0


def cached_summary(path):
    """summary.json if it exists, is not older than the run files and has the same formula version; otherwise None."""
    p = os.path.join(path, "summary.json")
    if not os.path.exists(p) or os.path.getmtime(p) < _newest_input(path):
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    # Computed with old formulas (before METRICS_VERSION) -- recompute.
    if data.get("has_truth") and data.get("metrics_version") != METRICS_VERSION:
        return None
    return data


def identify_summary(run):
    """Summary of an identify.py run: τ_cap (flash.csv) and the τ_act fit (steps.csv)."""
    out = {}
    flash = run.extra.get("flash")
    if flash is not None and len(flash) and "tau_cap" in flash:
        st = stats(flash_samples(flash))
        out.update({f"tau_cap_{k}": st[k] for k in ("mean", "median", "p95", "std", "N")})
    steps = run.extra.get("steps")
    if steps is not None and len(steps) and {"axis", "amp", "t_cmd", "t_start", "t_end"} <= set(steps.columns):
        out["n_steps"] = int(len(steps))
        for axis, d in fit_actuation(steps).items():
            fit = d["fit"]
            out.update({f"act_{axis}_a": fit["a"], f"act_{axis}_b": fit["b"], f"act_{axis}_r2": fit["r2"],
                        f"act_{axis}_dead_mean": d["dead_time"]["mean"]})
    return out


def load_run_data(path, center_deg=DEFAULT_CENTER_DEG, use_cache=True):
    """Loads a run and computes the metrics; errors are not raised but collected in errors.

    Metrics are taken from summary.json if it is fresh (and use_cache), otherwise
    computed by run_metrics (nothing is written to files -- the viewer only reads).
    """
    run = load_run(path)
    data = RunData(run=run)
    if len(run.frames) == 0:
        data.summary = {"run_id": run.run_id}
        try:
            ident = identify_summary(run)
        except Exception as exc:
            ident = {}
            data.errors.append(f"identify: {type(exc).__name__}: {exc}")
        data.summary.update(ident)
        data.source = ("identify.py run (flash.csv / steps.csv)" if ident
                       else "no frames (frames.csv empty or missing)")
        return data
    cached = cached_summary(path) if use_cache else None
    if cached is not None:
        data.summary, data.source = cached, "summary.json"
        for name in ("omega", "drift"):
            p = os.path.join(path, f"{name}.csv")
            if os.path.exists(p) and os.path.getsize(p) > 0:
                data.tables[name] = pd.read_csv(p)
        try:
            data.err = frame_errors(run)
        except Exception as exc:  # new columns/formats -- do not crash the viewer
            data.errors.append(f"frame_errors: {type(exc).__name__}: {exc}")
        return data
    try:
        summary, tables = run_metrics(run, center_deg)
        data.summary, data.source = summary, "computed now (run_metrics)"
        data.err = tables.pop("frame_errors", None)
        data.tables = tables
    except Exception as exc:
        data.errors.append(f"run_metrics: {type(exc).__name__}: {exc}")
        data.summary, data.source = {"run_id": run.run_id}, "metrics computation error"
        try:
            data.err = frame_errors(run)
        except Exception as exc2:
            data.errors.append(f"frame_errors: {type(exc2).__name__}: {exc2}")
    return data


def summaries_table(datas):
    """Metrics table of several runs: a row per run, group keys first."""
    rows = []
    for d in datas:
        s = dict(d.summary)
        cfg = d.run.config
        for k in KEY_FIELDS:
            if s.get(k) is None:
                v = cfg.get(k) if k != "filter" else (cfg.get("filter") or {}).get("name")
                s[k] = v if k != "run_id" else d.run.run_id
        s["path"] = d.path
        rows.append(s)
    df = pd.DataFrame(rows)
    first = [c for c in KEY_FIELDS if c in df] + [c for c in METRIC_INFO if c in df]
    rest = [c for c in df.columns if c not in first and c != "path"]
    return df[first + rest + (["path"] if "path" in df else [])]


# ---------------------------------------------------------------- run search
@dataclass
class RunNode:
    """A node of the runs/ tree: a series (a folder with runs) or a run (a folder with config.json)."""

    path: str
    kind: str  # "series" | "run"
    info: dict = field(default_factory=dict)
    children: list = field(default_factory=list)

    @property
    def name(self):
        return os.path.basename(os.path.normpath(self.path))


def run_info(path):
    """Quick run fields for the tree (without reading CSV)."""
    cfg, rt = {}, {}
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        pass
    p = os.path.join(path, "runtime.json")
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as fh:
                rt = json.load(fh)
        except (OSError, ValueError):
            pass
    flt = cfg.get("filter")
    det = cfg.get("detector")
    kind = ""
    if "identify" in cfg:
        ident = cfg["identify"]
        sub = (ident.get("kind") or ident.get("mode") or "") if isinstance(ident, dict) else str(ident)
        kind = f"identify {sub}"
    return {
        "scenario": cfg.get("scenario") or "", "mode": cfg.get("mode") or kind.strip(),
        "filter": (flt or {}).get("name", "") if isinstance(flt, dict) else (flt or ""),
        "detector": (det or {}).get("key") or (det or {}).get("name", "") if isinstance(det, dict) else "",
        "horizon_s": cfg.get("horizon_s"), "repeat": cfg.get("repeat"),
        "started": cfg.get("started") or "", "frames": rt.get("frames"),
        "duration_s": rt.get("duration_s"), "complete": bool(rt), "identify": "identify" in cfg,
        "has_report": False,
    }


def scan_runs(root, max_depth=4):
    """Run tree in root: series (folders without config.json that contain runs) and runs.

    Service folders (_report, _latency, figures) are skipped. Returns the RunNode of the root series.
    """
    def walk(path, depth):
        node = RunNode(path=path, kind="series",
                       info={"has_report": os.path.isdir(os.path.join(path, "_report"))})
        run_paths = set(find_runs(path)) if os.path.isdir(path) else set()
        try:
            names = sorted(os.listdir(path))
        except OSError:
            names = []
        for name in names:
            p = os.path.join(path, name)
            if p in run_paths:
                node.children.append(RunNode(path=p, kind="run", info=run_info(p)))
            elif (depth < max_depth and os.path.isdir(p) and not name.startswith((".", "_"))
                  and name not in ("figures",)):
                sub = walk(p, depth + 1)
                if sub.children:
                    node.children.append(sub)
        return node

    return walk(os.path.normpath(root), 0)


def iter_runs(node):
    """All runs under a node (recursively)."""
    if node.kind == "run":
        yield node
    for ch in node.children:
        yield from iter_runs(ch)


# ---------------------------------------------------------------- series report
def read_report(series_dir):
    """Files of the series _report/ (after analyze.py all): a dict of tables, text and images."""
    rep = os.path.join(series_dir, "_report")
    out = {"dir": rep, "tables": {}, "markdown": None, "hypotheses": None, "latency": None, "figures": []}
    if not os.path.isdir(rep):
        return out
    for name in ("results", "groups", "comparisons"):
        p = os.path.join(rep, f"{name}.csv")
        if os.path.exists(p) and os.path.getsize(p) > 0:
            try:
                out["tables"][name] = pd.read_csv(p)
            except (OSError, ValueError, pd.errors.EmptyDataError):
                out["tables"][name] = pd.DataFrame()
    p = os.path.join(rep, "hypotheses.md")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            out["markdown"] = fh.read()
    for key, name in (("hypotheses", "hypotheses.json"), ("latency", "latency_runs.json")):
        p = os.path.join(rep, name)
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as fh:
                    out[key] = json.load(fh)
            except (OSError, ValueError):
                pass
    fig = os.path.join(rep, "figures")
    if os.path.isdir(fig):
        out["figures"] = [os.path.join(fig, n) for n in sorted(os.listdir(fig)) if n.lower().endswith(".png")]
    return out


def hypotheses_table(items):
    """hypotheses.json -> DataFrame: id, scenario, verdict and other keys (dict -- as a string)."""
    rows = []
    for it in items or []:
        row = {}
        for k, v in it.items():
            row[k] = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
        rows.append(row)
    df = pd.DataFrame(rows)
    first = [c for c in ("id", "scenario", "verdict") if c in df]
    return df[first + [c for c in df.columns if c not in first]] if len(df) else df


def finite(x):
    """True for a finite number (not None, not NaN)."""
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False
