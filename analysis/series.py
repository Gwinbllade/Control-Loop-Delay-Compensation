"""Summary of a test series (GUI "🧪 Test…", tools/run_series.py): summary.csv, validity, repeats.

Without Qt: used by gui_testmode.SeriesWorker, tools/run_series.py and analyze.py summary.
A summary.csv row = run parameters from the plan (TestPlan.runs) + metrics SUMMARY_METRICS
(analysis.metrics.run_metrics) + validity VALIDITY_COLUMNS (analysis/validity.py).
Invalid runs (valid = False) stay in the summary, but the group means do not include them
(group_means, results window).
"""

import json
import os
import time

import pandas as pd

from tracker import clock, config

from .io import load_run
from .metrics import run_metrics
from .validity import run_validity

# Summary columns: run_metrics key -> (label, format, "higher is better"). The results window
# shows only columns with data (e.g. ω_max -- only C1, overshoot -- only with target stops).
SUMMARY_METRICS = [
    ("e_mean_abs", "Error, °", "{:.2f}", False),
    ("e_p95", "p95, °", "{:.2f}", False),
    ("fov_ratio", "Target in frame", "{:.0%}", True),
    ("center_ratio", "In center", "{:.0%}", True),
    ("n_losses", "Losses", "{:.1f}", False),
    ("detect_ratio", "Detection", "{:.0%}", True),
    ("e_rms", "RMS error, °", "{:.2f}", False),
    ("pred_err_rms", "Prediction error, °", "{:.2f}", False),
    ("omega_max", "ω_max, °/s", "{:.0f}", True),
    ("omega_max_lf", "ω_max (≤5 % without target), °/s", "{:.0f}", True),
    ("lost_frac_fast", "Without target at 80–90 °/s", "{:.0%}", False),
    ("overshoot_deg", "Overshoot, °", "{:.2f}", False),
    ("settle_s", "Settling ±1°, s", "{:.2f}", False),
    ("t_reacq_mean", "Loss duration, s", "{:.2f}", False),
    ("t_reappear_detect_mean", "Detection after reappearance, s", "{:.2f}", False),
]
# Run validity: not quality metrics, but a flag whether to include the run in the comparison.
VALIDITY_COLUMNS = ["valid", "invalid_reason", "stall_s", "frame_loss_ratio", "max_frame_gap_s", "cpu_load"]


def summary_row(path, r):
    """summary.csv row: run parameters r (dict from the plan) + metrics + validity.

    The key r["_invalid_reason"] (the series stopped the run due to a servo stall) makes the run
    invalid even if the offline check does not see it (a short run).
    """
    res = run_metrics(load_run(path))
    s = res[0] if isinstance(res, tuple) else res
    row = {"run": os.path.basename(path), **{k: v for k, v in r.items() if not k.startswith("_")}}
    row.update({k: s.get(k) for k, *_ in SUMMARY_METRICS})
    row.update({k: s.get(k) for k in VALIDITY_COLUMNS})
    if r.get("_invalid_reason") and row.get("valid") is not False:
        row.update(valid=False, invalid_reason=r["_invalid_reason"])
    return row


def summarize_series(series_dir, done_runs):
    """Metrics of each run [(path, parameters)] -> summary.csv in the series folder; returns a DataFrame."""
    df = pd.DataFrame([summary_row(path, r) for path, r in done_runs])
    df.to_csv(os.path.join(series_dir, "summary.csv"), index=False, encoding="utf-8-sig")
    return df


def check_run(path):
    """Validity of a just recorded run (for a repeat in the series): run_validity dict."""
    return run_validity(load_run(path))


def retire_invalid(path, attempt):
    """Renames an invalid attempt to <name>__invalid<k>; returns the new path.

    The folder remains (the viewer sees it as a run), but it does not go into the series summary.
    """
    new = f"{path}__invalid{attempt}"
    k = attempt
    while os.path.exists(new):
        k += 1
        new = f"{path}__invalid{k}"
    os.replace(path, new)
    return new


class StallGuard:
    """on_frame wrapper for pipeline.run: ends the run as soon as a servo stalls (SERIES_STOP_ON_STALL).

    The driver counts stalls since the port was opened (stall_count) and knows whether an axis is stuck now (stalled):
    a stall may have started already between runs, during the return home, as on 02.12.2026.
    tripped -- the run was stopped due to a stall (then it is invalid regardless of the offline check:
    a short run may not accumulate a StallDetector window).
    """

    def __init__(self, driver, on_frame=None):
        self.driver = driver
        self.on_frame = on_frame
        self.start_count = getattr(driver, "stall_count", 0)
        self.tripped = False

    def __call__(self, state):
        if self.on_frame is not None and self.on_frame(state) is False:
            return False
        if not config.SERIES_STOP_ON_STALL:
            return None
        if getattr(self.driver, "stall_count", 0) > self.start_count or getattr(self.driver, "stalled", False):
            self.tripped = True
            return False
        return None


def run_verdict(path, guard=None):
    """Validity of a recorded run taking into account an early stop due to a stall."""
    v = check_run(path)
    if guard is not None and guard.tripped:
        v.update(valid=False, invalid_reason="; ".join(
            ["servo stalled, run stopped"] + [r for r in v["invalid_reason"].split("; ")
                                                  if r and not r.startswith("stall")]))
    return v


def wait_servo_ready(driver, home, timeout=None, stop=None):
    """Parks the servos at home and waits until both axes arrive and are not stuck; True -- ready.

    Between repeats of an invalid run: lets the servo cool down/free itself and does not start a new
    run until the shaft follows the commands (otherwise the repeat would be spoiled in the same way).
    """
    timeout = config.SERIES_RETRY_PAUSE_S if timeout is None else timeout
    try:
        driver.park(*home)
    except Exception:  # noqa: BLE001 -- the driver may have been closed; then there is nothing to wait for
        return False
    t_end = clock.now() + timeout
    while clock.now() < t_end:
        if stop is not None and stop.is_set():
            return False
        m = driver.angles_at(clock.now())
        if m is not None and not getattr(driver, "stalled", False) and \
                max(abs(m[0] - home[0]), abs(m[1] - home[1])) <= config.HOME_TOLERANCE_DEG:
            return True
        time.sleep(0.1)
    return False


# ------------------------------------------------------------------ resuming an interrupted series
PROGRESS_FILE = "progress.jsonl"  # log of accepted runs of the series (a line per run)
COMPLETE_TOL_S = 1.0  # a run is complete if the frames cover the planned duration minus this amount, s


def record_progress(series_dir, path, r, index=None):
    """Append an accepted run to the series log (right after the series decision, before the next run).

    The log is the exact list of what has been done: summary.csv is written only at the end of the series, and after
    a power failure or a crash it does not exist.
    """
    rec = {"run": os.path.basename(path), "index": index, "attempt": r.get("attempt"),
           "invalid_reason": r.get("_invalid_reason") or "", "t": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(series_dir, PROGRESS_FILE), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def record_resume(series_dir, state):
    """A record in the series log about resuming: how much was done, how much remains, what was set aside."""
    rec = {"event": "resume", "t": time.strftime("%Y-%m-%d %H:%M:%S"), "done": len(state["done"]),
           "todo": len(state["todo"]), "aside": [new for _, new in state["aside"]]}
    with open(os.path.join(series_dir, PROGRESS_FILE), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _accepted_runs(series_dir):
    """Accepted runs of the series: {name: {"attempt", "invalid_reason"}} from the log and summary.csv.

    summary.csv -- for series recorded before the log (02.12–03.12.2026), and for the part of a series before
    the first resume. The log takes precedence.
    """
    out = {}
    summary = os.path.join(series_dir, "summary.csv")
    if os.path.isfile(summary):
        try:
            df = pd.read_csv(summary)
        except Exception:  # noqa: BLE001 -- a damaged summary: rely on the log and the folder check
            df = pd.DataFrame()
        for _, row in df.iterrows():
            valid = str(row.get("valid", True)).strip().lower() not in ("false", "0", "0.0")
            reason = "" if valid else str(row.get("invalid_reason") or "invalid")
            attempt = row.get("attempt")
            out[str(row["run"])] = {"attempt": None if pd.isna(attempt) else int(attempt), "invalid_reason": reason}
    journal = os.path.join(series_dir, PROGRESS_FILE)
    if os.path.isfile(journal):
        with open(journal, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue  # a truncated last line (failure during writing)
                if "run" not in rec:
                    continue  # a record about resuming the series (record_resume)
                out[rec["run"]] = {"attempt": rec.get("attempt"), "invalid_reason": rec.get("invalid_reason") or ""}
    return out


def run_complete(path, duration_s):
    """Whether the run was recorded to the end: runtime.json is present and the frames cover the planned duration.

    A run interrupted by "Stop", a crash or a power failure is shorter (or without runtime.json).
    A run stopped by the series due to a servo stall is also short -- but the series immediately
    renames such runs to __invalid<k> or writes them into the log.
    """
    if not os.path.isfile(os.path.join(path, "runtime.json")):
        return False
    try:
        t = pd.read_csv(os.path.join(path, "frames.csv"), usecols=["t_cap"])["t_cap"].dropna()
    except Exception:  # noqa: BLE001 -- frames.csv missing or damaged
        return False
    return len(t) > 1 and float(t.iloc[-1] - t.iloc[0]) >= float(duration_s) - COMPLETE_TOL_S


def _attempts_used(series_dir, name):
    pre = name + "__invalid"
    return sum(1 for d in os.listdir(series_dir) if d.startswith(pre) and os.path.isdir(os.path.join(series_dir, d)))


def _set_aside(path, suffix):
    k = 1
    while os.path.exists(f"{path}__{suffix}{k}"):
        k += 1
    os.replace(path, f"{path}__{suffix}{k}")
    return f"{path}__{suffix}{k}"


def resume_state(series_dir, planned, apply=True):
    """What has already been done in an interrupted series and what remains.

    planned -- [(number, parameters r, folder name)] in plan order (TestPlan/PresetPlan.runs()).
    Returns a dict:
      done  -- [(path, r with attempt and, for invalid ones, _invalid_reason)] of accepted runs;
      todo  -- [(number, r, first attempt)] of runs that must be performed (attempt = invalid attempts + 1);
      aside -- [(folder, new name)] of unfinished runs set aside as <name>__aborted<k>
               (apply=False -- only a plan of actions, nothing is renamed).
    An accepted run -- from the progress.jsonl log or summary.csv; a folder without a record, but recorded
    to the end (a failure between the run and the log entry), is checked as in the series (run_verdict): valid
    or out of repeats -- accepted, invalid -- __invalid<k> and a repeat.
    """
    accepted = _accepted_runs(series_dir)
    done, todo, aside = [], [], []
    for i, r, name in planned:
        path = os.path.join(series_dir, name)
        used = _attempts_used(series_dir, name)
        exists = os.path.isdir(path)
        if exists and name in accepted:
            info = accepted[name]
            extra = {"_invalid_reason": info["invalid_reason"]} if info["invalid_reason"] else {}
            done.append((path, dict(r, attempt=info["attempt"] or used + 1, **extra)))
            continue
        if exists and run_complete(path, r["duration_s"]):
            v = run_verdict(path)
            if v["valid"] or used >= config.SERIES_MAX_RETRIES:
                extra = {} if v["valid"] else {"_invalid_reason": v["invalid_reason"]}
                done.append((path, dict(r, attempt=used + 1, **extra)))
                continue
            if apply:
                retire_invalid(path, used + 1)
            aside.append((path, f"{name}__invalid{used + 1}"))
            todo.append((i, r, used + 2))
            continue
        if exists:
            new = _set_aside(path, "aborted") if apply else f"{path}__aborted?"
            aside.append((path, os.path.basename(new)))
        todo.append((i, r, used + 1))
    return {"done": done, "todo": todo, "aside": aside}


def valid_only(df):
    """Only valid runs (without the valid column -- all: series before 02.12.2026)."""
    if "valid" not in df:
        return df
    ok = df["valid"].map(lambda v: str(v).strip().lower() not in ("false", "0", "0.0"))
    return df[ok]


__all__ = ["SUMMARY_METRICS", "VALIDITY_COLUMNS", "summary_row", "summarize_series", "check_run",
           "retire_invalid", "StallGuard", "run_verdict", "wait_servo_ready", "valid_only", "PROGRESS_FILE",
           "record_progress", "record_resume", "run_complete", "resume_state"]
