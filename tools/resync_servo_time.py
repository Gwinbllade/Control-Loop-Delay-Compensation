"""Offline recomputation of Arduino time in recorded runs (servo.csv: t_mcu_pc, cmds.csv: t_cmd_mcu).

    python tools/resync_servo_time.py runs/<run>                 # one run
    python tools/resync_servo_time.py runs/test_<time>           # a series (all runs inside)
    python tools/resync_servo_time.py runs/test_<time> --dry-run # only show what would change
    python tools/resync_servo_time.py runs/<...> --all           # recompute valid runs too

Why. If the driver's ClockSync did not update the slope (before the fix of 02.12.2026 --
when the READY line arrived garbled at startup), t_mcu_pc lagged behind the PC time
by ~2.5 ms every second, and the metrics that take the servo angle by t_mcu_pc
(analysis/metrics.py, _servo_time) were wrong.

Method. An "A" line arrives at the PC no earlier than a constant minimum time after
micros() on the MCU (transfer of ~45 bytes over UART ≈ 3.9 ms + USB). So the lower envelope
of the offset t_pc_recv − t_mcu (the minimum in each 1 s interval of MCU time) lies on the line
a + k·t_mcu (the resonator drift is linear). The line -- least squares over the interval minima, then
t_mcu_pc = t_mcu + a + k·t_mcu − lag, where lag = the minimum latency of an A line
(--lag-ms, default 4.6 ms -- measured in runs with valid synchronization,
1.12.2026: 4.47–4.84 ms; residual of the envelope from the line ~0.1 ms).

cmds.csv: if there is a raw micros() of the echo (t_cmd_mcu_us, since 02.12.2026) -- via the same line;
otherwise the old t_cmd_mcu is converted back to micros() using the pairs (old t_mcu_pc, t_mcu)
from servo.csv (by interpolation) and then via the new line.

The originals are kept as servo.orig.csv and cmds.orig.csv (only the first time); a repeated
run computes again from the originals. Runs where the new time differs from the old one by less
than --min-change-ms are not changed (the synchronization was valid), unless --all is given.
Cached metrics (summary.json, _report of a series, summary.csv of the GUI test) must be recomputed:
analyze.py all / the viewer (it sees by itself that servo.csv is newer than summary.json).
"""

import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

WRAP_US = 1 << 32
LAG_MS = 4.6
BIN_S = 1.0


def find_run_dirs(path):
    """Folders with servo.csv: the path itself or all nested ones (series, series of series)."""
    if os.path.isfile(os.path.join(path, "servo.csv")):
        return [path]
    out = []
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith("_"))
        if "servo.csv" in files:
            out.append(root)
    return out


def unwrap_segments(t_us):
    """micros() -> monotonic µs and segment number (a new segment -- an Arduino reboot).

    Overflow: a jump back by almost 2^32 from the end of the range. Another jump back
    by more than 1 s -- a reboot: such a segment gets its own line.
    """
    t = np.asarray(t_us, dtype=np.int64)
    out = np.empty(len(t), dtype=np.float64)
    seg = np.zeros(len(t), dtype=np.int64)
    add, s = 0, 0
    for i in range(len(t)):
        if i:
            d = int(t[i]) - int(t[i - 1])
            if d < -(WRAP_US // 2):
                add += WRAP_US
            elif d < -1_000_000:
                s += 1
                add = 0
        out[i] = t[i] + add
        seg[i] = s
    return out, seg


def envelope_fit(t_s, t_recv):
    """(a, k): lower envelope t_recv − t_s ≈ a + k·t_s. Minimum offset in each BIN_S interval."""
    off = t_recv - t_s
    df = pd.DataFrame({"t": t_s, "o": off, "b": np.floor(t_s / BIN_S).astype(np.int64)})
    g = df.loc[df.groupby("b")["o"].idxmin()]
    if len(g) >= 3 and g["t"].max() - g["t"].min() > 2 * BIN_S:
        k, a = np.polyfit(g["t"].to_numpy(), g["o"].to_numpy(), 1)
        resid = g["o"].to_numpy() - (a + k * g["t"].to_numpy())
    else:  # short -- offset only
        k, a = 0.0, float(g["o"].min())
        resid = g["o"].to_numpy() - a
    return a, k, float(np.std(resid)), len(g)


def _name(path):
    try:
        return os.path.relpath(path)
    except ValueError:  # another drive on Windows
        return os.path.basename(os.path.normpath(path))


def _ms(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 1e3:.1f}"


def resync_run(run_dir, lag_s, min_change_s, dry_run, force_all):
    servo_path = os.path.join(run_dir, "servo.csv")
    servo_orig = os.path.join(run_dir, "servo.orig.csv")
    src = servo_orig if os.path.exists(servo_orig) else servo_path
    sv = pd.read_csv(src)
    name = _name(run_dir)
    if "t_mcu" not in sv or sv["t_mcu"].isna().all():
        print(f"{name}: no t_mcu (old format) -- skipped")
        return False
    sv = sv[sv["t_mcu"].notna()].copy() if sv["t_mcu"].isna().any() else sv
    t_us, seg = unwrap_segments(sv["t_mcu"].to_numpy())
    t_s = t_us * 1e-6
    recv = sv["t_pc_recv"].to_numpy(float)
    old = sv["t_mcu_pc"].to_numpy(float) if "t_mcu_pc" in sv else np.full(len(sv), np.nan)

    new = np.empty(len(sv))
    fits = {}
    for s in np.unique(seg):
        m = seg == s
        a, k, resid, n = envelope_fit(t_s[m], recv[m])
        fits[s] = (a, k, t_s[m].min(), t_s[m].max(), recv[m].min(), recv[m].max())
        new[m] = t_s[m] + a + k * t_s[m] - lag_s
        drift = -k * 1e6
        print(f"{name}: segment {s}: {m.sum()} rows, {n} intervals, MCU drift {drift:+.0f} ppm, "
              f"envelope residual {resid * 1e3:.2f} ms")

    lag_old = recv - old
    lag_new = recv - new
    change = np.nanmax(np.abs(new - old)) if np.isfinite(old).any() else np.inf
    print(f"{name}: t_pc_recv − t_mcu_pc, ms (median/min/max): "
          f"was {_ms(np.nanmedian(lag_old))}/{_ms(np.nanmin(lag_old))}/{_ms(np.nanmax(lag_old))}, "
          f"now {_ms(np.median(lag_new))}/{_ms(lag_new.min())}/{_ms(lag_new.max())}; "
          f"largest change of t_mcu_pc {_ms(change)} ms")
    if not force_all and change < min_change_s:
        print(f"{name}: the synchronization was valid (change < {min_change_s * 1e3:.1f} ms) -- not changing")
        return False

    cmds_new = _resync_cmds(run_dir, sv, t_us, seg, old, fits, lag_s, name)
    if dry_run:
        return True
    if not os.path.exists(servo_orig):
        shutil.copy2(servo_path, servo_orig)
    full = pd.read_csv(src)
    full.loc[sv.index, "t_mcu_pc"] = new
    full.to_csv(servo_path, index=False, float_format="%.6f")
    if cmds_new is not None:
        cmds_path = os.path.join(run_dir, "cmds.csv")
        cmds_orig = os.path.join(run_dir, "cmds.orig.csv")
        if not os.path.exists(cmds_orig):
            shutil.copy2(cmds_path, cmds_orig)
        cmds_new.to_csv(cmds_path, index=False, float_format="%.6f")
    print(f"{name}: written (originals -- servo.orig.csv"
          f"{', cmds.orig.csv' if cmds_new is not None else ''})")
    return True


def _segment_for(t_pc, fits):
    """Segment (Arduino reboot) whose PC time span contains t_pc."""
    best, dist = None, np.inf
    for s, (_, _, _, _, r0, r1) in fits.items():
        d = 0.0 if r0 <= t_pc <= r1 else min(abs(t_pc - r0), abs(t_pc - r1))
        if d < dist:
            best, dist = s, d
    return best


def _inverse_map(old_pc, t_s):
    """Old t_mcu_pc -> MCU time, s: interpolation within servo.csv, the least-squares line outside it."""
    ok = np.isfinite(old_pc)
    if ok.sum() < 2:
        return lambda x: np.nan
    x, y = old_pc[ok], t_s[ok]
    order = np.argsort(x)
    x, y = x[order], y[order]
    k, b = np.polyfit(x - x[0], y, 1)

    def f(v):
        if x[0] <= v <= x[-1]:
            return float(np.interp(v, x, y))
        return float(b + k * (v - x[0]))
    return f


def _resync_cmds(run_dir, sv, t_us, seg, old_pc, fits, lag_s, name):
    cmds_path = os.path.join(run_dir, "cmds.csv")
    cmds_orig = os.path.join(run_dir, "cmds.orig.csv")
    src = cmds_orig if os.path.exists(cmds_orig) else cmds_path
    if not os.path.exists(src):
        return None
    cm = pd.read_csv(src)
    if "t_cmd_mcu" not in cm or cm["t_cmd_mcu"].isna().all():
        return None
    out = cm.copy()
    has_raw = "t_cmd_mcu_us" in cm and cm["t_cmd_mcu_us"].notna().any()
    inverse = {s: _inverse_map(old_pc[seg == s], t_us[seg == s] * 1e-6) for s in fits}
    new = np.full(len(cm), np.nan)
    for i, row in cm.iterrows():
        t_ref = row["t_cmd_sent"] if np.isfinite(row.get("t_cmd_sent", np.nan)) else row["t_cmd_mcu"]
        if not np.isfinite(t_ref):
            continue
        s = _segment_for(t_ref, fits)
        a, k, t_lo, t_hi, _, _ = fits[s]
        if has_raw and np.isfinite(row["t_cmd_mcu_us"]):
            raw = float(row["t_cmd_mcu_us"])
            # Unwrapping relative to the middle of the servo.csv segment (echo within the same run).
            mid_us = 0.5 * (t_lo + t_hi) * 1e6
            raw += round((mid_us - raw) / WRAP_US) * WRAP_US
            t = raw * 1e-6
        elif np.isfinite(row["t_cmd_mcu"]):
            # Old t_cmd_mcu = to_pc(micros) of the old synchronization: back to micros()
            # using the pairs (old t_mcu_pc, t_mcu) of the same segment.
            t = inverse[s](row["t_cmd_mcu"])
        else:
            continue
        new[i] = t + a + k * t
    # micros() of the echo -- the same scale as t_mcu of the A lines, and the envelope line includes
    # the A line latency (lag) -- so, as for servo.csv, lag is subtracted.
    new -= lag_s
    ok = np.isfinite(new)
    d = new[ok] - cm["t_cmd_mcu"].to_numpy(float)[ok]
    tx_old = (cm["t_cmd_mcu"] - cm["t_cmd_sent"]).to_numpy(float)[ok] if "t_cmd_sent" in cm else None
    tx_new = new[ok] - cm["t_cmd_sent"].to_numpy(float)[ok] if "t_cmd_sent" in cm else None
    src_txt = "raw micros() echo" if has_raw else "interpolation via servo.csv"
    if tx_old is not None and len(tx_old):
        print(f"{name}: cmds.csv ({src_txt}): {ok.sum()} echo, t_cmd_mcu − t_cmd_sent, ms (median/min/max): "
              f"was {_ms(np.median(tx_old))}/{_ms(tx_old.min())}/{_ms(tx_old.max())}, "
              f"now {_ms(np.median(tx_new))}/{_ms(tx_new.min())}/{_ms(tx_new.max())}; "
              f"largest change {_ms(np.abs(d).max())} ms")
    out.loc[ok, "t_cmd_mcu"] = new[ok]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="a run or a series (folder with runs)")
    ap.add_argument("--dry-run", action="store_true", help="write nothing")
    ap.add_argument("--all", action="store_true", help="recompute runs with valid synchronization too")
    ap.add_argument("--lag-ms", type=float, default=LAG_MS,
                    help=f"minimum latency of an A line from micros() to the PC, ms (default {LAG_MS})")
    ap.add_argument("--min-change-ms", type=float, default=10.0,
                    help="do not change a run if the time would change by less (default 10 ms; valid synchronization differs by ≤ 3 ms, broken -- by tens of ms and more)")
    args = ap.parse_args(argv)
    runs = [r for p in args.paths for r in find_run_dirs(p)]
    if not runs:
        print("No runs with servo.csv found.")
        return 1
    changed = 0
    for run in runs:
        try:
            changed += bool(resync_run(run, args.lag_ms * 1e-3, args.min_change_ms * 1e-3,
                                       args.dry_run, args.all))
        except Exception as exc:  # noqa: BLE001 -- one broken run does not stop the series
            print(f"{_name(run)}: error: {exc}")
    verb = "would change" if args.dry_run else "changed"
    print(f"Runs: {len(runs)}, {verb}: {changed}. Recompute the metrics (analyze.py all / the viewer).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
