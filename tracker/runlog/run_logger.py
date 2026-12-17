"""Run folder runs/<run_id>/ and writing all of its files."""

import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime

from .. import clock, config
from .fields import FILES
from .writer import AsyncCsvWriter

ECHO_WAIT_S = 1.0  # how long to wait for a command echo before writing it without t_cmd_mcu


def git_info():
    """Commit hash and whether there are uncommitted changes (code version for config.json)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    # Без консолі (GUI через pythonw) кожен виклик git у Windows відкривав би окреме консольне вікно.
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                                  timeout=5, creationflags=flags).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = run("rev-parse", "HEAD")
    return {
        "git_commit": commit or None,
        "git_branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
        "git_dirty": bool(run("status", "--porcelain", "--untracked-files=no")) if commit else None,
    }


def config_snapshot():
    """All constants of tracker/config.py (JSON-compatible values only)."""
    snap = {}
    for name in dir(config):
        if not name.isupper():
            continue
        value = getattr(config, name)
        try:
            json.dumps(value)
        except TypeError:
            value = repr(value)
        snap[name] = value
    return snap


def make_run_id(mode, scenario=None, repeat=None):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    parts = [stamp, scenario or "live", mode]
    if repeat is not None:
        parts.append(f"r{repeat}")
    return "_".join(parts)


class RunLogger:
    """Creates runs/<run_id>/ and writes config.json, CSV files, runtime.json.

    All writing methods are non-blocking and safe to call from different threads
    (servo rows arrive from the driver thread).
    """

    enabled = True

    def __init__(self, runs_dir, run_id, run_config):
        self.run_id = run_id
        self.path = os.path.join(runs_dir, run_id)
        if os.path.exists(self.path):
            raise FileExistsError(f"Run {self.path} already exists -- set another --run-id.")
        os.makedirs(self.path)
        meta = {"run_id": run_id, "started": datetime.now().isoformat(timespec="seconds"),
                **git_info(), "python": sys.version.split()[0], "platform": platform.platform(),
                **run_config, "config": config_snapshot()}
        with open(os.path.join(self.path, "config.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)

        self._csv = AsyncCsvWriter({key: (os.path.join(self.path, f"{key}.csv"), fields)
                                    for key, fields in FILES.items()})
        self._lock = threading.Lock()
        self._pending_cmds = {}  # cmd_id -> cmds.csv row waiting for the echo
        self._early_echo = {}  # cmd_id -> (micros() echo, t_cmd_mcu) (the echo arrived before cmd())
        self._t_start = clock.now()
        self._cpu_start = time.process_time()
        self.extra_runtime = {}  # main.py adds totals here (fps, synchronization...)

    # ---- writing ----
    def frame(self, row):
        self._csv.put("frames", row)

    def servo(self, row):
        self._csv.put("servo", row)

    def truth(self, row):
        self._csv.put("truth", row)

    def event(self, type_, details="", t=None):
        self._csv.put("events", {"t": clock.now() if t is None else t, "type": type_, "details": details})

    def cmd(self, row):
        """A sent command; the row is written when the echo arrives or ECHO_WAIT_S passes."""
        with self._lock:
            echo = self._early_echo.pop(row["cmd_id"], None)
            if echo is not None:
                self._csv.put("cmds", {**row, "t_cmd_mcu": echo[1], "t_cmd_mcu_us": echo[0]})
            else:
                self._pending_cmds[row["cmd_id"]] = row
            self._expire(row["t_cmd_sent"])

    def echo(self, cmd_id, t_mcu_us, t_cmd_mcu):
        """Driver listener echo_listener: command cmd_id reached the MCU."""
        with self._lock:
            row = self._pending_cmds.pop(cmd_id, None)
            if row is not None:
                self._csv.put("cmds", {**row, "t_cmd_mcu": t_cmd_mcu, "t_cmd_mcu_us": t_mcu_us})
            else:
                self._early_echo[cmd_id] = (t_mcu_us, t_cmd_mcu)
                if len(self._early_echo) > 100:  # echoes of commands that are not in the log (park)
                    self._early_echo.pop(next(iter(self._early_echo)))

    def _expire(self, now):
        if now is None:
            return
        for cmd_id in [k for k, r in self._pending_cmds.items()
                       if r["t_cmd_sent"] is not None and now - r["t_cmd_sent"] > ECHO_WAIT_S]:
            self._csv.put("cmds", self._pending_cmds.pop(cmd_id))

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        with self._lock:
            for row in self._pending_cmds.values():
                self._csv.put("cmds", row)
            self._pending_cmds.clear()
        duration = clock.now() - self._t_start
        cpu = time.process_time() - self._cpu_start
        self._csv.close()
        runtime = {"duration_s": duration, "cpu_process_s": cpu,
                   "cpu_load": cpu / duration if duration > 0 else None,
                   "cpu_count": os.cpu_count(), "rows": dict(self._csv.counts), **self.extra_runtime}
        with open(os.path.join(self.path, "runtime.json"), "w", encoding="utf-8") as fh:
            json.dump(runtime, fh, ensure_ascii=False, indent=2)


class NullLogger:
    """Logging disabled (--no-log): the same methods, nothing is written."""

    enabled = False
    run_id = None
    path = None

    def __init__(self):
        self.extra_runtime = {}

    def frame(self, row): pass
    def servo(self, row): pass
    def truth(self, row): pass
    def event(self, type_, details="", t=None): pass
    def cmd(self, row): pass
    def echo(self, cmd_id, t_mcu_us, t_cmd_mcu): pass
    def close(self): pass
