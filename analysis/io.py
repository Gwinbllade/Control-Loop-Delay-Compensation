"""Reading the files of a run runs/<run_id>/."""

import json
import os
from dataclasses import dataclass, field

import pandas as pd

from tracker.runlog.fields import FILES


@dataclass
class Run:
    path: str
    config: dict
    runtime: dict
    frames: pd.DataFrame
    servo: pd.DataFrame
    truth: pd.DataFrame
    events: pd.DataFrame
    cmds: pd.DataFrame
    extra: dict = field(default_factory=dict)  # flash.csv, steps.csv etc.

    @property
    def run_id(self):
        return self.config.get("run_id") or os.path.basename(self.path)

    def cfg(self, name, default=None):
        """Constant from tracker/config.py at the time of the run (snapshot in config.json)."""
        return self.config.get("config", {}).get(name, default)

    @property
    def is_identify(self):
        return "identify" in self.config


def _read_json(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _read_csv(path, columns=None):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return pd.read_csv(path)
    return pd.DataFrame(columns=columns or [])


def load_run(path):
    tables = {key: _read_csv(os.path.join(path, f"{key}.csv"), cols) for key, cols in FILES.items()}
    extra = {}
    for name in ("flash", "steps"):
        p = os.path.join(path, f"{name}.csv")
        if os.path.exists(p):
            extra[name] = _read_csv(p)
    return Run(path=path, config=_read_json(os.path.join(path, "config.json")),
               runtime=_read_json(os.path.join(path, "runtime.json")), extra=extra, **tables)


def find_runs(runs_dir):
    """All run folders (with config.json) in runs_dir, except service ones (_report etc.)."""
    out = []
    for name in sorted(os.listdir(runs_dir)):
        p = os.path.join(runs_dir, name)
        if not name.startswith("_") and os.path.isfile(os.path.join(p, "config.json")):
            out.append(p)
    return out
