"""GUI test mode: a series of runs on synthetic scenes with varied parameters.

The user sets the plan in a modal window (TestDialog): scenarios, predictors and horizons
prediction, target speeds, speed change during the motion (SimParams.speed_var), distances and
heights of the trajectory, virtual camera delays, duration and number of repeats. The plan --
the Cartesian product of all lists (TestPlan.runs; reactive predictors have no horizon and
run once for the remaining combinations). SeriesWorker runs it in a background thread: each run is a separate
build_pipeline with simulation and real servos (port from the panel; the driver is opened
once for the whole series, because opening the port reboots the Arduino), recorded into
runs/test_<time>/<number>_<parameters>/. The overview scene and the camera frame in the main window
show the current run, the status line shows the progress; "Stop" interrupts the series.
After each run -- a validity check (analysis/validity.py): a servo stall stops
the run at once (StallGuard), a spoiled run is repeated up to SERIES_MAX_RETRIES times (attempts --
<name>__invalid<k>). After the series -- metrics of each run (analysis.metrics.run_metrics), the summary
summary.csv (analysis/series.py) and the results window (ResultsDialog) grouped by any
parameter; averages -- only over valid runs.
The series can also be opened in the viewer: python viewer.py runs/test_<time>.
"""

import itertools
import json
import os
import subprocess
import sys
import traceback
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from html import escape
from typing import List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMenu, QMessageBox, QPushButton, QSpinBox,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout)

from analysis.series import (SUMMARY_METRICS, StallGuard, record_progress, record_resume, resume_state,
                             retire_invalid, run_verdict, summarize_series, valid_only, wait_servo_ready)
from tracker import config
from tracker.prediction import PREDICTORS
from tracker.runlog import finish_run_logging, run_config, start_run_logging
from tracker.sim import settings
from tracker.sim.latency import PROFILE_NAMES, PROFILES
from tracker.sim.trajectory import MAX_SPEED_VAR

# Summary columns: run_metrics key -> (label, format, "higher is better") -- analysis/series.py.
METRICS = SUMMARY_METRICS
# Plan parameters by which one can group: row key -> label
FACTORS = [("block", "Block"), ("predictor", "Predictor"), ("scenario", "Scenario"), ("speed", "Speed, m/s"),
           ("speed_var", "Speed change ±, %"), ("distance", "Distance, m"), ("height", "Height, m"),
           ("horizon_ms", "Horizon, ms"), ("latency_ms", "Camera delay, ms"),
           ("latency_profile", "Delay profile"), ("assumed_delay_ms", "Controller assumes, ms")]
# The controller and the predictors assume the camera delay equals CAMERA_DELAY_S of the simulation (config.py), whatever
# the true delay of the virtual camera is -- this checks robustness to its wrong estimate.
ASSUMED_DELAY_MS = int(round(settings.DEFAULT_LATENCY_S * 1000))
SETUP_S = 4.0  # estimated time for assembling the pipeline and returning home between runs, s
CALIBRATION_S = 20.0  # potentiometer calibration at the start of the series (K), s


@dataclass
class TestPlan:
    """Series plan: all combinations of the lists (Cartesian product) × repeats."""

    scenarios: List[str] = field(default_factory=lambda: ["complex"])
    predictors: List[str] = field(default_factory=lambda: ["ema", "pred_ang_kalman", "taimm"])
    speeds: List[float] = field(default_factory=lambda: [settings.DEFAULT_SPEED_M_S])
    # Speed change during the motion, % (SimParams.speed_var = % / 100): 0 -- constant pace.
    speed_vars: List[int] = field(default_factory=lambda: [0])
    distances: List[float] = field(default_factory=lambda: [settings.DEFAULT_DISTANCE_M])
    heights: List[float] = field(default_factory=lambda: [settings.DEFAULT_HEIGHT_M])
    # Prediction horizons, ms (FrameContext.horizon_s); reactive predictors do not use them.
    horizons_ms: List[int] = field(default_factory=lambda: [250])
    # True delay of the virtual camera, ms (SimParams.latency_s); the controller assumes ASSUMED_DELAY_MS.
    latencies_ms: List[int] = field(default_factory=lambda: [ASSUMED_DELAY_MS])
    duration_s: float = 30.0
    repeats: int = 1
    # Camera delay profiles (tracker/sim/latency.py): "const" -- constant (latencies_ms), "drift", "steps",
    # "real" -- varies within settings.DYN_LATENCY_MIN_S..MAX_S around latencies_ms (the center).
    latency_profiles: List[str] = field(default_factory=lambda: ["const"])
    # The delay the controller and predictors assume (CAMERA_DELAY_S), ms; None -- the simulation's ASSUMED_DELAY_MS.
    # TA-IMM-FF takes it as the initial estimate and then estimates the delay itself.
    assumed_delay_ms: Optional[int] = None

    def runs(self):
        """List of runs: a dict with the parameters of each (in execution order).

        A reactive predictor (mode == "reactive") has no horizon: with several horizons it
        runs once (horizon_ms = None, shown as "—" in tables) with the first horizon of the list.
        """
        out = []
        for rep, sc, pr, v, sv, d, h, hz, lat, lp in itertools.product(
                range(1, self.repeats + 1), self.scenarios, self.predictors, self.speeds, self.speed_vars,
                self.distances, self.heights, self.horizons_ms, self.latencies_ms, self.latency_profiles):
            if is_reactive(pr) and len(self.horizons_ms) > 1:
                if hz != self.horizons_ms[0]:
                    continue
                hz = None
            out.append({"scenario": sc, "predictor": pr, "speed": v, "speed_var": sv, "distance": d,
                        "height": h, "horizon_ms": hz, "latency_ms": lat, "repeat": rep,
                        # the horizon the run uses (for a reactive one -- the first in the list, it has no effect)
                        "horizon_s": (self.horizons_ms[0] if hz is None else hz) / 1000.0,
                        "duration_s": self.duration_s, "latency_profile": lp,
                        "assumed_delay_ms": self.assumed_delay_ms})
        return out

    def estimate_s(self):
        return len(self.runs()) * (self.duration_s + SETUP_S) + CALIBRATION_S


@dataclass
class PlanBlock:
    """Preset block: a separate plan (TestPlan) with a goal; the block's runs have the column block = key."""

    key: str
    title: str
    goal: str
    plan: TestPlan


@dataclass
class PresetPlan:
    """Preset: several blocks run one after another in one series (runs/test_<time>/).

    Each block changes one factor relative to the base point (speed, maneuver, distance, delay,
    horizon…), so its effect can be attributed to exactly that factor. docs/FRONT_EXPERIMENTS.md, section 7.
    """

    name: str
    blocks: List[PlanBlock]

    def runs(self):
        return [dict(r, block=b.key) for b in self.blocks for r in b.plan.runs()]

    def estimate_s(self):
        return sum(b.plan.estimate_s() - CALIBRATION_S for b in self.blocks) + CALIBRATION_S

    def union_plan(self):
        """TestPlan with all values that occur in the blocks (to show in the window fields).

        This is NOT a series plan: the Cartesian product of these lists would give far more runs than the blocks,
        in each of which only one factor changes. Duration and repeats -- the most frequent among the blocks.
        """
        def merged(attr, ordered=None):
            vals = []
            for b in self.blocks:
                for v in getattr(b.plan, attr):
                    if v not in vals:
                        vals.append(v)
            if ordered is not None:
                return [k for k in ordered if k in vals] + [v for v in vals if v not in ordered]
            return sorted(vals)

        def most_common(attr):
            vals = [getattr(b.plan, attr) for b in self.blocks]
            return max(vals, key=vals.count)

        return TestPlan(scenarios=merged("scenarios", list(settings.SCENARIOS)),
                        predictors=merged("predictors", ALL_PREDICTORS),
                        speeds=merged("speeds"), speed_vars=merged("speed_vars"), distances=merged("distances"),
                        heights=merged("heights"), horizons_ms=merged("horizons_ms"),
                        latencies_ms=merged("latencies_ms"), duration_s=most_common("duration_s"),
                        repeats=most_common("repeats"),
                        latency_profiles=merged("latency_profiles", list(PROFILES)),
                        assumed_delay_ms=most_common("assumed_delay_ms"))


DEFAULT_DURATION_S = 30.0  # default duration of one run in presets, s
ALL_PREDICTORS = ["ema", "pred_img_ema", "pred_img_ab", "pred_img_kalman", "pred_ang_ema", "pred_ang_ab",
                  "pred_ang_kalman", "taimm"]
PREDICTIVE = [p for p in ALL_PREDICTORS if p not in ("ema", "taimm")]  # those for which the horizon is a parameter


def _block(key, title, goal, **kw):
    """Block relative to the base point: complex_front, 4 m/s, 12 m, H 3 m, no speed change,
    horizon 250 ms, camera delay = ASSUMED_DELAY_MS, 30 s, 3 repeats, all 8 predictors.

    30 s by default (user decision 02.12.2026, was 60 s); the first ~6 s -- the initial transient
    (docs/FRONT_EXPERIMENTS.md). Separate durations -- only where the block makes no sense without them:
    D (C1 goes through all ω steps in only 54 s) and I (long-term stability)."""
    base = dict(scenarios=["complex_front"], predictors=list(ALL_PREDICTORS), speeds=[4.0], speed_vars=[0],
                distances=[12.0], heights=[3.0], horizons_ms=[250], latencies_ms=[ASSUMED_DELAY_MS],
                duration_s=DEFAULT_DURATION_S, repeats=3)
    base.update(kw)
    return PlanBlock(key, title, goal, TestPlan(**base))


def preset_blocks():
    """Blocks A–I of the full predictor evaluation (docs/FRONT_EXPERIMENTS.md, section 7)."""
    return [
        _block("A", "A. Main: speed", "main comparison with statistics (6 repeats -- paired Wilcoxon "
               "may give p < 0.05)", speeds=[2.0, 4.0, 6.0], repeats=6),
        _block("B", "B. Whole sphere", "zenith and the camera \"upside down\" behind", scenarios=["complex"],
               speeds=[2.0, 6.0]),
        _block("C", "C. Maneuvers", "C2 smooth motion, C3 abrupt turns, C4 stops (overshoot), "
               "C5 target disappearance", scenarios=["C2", "C3", "C4", "C5"]),
        _block("D", "D. Limit ω (C1)", "ω_max -- up to which angular speed the target is not lost",
               scenarios=["C1"], duration_s=60.0),
        _block("E", "E. Acceleration and braking", "speed maneuver", speed_vars=[0, 50, 90]),
        _block("F", "F. Distance", "angular speed and target size", distances=[8.0, 12.0, 16.0]),
        _block("G", "G. Delay estimate error", "true camera delay larger than the one the controller knows",
               latencies_ms=[ASSUMED_DELAY_MS, 100, 200]),
        _block("H", "H. Prediction horizon", "optimal horizon of each method", predictors=list(PREDICTIVE),
               horizons_ms=[0, 125, 250, 375]),
        _block("I", "I. Long-term stability", "drift and error accumulation over 10 min", speed_vars=[50],
               duration_s=600.0, repeats=1),
    ]


# Methods that predict in absolute angles (pred_img_* and the reactive ema -- no).
ANGLE_PREDICTORS = ["pred_ang_ema", "pred_ang_ab", "pred_ang_kalman", "taimm"]
# Center of the dynamic delay, ms: the midpoint of settings.DYN_LATENCY_MIN_S..MAX_S (130–240 ms, as in the real
# camera); the controller and predictors assume the same -- like REAL_CAMERA_DELAY_S on the real rig.
DYN_CENTER_MS = int(round((settings.DYN_LATENCY_MIN_S + settings.DYN_LATENCY_MAX_S) / 2 * 1000))


def dynamic_delay_block():
    """Block J: dynamic camera delay, angle methods only (user decision 03.12.2026).

    The delay of each frame varies within 130–240 ms per the profile (tracker/sim/latency.py); the controller and
    pred_ang_* assume it constant at DYN_CENTER_MS; TA-IMM-FF starts from it and estimates the delay online.
    const -- control: the delay is constant and known exactly. 60 s -- so that several delay changes occur
    and the initial transient passes; 6 repeats -- paired Wilcoxon.
    """
    return _block("J", "J. Dynamic camera delay",
                  "frame delay varies within 130–240 ms (drift, jumps, as in a real camera); "
                  "the controller assumes it constant", predictors=list(ANGLE_PREDICTORS),
                  latencies_ms=[DYN_CENTER_MS], latency_profiles=list(PROFILES), assumed_delay_ms=DYN_CENTER_MS,
                  duration_s=60.0, repeats=6)


def presets():
    """Presets of the "Preset" button of the test window: (name, TestPlan or PresetPlan). The first one is the default."""
    blocks = preset_blocks()
    core = [b for b in blocks if b.key in ("A", "C", "D")]
    return [
        ("Full predictor evaluation (blocks A–I)", PresetPlan("Full predictor evaluation", blocks)),
        ("Core: A + C + D", PresetPlan("Core predictor evaluation", core)),
        ("Dynamic camera delay (angle methods, block J)",
         PresetPlan("Dynamic camera delay", [dynamic_delay_block()])),
        ("Smoke: rig check (8 predictors × 15 s)",
         TestPlan(scenarios=["complex_front"], predictors=list(ALL_PREDICTORS), speeds=[4.0], distances=[12.0],
                  duration_s=15.0, repeats=1)),
    ] + [(f"Block {b.title}", b.plan) for b in blocks]


def is_reactive(predictor):
    return PREDICTORS.meta(predictor).get("mode", "reactive") == "reactive"


def run_name(i, r):
    """Run folder name; the horizon (_h, ms) and camera delay (_lat, ms) -- if they are in r."""
    extra = ""
    if "horizon_ms" in r:
        extra += "_h" + ("na" if r["horizon_ms"] is None else f"{r['horizon_ms']}")
    if "latency_ms" in r:
        extra += f"_lat{r['latency_ms']}"
    # New factors -- only when they differ from the typical values (old series names do not change: resume).
    if r.get("latency_profile", "const") != "const":
        extra += f"_lp{r['latency_profile']}"
    if r.get("assumed_delay_ms") is not None:
        extra += f"_ad{r['assumed_delay_ms']}"
    return (f"{i:03d}_{r['scenario']}_{r['predictor']}_v{r['speed']:g}_sv{r['speed_var']}"
            f"_L{r['distance']:g}_H{r['height']:g}{extra}_r{r['repeat']}")


def load_plan(series_dir):
    """Series plan from its plan.json (TestPlan or PresetPlan) -- the one the series was started with.

    ValueError if this is not a series of the test window (e.g. tools/run_series.py writes another plan.json).
    """
    path = os.path.join(series_dir, "plan.json")
    if not os.path.isfile(path):
        raise ValueError("the folder has no plan.json -- this is not a test series")
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    plan_keys = {f for f in TestPlan.__dataclass_fields__}
    try:
        if "blocks" in d:
            return PresetPlan(d["name"], [PlanBlock(b["key"], b["title"], b["goal"],
                                                    TestPlan(**{k: v for k, v in b["plan"].items() if k in plan_keys}))
                                          for b in d["blocks"]])
        if "tool" in d or not set(d) <= plan_keys:
            raise ValueError("plan.json is not from the test window (e.g. tools/run_series.py) -- resume is not supported")
        return TestPlan(**d)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"could not read plan.json: {exc}")


def planned_runs(plan):
    """[(number, parameters, folder name)] in execution order -- as SeriesWorker names them."""
    return [(i, r, run_name(i, r)) for i, r in enumerate(plan.runs(), 1)]


def resume_base_sim(series_dir, fallback):
    """SimParams the series was started with (resolution, field of view, fps, target size) -- from config.json
    of the first run; speed, distance, height, speed change and delay are set by each run."""
    from tracker.sim import SimParams
    for name in sorted(os.listdir(series_dir)):
        cfg = os.path.join(series_dir, name, "config.json")
        if os.path.isfile(cfg):
            try:
                with open(cfg, encoding="utf-8") as fh:
                    sim = json.load(fh).get("sim")
                if sim:
                    return SimParams(**{k: v for k, v in sim.items() if k in SimParams.__dataclass_fields__})
            except (ValueError, TypeError, OSError):
                continue
    return fallback


def resume_summary(series_dir):
    """(plan, resume_state without changes on disk) -- for the resume confirmation window."""
    plan = load_plan(series_dir)
    return plan, resume_state(series_dir, planned_runs(plan), apply=False)


def unfinished_series(runs_dir="runs", limit=10):
    """Unfinished test series in runs_dir, newest first: [(folder, plan, done, total)].

    A quick estimate from the journal and summary.csv (without checking folders): the exact state -- resume_summary.
    """
    from analysis.series import _accepted_runs
    out = []
    if not os.path.isdir(runs_dir):
        return out
    for name in sorted(os.listdir(runs_dir), reverse=True):
        path = os.path.join(runs_dir, name)
        if not name.startswith("test_") or not os.path.isfile(os.path.join(path, "plan.json")):
            continue
        try:
            plan = load_plan(path)
        except (ValueError, OSError):
            continue
        names = [n for _, _, n in planned_runs(plan)]
        acc = _accepted_runs(path)
        # accepted or at least written (the last may be incomplete -- resume_summary counts exactly)
        n_done = sum(1 for n in names if n in acc or os.path.isdir(os.path.join(path, n)))
        if n_done < len(names):
            out.append((path, plan, n_done, len(names)))
        if len(out) >= limit:
            break
    return out


def _parse_list(text, cast, lo, hi):
    """'0, 2, 4' -> [0, 2, 4]; ValueError with an explanation if something is wrong."""
    items = [t for t in text.replace(";", ",").split(",") if t.strip()]
    if not items:
        raise ValueError("empty list")
    out = []
    for t in items:
        v = cast(t.strip().replace(" ", ""))
        if not lo <= v <= hi:
            raise ValueError(f"{v} is out of the range {lo}…{hi}")
        if v not in out:
            out.append(v)
    return out


# ------------------------------------------------------------------ modal plan window
class TestDialog(QDialog):
    """Test series settings (modal). result_plan() -- TestPlan after "Run"."""

    def __init__(self, parent, plan, scenario_names, port_text, hidden_predictors=()):
        super().__init__(parent)
        preset = plan if isinstance(plan, PresetPlan) else None
        if preset is not None:
            plan = TestPlan()
        self.setWindowTitle("Test mode: a series of runs on synthetic scenes")
        self.setModal(True)
        self.setMinimumWidth(820)  # lists of scenarios and predictors -- without clipping the names
        self._names = scenario_names
        self._port = port_text
        v = QVBoxLayout(self)
        intro = QLabel("Each combination of the selected values -- a separate run in a virtual scene with "
                       "real servos. Runs are recorded in runs/test_<time>/, after the series -- a summary "
                       "of metrics grouped by any parameter.")
        intro.setWordWrap(True)
        v.addWidget(intro)

        # Presets: the default -- "Full predictor evaluation" (blocks A–I one after another in one series)
        row = QHBoxLayout()
        self.bt_preset = QPushButton("Preset ▾")
        self.bt_preset.setToolTip("Ready-made plans. The default -- \"Full predictor evaluation\": blocks A–I one after another in one "
                                  "series (each changes one factor).\nA separate block or the smoke check fill "
                                  "the fields that can be changed. Description -- docs/FRONT_EXPERIMENTS.md, section 7.")
        menu = QMenu(self.bt_preset)
        for k, (title, pl) in enumerate(presets()):
            mins = pl.estimate_s() / 60
            act = menu.addAction(f"{title} · {len(pl.runs())} runs · ≈ "
                                 + (f"{mins / 60:.1f} h" if mins >= 90 else f"{mins:.0f} min"))
            if k == 0:
                f = act.font()
                f.setBold(True)
                act.setFont(f)
            act.triggered.connect(lambda _=False, pl=pl: self.apply_preset(pl))
            if k == 3:
                menu.addSeparator()
        self.bt_preset.setMenu(menu)
        row.addWidget(self.bt_preset)
        self.lb_preset = QLabel()
        self.lb_preset.setWordWrap(True)
        row.addWidget(self.lb_preset, 1)
        self.bt_manual = QPushButton("Edit manually")
        self.bt_manual.setToolTip("Leave the blocks preset and set the plan with the fields below "
                                  "(the fields are filled with the base block A).")
        self.bt_manual.clicked.connect(lambda: self.apply_preset(None))
        row.addWidget(self.bt_manual)
        # Resume an interrupted series (Stop, failure, power loss) from where it stopped -- in the same folder.
        self.bt_resume = QPushButton("⟲ Resume series ▾")
        self.bt_resume.setToolTip(
            "Resume an interrupted series from where it stopped (in the same folder runs/test_<time>/).\n"
            "Completed runs are taken from the series journal (progress.jsonl) or summary.csv and are not repeated; "
            "an incomplete run\nis set aside as <name>__aborted<k> and run again. The plan -- from the series plan.json "
            "the resolution and field of view -- from its runs;\nthe port, radar search -- from the main panel. "
            "At the start -- servo calibration. At the end summary.csv -- for the whole series.")
        self._resume_menu = QMenu(self.bt_resume)
        self._resume_menu.aboutToShow.connect(self._fill_resume_menu)
        self.bt_resume.setMenu(self._resume_menu)
        row.addWidget(self.bt_resume)
        self._resume_dir = None
        v.addLayout(row)

        grid = QGridLayout()
        self._groups = []  # field groups (disabled while a blocks preset is selected)
        v.addLayout(grid)

        # Scenarios
        g = QGroupBox("Scenarios (target trajectories)")
        gl = QVBoxLayout(g)
        self.ls_scen = self._check_list([(k, scenario_names.get(k, k)) for k in settings.SCENARIOS],
                                        plan.scenarios)
        gl.addWidget(self.ls_scen)
        grid.addWidget(g, 0, 0)
        self._groups.append(g)

        # Predictors
        g = QGroupBox("Predictors (delay compensation methods)")
        gl = QVBoxLayout(g)
        names = [n for n in PREDICTORS.names() if n not in hidden_predictors]
        self.ls_pred = self._check_list([(n, PREDICTORS.meta(n)["title"]) for n in names],
                                        plan.predictors, tips={n: PREDICTORS.meta(n).get("tip", "")
                                                               for n in names})
        gl.addWidget(self.ls_pred)
        f = QFormLayout()
        self.ed_horizon = QLineEdit(", ".join(str(x) for x in plan.horizons_ms))
        self.ed_horizon.setToolTip(
            "Prediction horizons, ms separated by commas (0–1000), e.g. \"0, 125, 250, 375\" -- a search for the optimal horizon.\n"
            "A reactive predictor (without prediction) has no horizon and runs once; TA-IMM-FF "
            "leads by its own adaptive horizon, and this one affects only the prediction error.")
        f.addRow("Horizons, ms", self.ed_horizon)
        gl.addLayout(f)
        grid.addWidget(g, 0, 1)
        self._groups.append(g)

        # Trajectory
        g = QGroupBox("Target motion and trajectory")
        f = QFormLayout(g)
        self.ed_speed = QLineEdit(", ".join(f"{x:g}" for x in plan.speeds))
        self.ed_speed.setToolTip("Mean linear target speed, m/s, separated by commas (0.2–30). C1 does not use it.")
        f.addRow("Speed, m/s", self.ed_speed)
        max_var = int(round(MAX_SPEED_VAR * 100))
        self.ed_speed_var = QLineEdit(", ".join(str(x) for x in plan.speed_vars))
        self.ed_speed_var.setToolTip(
            f"Target speed change during the motion, % separated by commas (0–{max_var}), e.g. \"0, 50, 90\".\n"
            "Every 1.5–4 s the target smoothly accelerates or brakes to a new speed from the range "
            "\"speed × (1 ± N %)\"; the path shape is the same, the mean speed ≈ the set one.\n"
            "The schedule is the same in all runs -- predictors are compared on the same motion. "
            "0 -- constant pace. C1 does not use it.")
        f.addRow("Speed change ±, %", self.ed_speed_var)
        self.ed_dist = QLineEdit(", ".join(f"{x:g}" for x in plan.distances))
        self.ed_dist.setToolTip("Mean distance from the rig to the target, m, separated by commas (1–100).")
        f.addRow("Distance, m", self.ed_dist)
        self.ed_height = QLineEdit(", ".join(f"{x:g}" for x in plan.heights))
        self.ed_height.setToolTip("Height of the trajectory center above the ground, m, separated by commas (2.5–50; the camera at 1.2 m "
                                  "and below the horizon does not go down).")
        f.addRow("Height, m", self.ed_height)
        self.ed_latency = QLineEdit(", ".join(str(x) for x in plan.latencies_ms))
        self.ed_latency.setToolTip(
            "True delay of the virtual camera, ms separated by commas (0–500): the frame shows the scene as it "
            f"was that many ms ago.\nThe controller and predictors assume the delay equal to {ASSUMED_DELAY_MS} ms "
            "(CAMERA_DELAY_S of the simulation), so other values check the robustness of methods to a wrong delay estimate "
            "delay\n(e.g. \"50, 100, 200\"; TA-IMM-FF estimates the delay itself). The \"Camera latency\" field "
            "of the main panel has no effect in test mode.")
        f.addRow("Camera delay, ms", self.ed_latency)
        lo_ms = int(round(settings.DYN_LATENCY_MIN_S * 1000))
        hi_ms = int(round(settings.DYN_LATENCY_MAX_S * 1000))
        self.ed_lprof = QLineEdit(", ".join(plan.latency_profiles))
        self.ed_lprof.setToolTip(
            "How the camera delay changes during a run, separated by commas (tracker/sim/latency.py):\n"
            + "\n".join(f"  {k} -- {v}" for k, v in PROFILE_NAMES.items())
            + f"\nDynamic profiles -- within {lo_ms}–{hi_ms} ms around \"Camera delay\" (the center); the schedule "
            "is the same in all runs.\nDrift -- sinusoids 17/41 s; jumps -- every 8–15 s by at least 45 % "
            "of the range; real -- jumps + drift + jitter ±12 ms.")
        f.addRow("Delay profiles", self.ed_lprof)
        self.ed_assumed = QLineEdit("" if plan.assumed_delay_ms is None else str(plan.assumed_delay_ms))
        self.ed_assumed.setPlaceholderText(f"{ASSUMED_DELAY_MS} (as in the simulation)")
        self.ed_assumed.setToolTip(
            "The camera delay the controller and predictors assume (CAMERA_DELAY_S), ms; empty -- "
            f"{ASSUMED_DELAY_MS} ms of the simulation.\nOn a real camera this is REAL_CAMERA_DELAY_S. TA-IMM-FF takes it as "
            "the initial estimate and then estimates the delay itself.")
        f.addRow("Controller assumes delay, ms", self.ed_assumed)
        grid.addWidget(g, 1, 0, 1, 2)
        self._groups.append(g)

        # Run
        g = QGroupBox("Run")
        f = QFormLayout(g)
        self.sp_dur = QSpinBox()
        self.sp_dur.setRange(5, 600)
        self.sp_dur.setSuffix(" s")
        self.sp_dur.setValue(int(plan.duration_s))
        self.sp_dur.setToolTip(f"Default {DEFAULT_DURATION_S:g} s; the first ~6 s of the run -- the initial "
                               "transient.")
        f.addRow("Duration of one run", self.sp_dur)
        self.sp_rep = QSpinBox()
        self.sp_rep.setRange(1, 20)
        self.sp_rep.setValue(plan.repeats)
        self.sp_rep.setToolTip("How many times to repeat each combination (for statistics, paired comparisons by repeat).")
        f.addRow("Repeats", self.sp_rep)
        grid.addWidget(g, 2, 0, 1, 2)
        self._groups.append(g)

        self.lb_info = QLabel()
        self.lb_info.setWordWrap(True)
        v.addWidget(self.lb_info)
        self.buttons = QDialogButtonBox()
        self.bt_run = self.buttons.addButton("▶  Run series", QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        v.addWidget(self.buttons)

        for w in (self.ed_speed, self.ed_speed_var, self.ed_dist, self.ed_height, self.ed_horizon,
                  self.ed_latency, self.ed_lprof, self.ed_assumed):
            w.textChanged.connect(self._update)
        for w in (self.sp_dur, self.sp_rep):
            w.valueChanged.connect(self._update)
        for w in (self.ls_scen, self.ls_pred):
            w.itemChanged.connect(self._update)
        self._plan = None
        self._preset = None
        if preset is not None:
            self.apply_preset(preset)
        else:
            self.apply_preset(None)

    def apply_preset(self, pl):
        """TestPlan -- fill the fields; PresetPlan -- a series of blocks: the fields are filled with all values
        of the blocks and disabled; None -- a manual plan (after a blocks preset -- from the base block A)."""
        prev = self._preset
        self._preset = None  # so that _update does not count the old preset while filling
        if isinstance(pl, TestPlan):
            self._fill_fields(pl)
            pl = None
        elif isinstance(pl, PresetPlan):
            self._fill_fields(pl.union_plan())
        elif isinstance(prev, PresetPlan) and prev.blocks:
            # "Edit manually": a union of the blocks as a plan would give a Cartesian product of thousands of runs,
            # so the fields become the base block (A), from which all blocks deviate by one factor.
            self._fill_fields(prev.blocks[0].plan)
        self._preset = pl
        for g in self._groups:
            g.setEnabled(pl is None)
        self.bt_manual.setVisible(pl is not None)
        if pl is None:
            self.lb_preset.setText("The plan is set by the fields below (or choose a preset).")
        else:
            lines = [f"<b>{escape(pl.name)}</b> -- blocks one after another in one series (the \"Block\" column in the results). "
                     "The fields below show all values that occur in the blocks; each block changes only one "
                     "factor relative to the base (A):"]
            for b in pl.blocks:
                lines.append(escape(f"{b.title}: {len(b.plan.runs())} runs of {b.plan.duration_s:g} s each -- {b.goal}"))
            self.lb_preset.setText("<br>".join(lines))
        self._update()

    def _fill_fields(self, plan):
        for lw, keys in ((self.ls_scen, plan.scenarios), (self.ls_pred, plan.predictors)):
            for i in range(lw.count()):
                it = lw.item(i)
                it.setCheckState(Qt.CheckState.Checked if it.data(Qt.ItemDataRole.UserRole) in keys
                                 else Qt.CheckState.Unchecked)
        self.ed_speed.setText(", ".join(f"{x:g}" for x in plan.speeds))
        self.ed_speed_var.setText(", ".join(str(x) for x in plan.speed_vars))
        self.ed_dist.setText(", ".join(f"{x:g}" for x in plan.distances))
        self.ed_height.setText(", ".join(f"{x:g}" for x in plan.heights))
        self.ed_horizon.setText(", ".join(str(x) for x in plan.horizons_ms))
        self.ed_latency.setText(", ".join(str(x) for x in plan.latencies_ms))
        self.ed_lprof.setText(", ".join(plan.latency_profiles))
        self.ed_assumed.setText("" if plan.assumed_delay_ms is None else str(plan.assumed_delay_ms))
        self.sp_dur.setValue(int(plan.duration_s))
        self.sp_rep.setValue(plan.repeats)

    @staticmethod
    def _check_list(items, checked, tips=None):
        lw = QListWidget()
        lw.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        for key, text in items:
            it = QListWidgetItem(text)
            it.setData(Qt.ItemDataRole.UserRole, key)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if key in checked else Qt.CheckState.Unchecked)
            if tips and tips.get(key):
                it.setToolTip(tips[key])
            lw.addItem(it)
        lw.setMinimumHeight(150)
        return lw

    @staticmethod
    def _checked(lw):
        return [lw.item(i).data(Qt.ItemDataRole.UserRole) for i in range(lw.count())
                if lw.item(i).checkState() == Qt.CheckState.Checked]

    def _build(self):
        """TestPlan from the fields or ValueError with an explanation."""
        scen, pred = self._checked(self.ls_scen), self._checked(self.ls_pred)
        if not scen:
            raise ValueError("choose at least one scenario")
        if not pred:
            raise ValueError("choose at least one predictor")
        out = {}
        for key, name, ed, lo, hi in (("speed_vars", "speed change", self.ed_speed_var, 0,
                                       int(round(MAX_SPEED_VAR * 100))),
                                      ("horizons_ms", "horizons", self.ed_horizon, 0, 1000),
                                      ("latencies_ms", "camera delay", self.ed_latency, 0, 500)):
            try:
                out[key] = _parse_list(ed.text(), int, lo, hi)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}")
        for key, name, ed, lo, hi in (("speeds", "speed", self.ed_speed, 0.2, 30.0),
                                      ("distances", "distance", self.ed_dist, 1.0, 100.0),
                                      ("heights", "height", self.ed_height, 2.5, 50.0)):
            try:
                out[key] = _parse_list(ed.text(), float, lo, hi)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}")
        profiles = [t.strip() for t in self.ed_lprof.text().replace(";", ",").split(",") if t.strip()]
        bad = [x for x in profiles if x not in PROFILES]
        if not profiles or bad:
            raise ValueError(f"delay profiles: {', '.join(bad) or 'empty'} -- allowed {', '.join(PROFILES)}")
        out["latency_profiles"] = list(dict.fromkeys(profiles))
        if self.ed_assumed.text().strip():
            try:
                assumed = int(self.ed_assumed.text().strip())
            except ValueError:
                raise ValueError("controller-assumed delay: an integer number of ms is required")
            if not 0 <= assumed <= 500:
                raise ValueError("controller-assumed delay: 0…500 ms")
            out["assumed_delay_ms"] = assumed
        return TestPlan(scenarios=scen, predictors=pred, duration_s=float(self.sp_dur.value()),
                        repeats=self.sp_rep.value(), **out)

    def _update(self, *_):
        if getattr(self, "_preset", None) is not None:
            pl = self._preset
            n, m = len(pl.runs()), pl.estimate_s() / 60
            self.lb_info.setText(f"Preset: <b>{n}</b> runs in {len(pl.blocks)} blocks · approximately "
                                 f"<b>{m / 60:.1f} h</b> · servos: real, port {self._port or '—'}, "
                                 "at start -- calibration (~10–20 s). "
                                 "An interrupted series can be resumed with the \"⟲ Resume series\" button.")
            self._plan = pl
            self.bt_run.setEnabled(n > 0 and bool(self._port))
            return
        if not hasattr(self, "_preset"):
            return  # the fields are still being built
        try:
            plan = self._build()
        except ValueError as exc:
            self._plan = None
            self.lb_info.setText(f"⚠ {exc}")
            self.bt_run.setEnabled(False)
            return
        n = len(plan.runs())
        m = plan.estimate_s() / 60
        self.lb_info.setText(f"Runs: <b>{n}</b> ({len(plan.scenarios)} scen. × {len(plan.predictors)} pred. × "
                             f"{len(plan.speeds)} speeds × {len(plan.speed_vars)} speed changes × "
                             f"{len(plan.distances)} dist. × {len(plan.heights)} height × "
                             f"{len(plan.horizons_ms)} horiz. × {len(plan.latencies_ms)} delays × "
                             f"{len(plan.latency_profiles)} delay prof. × {plan.repeats} reps; "
                             f"reactive -- without horizon variation) · "
                             f"approximately <b>{m:.0f} min</b> · servos: real, port {self._port or '—'}, "
                             "at start -- calibration (~10–20 s)")
        self._plan = plan
        self.bt_run.setEnabled(n > 0 and bool(self._port))

    def result_plan(self):
        return self._plan

    def resume_dir(self):
        """Folder of the series to resume (None -- a new series from result_plan())."""
        return self._resume_dir

    def _fill_resume_menu(self):
        """Unfinished test series in runs/ (newest on top) and manual folder selection."""
        m = self._resume_menu
        m.clear()
        for path, plan, n_done, n_all in unfinished_series("runs"):
            name = plan.name if isinstance(plan, PresetPlan) else "custom plan"
            act = m.addAction(f"{os.path.basename(path)} · {name} · done {n_done} of {n_all}")
            act.triggered.connect(lambda _=False, p=path: self._resume(p))
        if not m.actions():
            m.addAction("No unfinished series found in runs/").setEnabled(False)
        m.addSeparator()
        m.addAction("Choose a series folder…").triggered.connect(self._resume_pick)

    def _resume_pick(self):
        path = QFileDialog.getExistingDirectory(self, "Folder of the interrupted series (runs/test_<time>)",
                                                os.path.abspath("runs"))
        if path:
            self._resume(path)

    def _resume(self, path):
        """Show what is done and what is left; "Yes" -- close the window with resume_dir()."""
        if not self._port:
            QMessageBox.warning(self, "Resume series", "Specify the Arduino COM port in the main window.")
            return
        try:
            plan, st = resume_summary(path)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Resume series", f"{os.path.basename(path)}: {exc}")
            return
        done, todo, aside = st["done"], st["todo"], st["aside"]
        n_all = len(done) + len(todo)
        if not todo:
            QMessageBox.information(self, "Resume series",
                                    f"Series {os.path.basename(path)} is complete: all {n_all} runs done.\n"
                                    "Recalculate the summary: python analyze.py summary " + path)
            return
        n_bad = sum(1 for _, r in done if r.get("_invalid_reason"))
        left_s = sum(r["duration_s"] + SETUP_S for _, r, _ in todo) + CALIBRATION_S
        left = f"{left_s / 3600:.1f} h" if left_s >= 5400 else f"{left_s / 60:.0f} min"
        i0, r0, a0 = todo[0]
        blk = f"block {r0['block']} · " if r0.get("block") else ""
        lines = [f"Series: {os.path.basename(path)}" + (f" ({plan.name})" if isinstance(plan, PresetPlan) else ""),
                 f"Done: {len(done)} of {n_all} runs" + (f" (of which spoiled after all repeats: {n_bad})"
                                                                 if n_bad else ""),
                 f"Left: {len(todo)} runs, approximately {left}",
                 f"First: №{i0} -- {blk}{r0['scenario']} · {r0['predictor']}"
                 + (f" (attempt {a0})" if a0 > 1 else "")]
        if aside:
            lines.append("Incomplete runs will be set aside (renamed, not deleted): "
                         + ", ".join(os.path.basename(p) for p, _ in aside))
        lines.append("\nResume the series with real servos (port " + self._port + ")?")
        if QMessageBox.question(self, "Resume series", "\n".join(lines)) != QMessageBox.StandardButton.Yes:
            return
        self._resume_dir = path
        self._plan = plan
        self.accept()


# ------------------------------------------------------------------ series in a background thread
def make_series_worker(base_cls):
    """Series worker class based on PipelineWorker from gui.py (without a circular import)."""

    class SeriesWorker(base_cls):
        """Runs the TestPlan: run by run, the same servo driver; then the metrics."""

        series_done = Signal(str)  # series folder (after the metrics are counted)

        def __init__(self, base_opts, plan, runs_dir="runs", resume_dir=None):
            super().__init__(base_opts, log_dir=runs_dir)
            self.plan = plan
            # resume_dir -- resume an interrupted series in its own folder (the plan -- from its plan.json, load_plan)
            self.resume_dir = resume_dir
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.series_dir = resume_dir or os.path.join(runs_dir, f"test_{stamp}")
            self.done_runs = []
            self.total = len(plan.runs())
            self.current_text = "Test: preparing"  # plaque of the overview scene

        def _run(self):
            from tracker.pipeline import build_pipeline
            error, driver = "", None
            try:
                planned = planned_runs(self.plan)
                if self.resume_dir:
                    # Resume: accepted runs (journal progress.jsonl / summary.csv) -- into the summary without
                    # repeating; an incomplete run -> <name>__aborted<k> and again; plan.json is not changed.
                    state = resume_state(self.series_dir, planned)
                    record_resume(self.series_dir, state)
                    self.done_runs = list(state["done"])
                    todo = state["todo"]
                    base_sim = resume_base_sim(self.series_dir, self.opts.sim_params)
                    nxt = f", continuing from №{todo[0][0]}" if todo else ""
                    aside = (f"; incomplete set aside: {', '.join(n for _, n in state['aside'])}"
                             if state["aside"] else "")
                    self.status.emit(f"Resuming series {os.path.basename(self.series_dir)}: done "
                                     f"{len(self.done_runs)} of {self.total}, left {len(todo)}{nxt}{aside}")
                else:
                    os.makedirs(self.series_dir, exist_ok=True)
                    with open(os.path.join(self.series_dir, "plan.json"), "w", encoding="utf-8") as fh:
                        json.dump(asdict(self.plan), fh, ensure_ascii=False, indent=2)
                    todo = [(i, r, 1) for i, r, _ in planned]
                    base_sim = self.opts.sim_params
                for i, r, first_attempt in todo:
                    if self._stop.is_set():
                        break
                    sim = base_sim.with_(speed_m_s=r["speed"], distance_m=r["distance"], height_m=r["height"],
                                         speed_var=r["speed_var"] / 100.0, latency_s=r["latency_ms"] / 1000.0,
                                         latency_profile=r.get("latency_profile", "const"))
                    assumed = r.get("assumed_delay_ms")
                    # camera_delay_s=None -- the controller assumes the simulation's CAMERA_DELAY_S (ASSUMED_DELAY_MS),
                    # otherwise -- the plan's assumed_delay_ms (e.g. the center of the dynamic delay, as on a real camera).
                    # Potentiometer calibration -- always at the start of the series (user decision 02.12.2026):
                    # the driver is opened once, so only the first build_pipeline calibrates.
                    opts = replace(self.opts, source="sim", scenario=r["scenario"], predictor=r["predictor"],
                                   selector="primary", selector_params={}, horizon_s=r["horizon_s"],
                                   sim_params=sim,
                                   calibrate=driver is None, detector="red_blob",
                                   detector_params={},
                                   camera_delay_s=None if assumed is None else assumed / 1000.0)
                    hz = "—" if r["horizon_ms"] is None else f"{r['horizon_ms']} ms"
                    params = (f"{r['speed']:g} m/s ±{r['speed_var']} % · {r['distance']:g} m · "
                              f"H {r['height']:g} m · horiz. {hz} · delay {r['latency_ms']} ms"
                              + (f" ({PROFILE_NAMES[r['latency_profile']]})"
                                 if r.get("latency_profile", "const") != "const" else "")
                              + (f", controller assumes {assumed} ms" if assumed is not None else "")
                              + f" · repeat {r['repeat']}")
                    blk = f"block {r['block']} · " if r.get("block") else ""
                    self.current_text = (f"Test {i}/{self.total} · {blk}{r['scenario']} · "
                                         f"{PREDICTORS.meta(r['predictor'])['title']} · {params}")
                    self.status.emit(f"Test {i}/{self.total}: {blk}{r['scenario']} · {r['predictor']} · {params}")
                    # A spoiled run (servo stall, frame loss, mcu_reset, feedback_fault --
                    # analysis/validity.py) is repeated up to SERIES_MAX_RETRIES times; spoiled attempts
                    # stay on disk with the suffix __invalid<k> and do not go into the summary.
                    # After a resume, attempts continue the numbering (first_attempt = spoiled attempts + 1).
                    for attempt in range(first_attempt, max(first_attempt, config.SERIES_MAX_RETRIES + 1) + 1):
                        first = driver is None
                        if first:
                            self.current_text = "Test: servo calibration (~10–20 s)"
                            self.status.emit("Servo calibration: both axes slowly go through their limits (~10–20 s)…")
                        self.pipeline = build_pipeline(opts, log=lambda *_: None, driver=driver)
                        driver = self.pipeline.driver
                        if first and not getattr(driver, "calibrated", False):
                            # CAL FAIL disables feedback until the Arduino reboots -- a series without it
                            # is not comparable with the others.
                            raise RuntimeError("servo calibration failed (CAL FAIL) -- the series was not started. "
                                               "Check the servo power and the A0/A1 wires.")
                        meta = PREDICTORS.meta(r["predictor"])
                        cfg = run_config(self.pipeline, source="sim", driver=opts.driver,
                                         mode=meta.get("mode", "reactive"), horizon_s=opts.horizon_s,
                                         filter_name=meta.get("filter", "ema"), scenario=r["scenario"],
                                         repeat=r["repeat"], sim_params=sim, port=opts.port,
                                         duration_s=r["duration_s"],
                                         note=f"test {os.path.basename(self.series_dir)}", opts=opts)
                        cfg["test"] = dict(r, index=i, attempt=attempt, series=os.path.basename(self.series_dir))
                        self.logger = start_run_logging(self.pipeline, self.series_dir, cfg, run_name(i, r))
                        self.pipeline.home(details="start")
                        guard = StallGuard(driver, self._on_frame)
                        self.pipeline.run(self._stop, on_frame=guard, duration=r["duration_s"])
                        finish_run_logging(self.pipeline, self.logger)
                        # The driver lives on -- detach from the closed record until the next run.
                        driver.sample_listener = driver.echo_listener = driver.event_listener = None
                        path = self.logger.path
                        self.logger = None
                        self.pipeline.camera.close()
                        if self._stop.is_set():
                            break
                        verdict = run_verdict(path, guard)
                        if verdict["valid"] or attempt > config.SERIES_MAX_RETRIES:
                            extra = {} if verdict["valid"] else {"_invalid_reason": verdict["invalid_reason"]}
                            self.done_runs.append((path, dict(r, attempt=attempt, **extra)))
                            record_progress(self.series_dir, path, self.done_runs[-1][1], i)
                            break
                        retired = retire_invalid(path, attempt)
                        self.status.emit(f"Test {i}/{self.total}: run spoiled ({verdict['invalid_reason']}) -- "
                                         f"repeat {attempt}/{config.SERIES_MAX_RETRIES}; attempt -> "
                                         f"{os.path.basename(retired)}. Servos are parking…")
                        self.current_text = f"Test {i}/{self.total}: repeat after {verdict['invalid_reason']}"
                        if not wait_servo_ready(driver, settings.SIM_HOME, stop=self._stop):
                            self.status.emit(f"Test {i}/{self.total}: servos did not get home within "
                                             f"{config.SERIES_RETRY_PAUSE_S:.0f} s -- repeating anyway.")
            except Exception as exc:
                traceback.print_exc()
                error = f"{type(exc).__name__}: {exc}"
            finally:
                p = self.pipeline
                for action in ((lambda: p.home(wait=False, details="exit")) if p is not None else None,
                               (lambda: finish_run_logging(p, self.logger)) if p is not None else None,
                               driver.close if driver is not None else None,
                               p.camera.close if p is not None else None):
                    if action is None:
                        continue
                    try:
                        action()
                    except Exception:
                        traceback.print_exc()
                self.logger = None
            if self.done_runs:
                try:
                    self.status.emit(f"Counting metrics for {len(self.done_runs)} runs…")
                    summarize_series(self.series_dir, sorted(self.done_runs, key=lambda x: os.path.basename(x[0])))
                    self.series_done.emit(self.series_dir)
                except Exception as exc:
                    traceback.print_exc()
                    error = error or f"metrics: {type(exc).__name__}: {exc}"
            self.finished.emit(error)

    return SeriesWorker


# ------------------------------------------------------------------ series metrics
# summarize_series (summary.csv) -- analysis/series.py, without Qt (tools/run_series.py also takes it).
def load_summary(series_dir):
    import pandas as pd
    return pd.read_csv(os.path.join(series_dir, "summary.csv"))


# ------------------------------------------------------------------ results window
class ResultsDialog(QDialog):
    """Series summary: a table by group (the mean over runs) and a table of all runs."""

    def __init__(self, parent, series_dir):
        super().__init__(parent)
        self.series_dir = series_dir
        self.df = load_summary(series_dir)
        # Group means -- only over valid runs (analysis/validity.py); spoiled ones are visible
        # in the "All runs" tab with the reason.
        self.df_ok = valid_only(self.df)
        n_bad = len(self.df) - len(self.df_ok)
        self.setWindowTitle(f"Test results: {os.path.basename(series_dir)}")
        self.resize(1100, 560)
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        bad = f" (spoiled {n_bad} -- excluded from the means)" if n_bad else ""
        top.addWidget(QLabel(f"Runs: {len(self.df)}{bad} · folder: {series_dir}"))
        top.addStretch(1)
        top.addWidget(QLabel("Group by:"))
        self.cb_group = QComboBox()
        for key, title in FACTORS:
            if key in self.df and self.df[key].nunique() > 1:
                self.cb_group.addItem(title, key)
        if self.cb_group.count() == 0:
            self.cb_group.addItem("Predictor", "predictor")
        self.cb_group.currentIndexChanged.connect(self._fill_group)
        top.addWidget(self.cb_group)
        top.addWidget(QLabel("and by:"))
        self.cb_group2 = QComboBox()
        self.cb_group2.addItem("—", None)
        for key, title in FACTORS:
            if key in self.df and self.df[key].nunique() > 1:
                self.cb_group2.addItem(title, key)
        self.cb_group2.setToolTip("A second grouping, e.g. \"Predictor\" and \"Horizon, ms\" -- a table for each pair.")
        self.cb_group2.currentIndexChanged.connect(self._fill_group)
        top.addWidget(self.cb_group2)
        v.addLayout(top)

        tabs = QTabWidget()
        self.tb_group = QTableWidget()
        self.tb_runs = QTableWidget()
        tabs.addTab(self.tb_group, "Summary by group (mean)")
        tabs.addTab(self.tb_runs, "All runs")
        v.addWidget(tabs)
        hint = QLabel("The best value in each column -- in bold. Full series analysis (hypotheses, charts): "
                      "python analyze.py all <folder>; viewer: python viewer.py <folder>.")
        hint.setWordWrap(True)
        v.addWidget(hint)
        bt = QHBoxLayout()
        b_open = QPushButton("Open folder")
        b_open.clicked.connect(lambda: os.startfile(os.path.abspath(series_dir)) if hasattr(os, "startfile") else None)
        b_view = QPushButton("Open in viewer")
        b_view.clicked.connect(self._open_viewer)
        b_close = QPushButton("Close")
        b_close.clicked.connect(self.accept)
        bt.addWidget(b_open)
        bt.addWidget(b_view)
        bt.addStretch(1)
        bt.addWidget(b_close)
        v.addLayout(bt)
        self._fill_runs()
        self._fill_group()

    def _metric_cols(self):
        return [(k, t, fmt, hi) for k, t, fmt, hi in METRICS if k in self.df and self.df[k].notna().any()]

    @staticmethod
    def _fmt(fmt, val):
        try:
            return "—" if val is None or val != val else fmt.format(val)
        except (TypeError, ValueError):
            return str(val)

    def _fill(self, table, head, rows, best_cols):
        table.clear()
        table.setColumnCount(len(head))
        table.setRowCount(len(rows))
        table.setHorizontalHeaderLabels(head)
        for i, row in enumerate(rows):
            for j, (text, bold) in enumerate(row):
                it = QTableWidgetItem(text)
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if bold:
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                table.setItem(i, j, it)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.setSortingEnabled(False)

    def _best(self, series, higher):
        s = series.dropna()
        if s.empty:
            return None
        return s.max() if higher else s.min()

    @staticmethod
    def _title(key, val):
        if val is None or val != val:
            return "—"  # e.g. the horizon of a reactive predictor
        if key == "predictor" and val in PREDICTORS:
            return PREDICTORS.meta(val)["title"]
        return f"{val:g}" if isinstance(val, float) else str(val)

    def _fill_group(self, *_):
        key = self.cb_group.currentData()
        key2 = self.cb_group2.currentData() if hasattr(self, "cb_group2") else None
        keys = [key] + ([key2] if key2 and key2 != key else [])
        cols = self._metric_cols()
        g = self.df_ok.groupby(keys if len(keys) > 1 else key, sort=False, dropna=False)
        agg = g[[k for k, *_ in cols]].mean(numeric_only=True)
        counts = g.size()
        head = [dict(FACTORS).get(k, k) for k in keys] + ["Runs"] + [t for _, t, _, _ in cols]
        best = {k: self._best(agg[k], hi) for k, _, _, hi in cols}
        rows = []
        for val, r in agg.iterrows():
            vals = val if isinstance(val, tuple) else (val,)
            row = [(self._title(k, x), False) for k, x in zip(keys, vals)] + [(str(int(counts[val])), False)]
            for k, _, fmt, _ in cols:
                x = r[k]
                row.append((self._fmt(fmt, x), best[k] is not None and x == best[k] and agg[k].nunique() > 1))
            rows.append(row)
        self._fill(self.tb_group, head, rows, best)

    def _fill_runs(self):
        cols = self._metric_cols()
        params = [k for k, _ in FACTORS if k in self.df] + ["repeat"]
        has_valid = "valid" in self.df
        head = (["№"] + [dict(FACTORS).get(k, "Repeat") for k in params] + [t for _, t, _, _ in cols]
                + (["Valid"] if has_valid else []))
        ok_idx = set(self.df_ok.index)
        rows = []
        for i, r in self.df.iterrows():
            row = [(str(i + 1), False)] + [(self._title(k, r[k]), False) for k in params]
            row += [(self._fmt(fmt, r[k]), False) for k, _, fmt, _ in cols]
            if has_valid:
                reason = r.get("invalid_reason")
                reason = "" if reason is None or reason != reason else str(reason)
                row.append(("yes", False) if i in ok_idx else (f"NO: {reason}", True))
            rows.append(row)
        self._fill(self.tb_runs, head, rows, {})

    def _open_viewer(self):
        viewer = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer.py")
        try:
            subprocess.Popen([sys.executable, viewer, self.series_dir])
        except OSError as exc:
            QMessageBox.warning(self, "Viewer", f"Could not start the viewer: {exc}")


__all__ = ["TestPlan", "PlanBlock", "PresetPlan", "presets", "preset_blocks", "TestDialog", "ResultsDialog",
           "make_series_worker", "summarize_series", "run_name"]  # summarize_series -- re-export of analysis.series
