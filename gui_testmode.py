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
FACTORS = [("block", "Блок"), ("predictor", "Предиктор"), ("scenario", "Сценарій"), ("speed", "Швидкість, м/с"),
           ("speed_var", "Зміна швидкості ±, %"), ("distance", "Відстань, м"), ("height", "Висота, м"),
           ("horizon_ms", "Горизонт, мс"), ("latency_ms", "Затримка камери, мс"),
           ("latency_profile", "Профіль затримки"), ("assumed_delay_ms", "Регулятор вважає, мс")]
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
        _block("A", "A. Основне: швидкість", "основне порівняння зі статистикою (6 повторів — парний Вілкоксон "
               "може дати p < 0.05)", speeds=[2.0, 4.0, 6.0], repeats=6),
        _block("B", "B. Уся сфера", "зеніт і камера «догори ногами» позаду", scenarios=["complex"],
               speeds=[2.0, 6.0]),
        _block("C", "C. Маневри", "C2 плавний рух, C3 різкі повороти, C4 зупинки (перерегулювання), "
               "C5 зникнення цілі", scenarios=["C2", "C3", "C4", "C5"]),
        _block("D", "D. Граничне ω (C1)", "ω_max — до якої кутової швидкості ціль не губиться",
               scenarios=["C1"], duration_s=60.0),
        _block("E", "E. Розгін і гальмування", "маневр швидкістю", speed_vars=[0, 50, 90]),
        _block("F", "F. Відстань", "кутова швидкість і розмір цілі", distances=[8.0, 12.0, 16.0]),
        _block("G", "G. Похибка оцінки затримки", "справжня затримка камери більша, ніж знає регулятор",
               latencies_ms=[ASSUMED_DELAY_MS, 100, 200]),
        _block("H", "H. Горизонт прогнозу", "оптимальний горизонт кожного методу", predictors=list(PREDICTIVE),
               horizons_ms=[0, 125, 250, 375]),
        _block("I", "I. Довготривала стабільність", "дрейф і накопичення похибки за 10 хв", speed_vars=[50],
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
    return _block("J", "J. Динамічна затримка камери",
                  "затримка кадру змінюється в межах 130–240 мс (дрейф, стрибки, як у реальної камери); "
                  "регулятор вважає її сталою", predictors=list(ANGLE_PREDICTORS),
                  latencies_ms=[DYN_CENTER_MS], latency_profiles=list(PROFILES), assumed_delay_ms=DYN_CENTER_MS,
                  duration_s=60.0, repeats=6)


def presets():
    """Presets of the "Preset" button of the test window: (name, TestPlan or PresetPlan). The first one is the default."""
    blocks = preset_blocks()
    core = [b for b in blocks if b.key in ("A", "C", "D")]
    return [
        ("Повна оцінка предикторів (блоки A–I)", PresetPlan("Повна оцінка предикторів", blocks)),
        ("Ядро: A + C + D", PresetPlan("Ядро оцінки предикторів", core)),
        ("Динамічна затримка камери (кутові методи, блок J)",
         PresetPlan("Динамічна затримка камери", [dynamic_delay_block()])),
        ("Smoke: перевірка установки (8 предикторів × 15 с)",
         TestPlan(scenarios=["complex_front"], predictors=list(ALL_PREDICTORS), speeds=[4.0], distances=[12.0],
                  duration_s=15.0, repeats=1)),
    ] + [(f"Блок {b.title}", b.plan) for b in blocks]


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
        raise ValueError("у папці немає plan.json — це не серія тестів")
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    plan_keys = {f for f in TestPlan.__dataclass_fields__}
    try:
        if "blocks" in d:
            return PresetPlan(d["name"], [PlanBlock(b["key"], b["title"], b["goal"],
                                                    TestPlan(**{k: v for k, v in b["plan"].items() if k in plan_keys}))
                                          for b in d["blocks"]])
        if "tool" in d or not set(d) <= plan_keys:
            raise ValueError("plan.json не з вікна тесту (напр. tools/run_series.py) — продовження не підтримується")
        return TestPlan(**d)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"не вдалося прочитати plan.json: {exc}")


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
        raise ValueError("порожній список")
    out = []
    for t in items:
        v = cast(t.strip().replace(" ", ""))
        if not lo <= v <= hi:
            raise ValueError(f"{v} поза діапазоном {lo}…{hi}")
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
        self.setWindowTitle("Режим тесту: серія тестів на штучних сценах")
        self.setModal(True)
        self.setMinimumWidth(820)  # lists of scenarios and predictors -- without clipping the names
        self._names = scenario_names
        self._port = port_text
        v = QVBoxLayout(self)
        intro = QLabel("Кожна комбінація обраних значень — окремий тест у віртуальній сцені зі "
                       "справжніми серво. Тести записуються в runs/test_<час>/, після серії — зведення "
                       "метрик з групуванням за будь-яким параметром.")
        intro.setWordWrap(True)
        v.addWidget(intro)

        # Presets: the default -- "Full predictor evaluation" (blocks A–I one after another in one series)
        row = QHBoxLayout()
        self.bt_preset = QPushButton("Пресет ▾")
        self.bt_preset.setToolTip("Готові плани. За замовчуванням — «Повна оцінка предикторів»: блоки A–I один за "
                                  "одним в одній серії (кожен змінює один фактор).\nОкремий блок або smoke-"
                                  "перевірка заповнюють поля, які можна змінити. Опис — "
                                  "docs/FRONT_EXPERIMENTS.md, розділ 7.")
        menu = QMenu(self.bt_preset)
        for k, (title, pl) in enumerate(presets()):
            mins = pl.estimate_s() / 60
            act = menu.addAction(f"{title} · {len(pl.runs())} тестів · ≈ "
                                 + (f"{mins / 60:.1f} год" if mins >= 90 else f"{mins:.0f} хв"))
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
        self.bt_manual = QPushButton("Редагувати вручну")
        self.bt_manual.setToolTip("Вийти з пресета блоків і задати план полями нижче "
                                  "(поля заповнюються базовим блоком A).")
        self.bt_manual.clicked.connect(lambda: self.apply_preset(None))
        row.addWidget(self.bt_manual)
        # Resume an interrupted series (Stop, failure, power loss) from where it stopped -- in the same folder.
        self.bt_resume = QPushButton("⟲ Продовжити серію ▾")
        self.bt_resume.setToolTip(
            "Продовжити перервану серію з місця зупинки (у тій самій папці runs/test_<час>/).\n"
            "Виконані тести беруться з журналу серії (progress.jsonl) або summary.csv і не повторюються; "
            "недописаний тест\nвідкладається як <назва>__aborted<k> і виконується знову. План — з plan.json "
            "серії, роздільність і кут огляду — з її тестів;\nпорт і пошук радаром — з головної панелі. "
            "На старті — калібрування серво. Наприкінці summary.csv — за всю серію.")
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
        g = QGroupBox("Сценарії (траєкторії цілі)")
        gl = QVBoxLayout(g)
        self.ls_scen = self._check_list([(k, scenario_names.get(k, k)) for k in settings.SCENARIOS],
                                        plan.scenarios)
        gl.addWidget(self.ls_scen)
        grid.addWidget(g, 0, 0)
        self._groups.append(g)

        # Predictors
        g = QGroupBox("Предиктори (методи компенсації затримки)")
        gl = QVBoxLayout(g)
        names = [n for n in PREDICTORS.names() if n not in hidden_predictors]
        self.ls_pred = self._check_list([(n, PREDICTORS.meta(n)["title"]) for n in names],
                                        plan.predictors, tips={n: PREDICTORS.meta(n).get("tip", "")
                                                               for n in names})
        gl.addWidget(self.ls_pred)
        f = QFormLayout()
        self.ed_horizon = QLineEdit(", ".join(str(x) for x in plan.horizons_ms))
        self.ed_horizon.setToolTip(
            "Горизонти прогнозу, мс через кому (0–1000), напр. «0, 125, 250, 375» — пошук оптимального горизонту.\n"
            "Реактивний предиктор (без прогнозу) горизонту не має і виконується один раз; TA-IMM-FF "
            "випереджає на власний адаптивний горизонт, а цей впливає лише на похибку прогнозу.")
        f.addRow("Горизонти, мс", self.ed_horizon)
        gl.addLayout(f)
        grid.addWidget(g, 0, 1)
        self._groups.append(g)

        # Trajectory
        g = QGroupBox("Рух цілі і траєкторія")
        f = QFormLayout(g)
        self.ed_speed = QLineEdit(", ".join(f"{x:g}" for x in plan.speeds))
        self.ed_speed.setToolTip("Середня лінійна швидкість цілі, м/с, через кому (0.2–30). C1 не використовує.")
        f.addRow("Швидкість, м/с", self.ed_speed)
        max_var = int(round(MAX_SPEED_VAR * 100))
        self.ed_speed_var = QLineEdit(", ".join(str(x) for x in plan.speed_vars))
        self.ed_speed_var.setToolTip(
            f"Зміна швидкості цілі в процесі руху, % через кому (0–{max_var}), напр. «0, 50, 90».\n"
            "Кожні 1.5–4 с ціль плавно розганяється або гальмує до нової швидкості з діапазону "
            "«швидкість × (1 ± N %)»; форма шляху та сама, середня швидкість ≈ заданої.\n"
            "Розклад однаковий в усіх тестах — предиктори порівнюються на однаковому русі. "
            "0 — сталий темп. C1 не використовує.")
        f.addRow("Зміна швидкості ±, %", self.ed_speed_var)
        self.ed_dist = QLineEdit(", ".join(f"{x:g}" for x in plan.distances))
        self.ed_dist.setToolTip("Середня відстань від установки до цілі, м, через кому (1–100).")
        f.addRow("Відстань, м", self.ed_dist)
        self.ed_height = QLineEdit(", ".join(f"{x:g}" for x in plan.heights))
        self.ed_height.setToolTip("Висота центру траєкторії над землею, м, через кому (2.5–50; камера на висоті "
                                  "1.2 м і нижче горизонту не опускається).")
        f.addRow("Висота, м", self.ed_height)
        self.ed_latency = QLineEdit(", ".join(str(x) for x in plan.latencies_ms))
        self.ed_latency.setToolTip(
            "Справжня затримка віртуальної камери, мс через кому (0–500): кадр показує сцену такою, якою вона "
            f"була стільки мс тому.\nРегулятор і предиктори вважають затримку рівною {ASSUMED_DELAY_MS} мс "
            "(CAMERA_DELAY_S симуляції), тож інші значення перевіряють стійкість методів до хибної оцінки "
            "затримки\n(напр. «50, 100, 200»; TA-IMM-FF оцінює затримку сам). Поле «Латентність камери» "
            "головної панелі в режимі тесту не діє.")
        f.addRow("Затримка камери, мс", self.ed_latency)
        lo_ms = int(round(settings.DYN_LATENCY_MIN_S * 1000))
        hi_ms = int(round(settings.DYN_LATENCY_MAX_S * 1000))
        self.ed_lprof = QLineEdit(", ".join(plan.latency_profiles))
        self.ed_lprof.setToolTip(
            "Як змінюється затримка камери під час тесту, через кому (tracker/sim/latency.py):\n"
            + "\n".join(f"  {k} — {v}" for k, v in PROFILE_NAMES.items())
            + f"\nДинамічні профілі — у межах {lo_ms}–{hi_ms} мс навколо «Затримки камери» (центр); розклад "
            "однаковий в усіх тестах.\nДрейф — синусоїди 17/41 с; стрибки — кожні 8–15 с щонайменше на 45 % "
            "діапазону; real — стрибки + дрейф + тремтіння ±12 мс.")
        f.addRow("Профілі затримки", self.ed_lprof)
        self.ed_assumed = QLineEdit("" if plan.assumed_delay_ms is None else str(plan.assumed_delay_ms))
        self.ed_assumed.setPlaceholderText(f"{ASSUMED_DELAY_MS} (як у симуляції)")
        self.ed_assumed.setToolTip(
            "Затримка камери, яку вважають регулятор і предиктори (CAMERA_DELAY_S), мс; порожньо — "
            f"{ASSUMED_DELAY_MS} мс симуляції.\nНа реальній камері це REAL_CAMERA_DELAY_S. TA-IMM-FF бере її як "
            "початкову оцінку, а далі оцінює затримку сам.")
        f.addRow("Регулятор вважає затримку, мс", self.ed_assumed)
        grid.addWidget(g, 1, 0, 1, 2)
        self._groups.append(g)

        # Run
        g = QGroupBox("Тест")
        f = QFormLayout(g)
        self.sp_dur = QSpinBox()
        self.sp_dur.setRange(5, 600)
        self.sp_dur.setSuffix(" с")
        self.sp_dur.setValue(int(plan.duration_s))
        self.sp_dur.setToolTip(f"За замовчуванням {DEFAULT_DURATION_S:g} с; перші ~6 с тесту — стартовий "
                               "перехідний процес.")
        f.addRow("Тривалість одного тесту", self.sp_dur)
        self.sp_rep = QSpinBox()
        self.sp_rep.setRange(1, 20)
        self.sp_rep.setValue(plan.repeats)
        self.sp_rep.setToolTip("Скільки разів повторити кожну комбінацію (для статистики, парні порівняння за повтором).")
        f.addRow("Повтори", self.sp_rep)
        grid.addWidget(g, 2, 0, 1, 2)
        self._groups.append(g)

        self.lb_info = QLabel()
        self.lb_info.setWordWrap(True)
        v.addWidget(self.lb_info)
        self.buttons = QDialogButtonBox()
        self.bt_run = self.buttons.addButton("▶  Запустити серію", QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.addButton("Скасувати", QDialogButtonBox.ButtonRole.RejectRole)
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
            self.lb_preset.setText("План задається полями нижче (або оберіть пресет).")
        else:
            lines = [f"<b>{escape(pl.name)}</b> — блоки один за одним в одній серії (колонка «Блок» у результатах). "
                     "Поля нижче показують усі значення, що трапляються в блоках; кожен блок змінює лише один "
                     "фактор відносно базового (A):"]
            for b in pl.blocks:
                lines.append(escape(f"{b.title}: {len(b.plan.runs())} тестів по {b.plan.duration_s:g} с — {b.goal}"))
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
            raise ValueError("оберіть хоча б один сценарій")
        if not pred:
            raise ValueError("оберіть хоча б один предиктор")
        out = {}
        for key, name, ed, lo, hi in (("speed_vars", "зміна швидкості", self.ed_speed_var, 0,
                                       int(round(MAX_SPEED_VAR * 100))),
                                      ("horizons_ms", "горизонти", self.ed_horizon, 0, 1000),
                                      ("latencies_ms", "затримка камери", self.ed_latency, 0, 500)):
            try:
                out[key] = _parse_list(ed.text(), int, lo, hi)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}")
        for key, name, ed, lo, hi in (("speeds", "швидкість", self.ed_speed, 0.2, 30.0),
                                      ("distances", "відстань", self.ed_dist, 1.0, 100.0),
                                      ("heights", "висота", self.ed_height, 2.5, 50.0)):
            try:
                out[key] = _parse_list(ed.text(), float, lo, hi)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}")
        profiles = [t.strip() for t in self.ed_lprof.text().replace(";", ",").split(",") if t.strip()]
        bad = [x for x in profiles if x not in PROFILES]
        if not profiles or bad:
            raise ValueError(f"профілі затримки: {', '.join(bad) or 'порожньо'} — дозволено {', '.join(PROFILES)}")
        out["latency_profiles"] = list(dict.fromkeys(profiles))
        if self.ed_assumed.text().strip():
            try:
                assumed = int(self.ed_assumed.text().strip())
            except ValueError:
                raise ValueError("затримка, яку вважає регулятор: потрібне ціле число мс")
            if not 0 <= assumed <= 500:
                raise ValueError("затримка, яку вважає регулятор: 0…500 мс")
            out["assumed_delay_ms"] = assumed
        return TestPlan(scenarios=scen, predictors=pred, duration_s=float(self.sp_dur.value()),
                        repeats=self.sp_rep.value(), **out)

    def _update(self, *_):
        if getattr(self, "_preset", None) is not None:
            pl = self._preset
            n, m = len(pl.runs()), pl.estimate_s() / 60
            self.lb_info.setText(f"Пресет: <b>{n}</b> тестів у {len(pl.blocks)} блоках · приблизно "
                                 f"<b>{m / 60:.1f} год</b> · серво: справжні, порт {self._port or '—'}, "
                                 "на старті — калібрування (~10–20 с). "
                                 "Перервану серію можна продовжити кнопкою «⟲ Продовжити серію».")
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
        self.lb_info.setText(f"Тестів: <b>{n}</b> ({len(plan.scenarios)} сцен. × {len(plan.predictors)} пред. × "
                             f"{len(plan.speeds)} швидк. × {len(plan.speed_vars)} змін швидк. × "
                             f"{len(plan.distances)} відст. × {len(plan.heights)} вис. × "
                             f"{len(plan.horizons_ms)} гориз. × {len(plan.latencies_ms)} затримок × "
                             f"{len(plan.latency_profiles)} проф. затримки × {plan.repeats} повт.; "
                             f"реактивні — без варіації горизонту) · "
                             f"приблизно <b>{m:.0f} хв</b> · серво: справжні, порт {self._port or '—'}, "
                             "на старті — калібрування (~10–20 с)")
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
            name = plan.name if isinstance(plan, PresetPlan) else "власний план"
            act = m.addAction(f"{os.path.basename(path)} · {name} · виконано {n_done} з {n_all}")
            act.triggered.connect(lambda _=False, p=path: self._resume(p))
        if not m.actions():
            m.addAction("У runs/ незавершених серій не знайдено").setEnabled(False)
        m.addSeparator()
        m.addAction("Обрати папку серії…").triggered.connect(self._resume_pick)

    def _resume_pick(self):
        path = QFileDialog.getExistingDirectory(self, "Папка перерваної серії (runs/test_<час>)",
                                                os.path.abspath("runs"))
        if path:
            self._resume(path)

    def _resume(self, path):
        """Show what is done and what is left; "Yes" -- close the window with resume_dir()."""
        if not self._port:
            QMessageBox.warning(self, "Продовжити серію", "Вкажіть COM-порт Arduino в головному вікні.")
            return
        try:
            plan, st = resume_summary(path)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Продовжити серію", f"{os.path.basename(path)}: {exc}")
            return
        done, todo, aside = st["done"], st["todo"], st["aside"]
        n_all = len(done) + len(todo)
        if not todo:
            QMessageBox.information(self, "Продовжити серію",
                                    f"Серію {os.path.basename(path)} завершено: виконано всі {n_all} тестів.\n"
                                    "Перерахувати зведення: python analyze.py summary " + path)
            return
        n_bad = sum(1 for _, r in done if r.get("_invalid_reason"))
        left_s = sum(r["duration_s"] + SETUP_S for _, r, _ in todo) + CALIBRATION_S
        left = f"{left_s / 3600:.1f} год" if left_s >= 5400 else f"{left_s / 60:.0f} хв"
        i0, r0, a0 = todo[0]
        blk = f"блок {r0['block']} · " if r0.get("block") else ""
        lines = [f"Серія: {os.path.basename(path)}" + (f" ({plan.name})" if isinstance(plan, PresetPlan) else ""),
                 f"Виконано: {len(done)} з {n_all} тестів" + (f" (з них зіпсованих після всіх повторів: {n_bad})"
                                                                 if n_bad else ""),
                 f"Лишилось: {len(todo)} тестів, приблизно {left}",
                 f"Перший: №{i0} — {blk}{r0['scenario']} · {r0['predictor']}"
                 + (f" (спроба {a0})" if a0 > 1 else "")]
        if aside:
            lines.append("Недописані тести буде відкладено (перейменовано, не видалено): "
                         + ", ".join(os.path.basename(p) for p, _ in aside))
        lines.append("\nПродовжити серію зі справжніми серво (порт " + self._port + ")?")
        if QMessageBox.question(self, "Продовжити серію", "\n".join(lines)) != QMessageBox.StandardButton.Yes:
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
            self.current_text = "Тест: підготовка"  # plaque of the overview scene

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
                    nxt = f", продовження з №{todo[0][0]}" if todo else ""
                    aside = (f"; недописані відкладено: {', '.join(n for _, n in state['aside'])}"
                             if state["aside"] else "")
                    self.status.emit(f"Продовження серії {os.path.basename(self.series_dir)}: виконано "
                                     f"{len(self.done_runs)} з {self.total}, лишилось {len(todo)}{nxt}{aside}")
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
                    hz = "—" if r["horizon_ms"] is None else f"{r['horizon_ms']} мс"
                    params = (f"{r['speed']:g} м/с ±{r['speed_var']} % · {r['distance']:g} м · "
                              f"H {r['height']:g} м · гориз. {hz} · затримка {r['latency_ms']} мс"
                              + (f" ({PROFILE_NAMES[r['latency_profile']]})"
                                 if r.get("latency_profile", "const") != "const" else "")
                              + (f", регулятор вважає {assumed} мс" if assumed is not None else "")
                              + f" · повтор {r['repeat']}")
                    blk = f"блок {r['block']} · " if r.get("block") else ""
                    self.current_text = (f"Тест {i}/{self.total} · {blk}{r['scenario']} · "
                                         f"{PREDICTORS.meta(r['predictor'])['title']} · {params}")
                    self.status.emit(f"Тест {i}/{self.total}: {blk}{r['scenario']} · {r['predictor']} · {params}")
                    # A spoiled run (servo stall, frame loss, mcu_reset, feedback_fault --
                    # analysis/validity.py) is repeated up to SERIES_MAX_RETRIES times; spoiled attempts
                    # stay on disk with the suffix __invalid<k> and do not go into the summary.
                    # After a resume, attempts continue the numbering (first_attempt = spoiled attempts + 1).
                    for attempt in range(first_attempt, max(first_attempt, config.SERIES_MAX_RETRIES + 1) + 1):
                        first = driver is None
                        if first:
                            self.current_text = "Тест: калібрування серво (~10–20 с)"
                            self.status.emit("Калібрування серво: обидві осі повільно проходять свої межі (~10–20 с)…")
                        self.pipeline = build_pipeline(opts, log=lambda *_: None, driver=driver)
                        driver = self.pipeline.driver
                        if first and not getattr(driver, "calibrated", False):
                            # CAL FAIL disables feedback until the Arduino reboots -- a series without it
                            # is not comparable with the others.
                            raise RuntimeError("калібрування серво не вдалося (CAL FAIL) — серію не запущено. "
                                               "Перевірте живлення серво і дроти A0/A1.")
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
                        self.status.emit(f"Тест {i}/{self.total}: зіпсований ({verdict['invalid_reason']}) — "
                                         f"повтор {attempt}/{config.SERIES_MAX_RETRIES}; спроба -> "
                                         f"{os.path.basename(retired)}. Серво паркуються…")
                        self.current_text = f"Тест {i}/{self.total}: повтор після {verdict['invalid_reason']}"
                        if not wait_servo_ready(driver, settings.SIM_HOME, stop=self._stop):
                            self.status.emit(f"Тест {i}/{self.total}: серво не доїхали додому за "
                                             f"{config.SERIES_RETRY_PAUSE_S:.0f} с — повторюю все одно.")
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
                    self.status.emit(f"Підрахунок метрик для {len(self.done_runs)} тестів…")
                    summarize_series(self.series_dir, sorted(self.done_runs, key=lambda x: os.path.basename(x[0])))
                    self.series_done.emit(self.series_dir)
                except Exception as exc:
                    traceback.print_exc()
                    error = error or f"метрики: {type(exc).__name__}: {exc}"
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
        self.setWindowTitle(f"Результати тесту: {os.path.basename(series_dir)}")
        self.resize(1100, 560)
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        bad = f" (зіпсованих {n_bad} — не враховано в середніх)" if n_bad else ""
        top.addWidget(QLabel(f"Тестів: {len(self.df)}{bad} · папка: {series_dir}"))
        top.addStretch(1)
        top.addWidget(QLabel("Групувати за:"))
        self.cb_group = QComboBox()
        for key, title in FACTORS:
            if key in self.df and self.df[key].nunique() > 1:
                self.cb_group.addItem(title, key)
        if self.cb_group.count() == 0:
            self.cb_group.addItem("Предиктор", "predictor")
        self.cb_group.currentIndexChanged.connect(self._fill_group)
        top.addWidget(self.cb_group)
        top.addWidget(QLabel("і за:"))
        self.cb_group2 = QComboBox()
        self.cb_group2.addItem("—", None)
        for key, title in FACTORS:
            if key in self.df and self.df[key].nunique() > 1:
                self.cb_group2.addItem(title, key)
        self.cb_group2.setToolTip("Друге групування, напр. «Предиктор» і «Горизонт, мс» — таблиця для кожної пари.")
        self.cb_group2.currentIndexChanged.connect(self._fill_group)
        top.addWidget(self.cb_group2)
        v.addLayout(top)

        tabs = QTabWidget()
        self.tb_group = QTableWidget()
        self.tb_runs = QTableWidget()
        tabs.addTab(self.tb_group, "Зведення за групами (середнє)")
        tabs.addTab(self.tb_runs, "Усі тести")
        v.addWidget(tabs)
        hint = QLabel("Найкраще значення в кожній колонці — жирним. Повний аналіз серії (гіпотези, графіки): "
                      "python analyze.py all <папка>; переглядач: python viewer.py <папка>.")
        hint.setWordWrap(True)
        v.addWidget(hint)
        bt = QHBoxLayout()
        b_open = QPushButton("Відкрити папку")
        b_open.clicked.connect(lambda: os.startfile(os.path.abspath(series_dir)) if hasattr(os, "startfile") else None)
        b_view = QPushButton("Відкрити в переглядачі")
        b_view.clicked.connect(self._open_viewer)
        b_close = QPushButton("Закрити")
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
        head = [dict(FACTORS).get(k, k) for k in keys] + ["Тестів"] + [t for _, t, _, _ in cols]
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
        head = (["№"] + [dict(FACTORS).get(k, "Повтор") for k in params] + [t for _, t, _, _ in cols]
                + (["Справний"] if has_valid else []))
        ok_idx = set(self.df_ok.index)
        rows = []
        for i, r in self.df.iterrows():
            row = [(str(i + 1), False)] + [(self._title(k, r[k]), False) for k in params]
            row += [(self._fmt(fmt, r[k]), False) for k, _, fmt, _ in cols]
            if has_valid:
                reason = r.get("invalid_reason")
                reason = "" if reason is None or reason != reason else str(reason)
                row.append(("так", False) if i in ok_idx else (f"НІ: {reason}", True))
            rows.append(row)
        self._fill(self.tb_runs, head, rows, {})

    def _open_viewer(self):
        viewer = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer.py")
        try:
            subprocess.Popen([sys.executable, viewer, self.series_dir])
        except OSError as exc:
            QMessageBox.warning(self, "Переглядач", f"Не вдалося запустити переглядач: {exc}")


__all__ = ["TestPlan", "PlanBlock", "PresetPlan", "presets", "preset_blocks", "TestDialog", "ResultsDialog",
           "make_series_worker", "summarize_series", "run_name"]  # summarize_series -- re-export of analysis.series
