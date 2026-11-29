"""Режим тесту GUI: серія прогонів на штучних сценах з варіацією параметрів.

Користувач задає план у модальному вікні (TestDialog): сценарії, предиктори (з горизонтом),
кількість об'єктів-відволікачів і їх розстановку, селектор цілі, швидкості, відстані й
висоти траєкторії, тривалість і кількість повторів. План -- декартів добуток усіх списків
(TestPlan.runs). SeriesWorker проганяє його у фоновому потоці: кожен прогін -- окремий
build_pipeline з симуляцією і справжніми серво (порт з панелі; драйвер відкривається
один раз на всю серію, бо відкриття порту перезавантажує Arduino), запис у
runs/test_<час>/<номер>_<параметри>/. Оглядова сцена і кадр камери в головному вікні
показують поточний прогін, рядок стану -- поступ; «Стоп» перериває серію.
Після серії -- метрики кожного прогону (analysis.metrics.run_metrics), зведення
summary.csv і вікно результатів (ResultsDialog) з групуванням за будь-яким параметром.
Серію можна відкрити і в переглядачі: python viewer.py runs/test_<час>.
"""

import itertools
import json
import os
import subprocess
import sys
import traceback
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from typing import List

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSpinBox,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout)

from tracker import config
from tracker.prediction import PREDICTORS
from tracker.runlog import finish_run_logging, run_config, start_run_logging
from tracker.selection import SELECTORS
from tracker.sim import settings
from tracker.sim.trajectory import MAX_DISTRACTORS

# Колонки зведення: ключ run_metrics -> (підпис, формат, «більше -- краще»)
METRICS = [
    ("e_mean_abs", "Похибка, °", "{:.2f}", False),
    ("e_p95", "p95, °", "{:.2f}", False),
    ("fov_ratio", "Ціль у кадрі", "{:.0%}", True),
    ("center_ratio", "У центрі", "{:.0%}", True),
    ("n_losses", "Втрат", "{:.1f}", False),
    ("detect_ratio", "Детекція", "{:.0%}", True),
    ("main_selected_ratio", "Основна ціль", "{:.0%}", True),
    ("id_switches", "Перескоків", "{:.1f}", False),
]
# Параметри плану, за якими можна групувати: ключ рядка -> підпис
FACTORS = [("predictor", "Предиктор"), ("scenario", "Сценарій"), ("distractors", "Відволікачів"),
           ("speed", "Швидкість, м/с"), ("distance", "Відстань, м"), ("height", "Висота, м"),
           ("selector", "Вибір цілі")]
SETUP_S = 4.0  # оцінка часу на збирання конвеєра і повернення додому між прогонами, с


@dataclass
class TestPlan:
    """План серії: усі комбінації списків (декартів добуток) × повтори."""

    scenarios: List[str] = field(default_factory=lambda: ["complex"])
    predictors: List[str] = field(default_factory=lambda: ["ema", "pred_ang_kalman", "taimm"])
    distractors: List[int] = field(default_factory=lambda: [0])
    speeds: List[float] = field(default_factory=lambda: [settings.DEFAULT_SPEED_M_S])
    distances: List[float] = field(default_factory=lambda: [settings.DEFAULT_DISTANCE_M])
    heights: List[float] = field(default_factory=lambda: [settings.DEFAULT_HEIGHT_M])
    selector: str = "primary"
    distractor_seed: object = None  # None -- фіксована розстановка, число -- випадкова з seed
    horizon_s: float = 0.25
    duration_s: float = 30.0
    repeats: int = 1

    def runs(self):
        """Список прогонів: dict з параметрами кожного (у порядку виконання)."""
        out = []
        for rep, sc, pr, n, v, d, h in itertools.product(range(1, self.repeats + 1), self.scenarios,
                                                         self.predictors, self.distractors, self.speeds,
                                                         self.distances, self.heights):
            out.append({"scenario": sc, "predictor": pr, "distractors": n, "speed": v, "distance": d,
                        "height": h, "repeat": rep, "selector": self.selector})
        return out

    def estimate_s(self):
        return len(self.runs()) * (self.duration_s + SETUP_S)


def run_name(i, r):
    return (f"{i:03d}_{r['scenario']}_{r['predictor']}_d{r['distractors']}_v{r['speed']:g}"
            f"_L{r['distance']:g}_H{r['height']:g}_r{r['repeat']}")


def _parse_list(text, cast, lo, hi):
    """'0, 2, 4' -> [0, 2, 4]; ValueError з поясненням, якщо щось не так."""
    items = [t for t in text.replace(";", ",").split(",") if t.strip()]
    if not items:
        raise ValueError("порожній список")
    out = []
    for t in items:
        v = cast(t.strip().replace(" ", ""))
        if not lo <= v <= hi:
            raise ValueError(f"{v} поза межами {lo}…{hi}")
        if v not in out:
            out.append(v)
    return out


# ------------------------------------------------------------------ модальне вікно плану
class TestDialog(QDialog):
    """Налаштування серії тестів (модальне). result_plan() -- TestPlan після «Запустити»."""

    def __init__(self, parent, plan: TestPlan, scenario_names, port_text):
        super().__init__(parent)
        self.setWindowTitle("Режим тесту: серія прогонів на штучних сценах")
        self.setModal(True)
        self._names = scenario_names
        self._port = port_text
        v = QVBoxLayout(self)
        intro = QLabel("Кожна комбінація вибраних значень -- окремий прогін у віртуальній сцені зі "
                       "справжніми серво. Прогони записуються в runs/test_<час>/, після серії -- зведення "
                       "метрик з групуванням за будь-яким параметром.")
        intro.setWordWrap(True)
        v.addWidget(intro)

        grid = QGridLayout()
        v.addLayout(grid)

        # Сценарії
        g = QGroupBox("Сценарії (траєкторії цілі)")
        gl = QVBoxLayout(g)
        self.ls_scen = self._check_list([(k, scenario_names.get(k, k)) for k in settings.SCENARIOS],
                                        plan.scenarios)
        gl.addWidget(self.ls_scen)
        grid.addWidget(g, 0, 0)

        # Предиктори
        g = QGroupBox("Предиктори (методи компенсації затримки)")
        gl = QVBoxLayout(g)
        self.ls_pred = self._check_list([(n, PREDICTORS.meta(n)["title"]) for n in PREDICTORS.names()],
                                        plan.predictors, tips={n: PREDICTORS.meta(n).get("tip", "")
                                                               for n in PREDICTORS.names()})
        gl.addWidget(self.ls_pred)
        f = QFormLayout()
        self.sp_horizon = QSpinBox()
        self.sp_horizon.setRange(0, 1000)
        self.sp_horizon.setSingleStep(10)
        self.sp_horizon.setSuffix(" мс")
        self.sp_horizon.setValue(int(round(plan.horizon_s * 1000)))
        self.sp_horizon.setToolTip("Горизонт прогнозу для режимів з прогнозом (reactive його не використовує).")
        f.addRow("Горизонт", self.sp_horizon)
        gl.addLayout(f)
        grid.addWidget(g, 0, 1)

        # Об'єкти
        g = QGroupBox("Об'єкти в сцені")
        f = QFormLayout(g)
        self.ed_distr = QLineEdit(", ".join(str(n) for n in plan.distractors))
        self.ed_distr.setToolTip(f"Кількість червоних дронів-відволікачів, через кому (0–{MAX_DISTRACTORS}), "
                                 "напр. «0, 2, 8». Разом з ціллю в сцені 1 + N об'єктів.")
        f.addRow("Відволікачів (через кому)", self.ed_distr)
        self.cb_place = QComboBox()
        self.cb_place.addItem("Фіксована", None)
        self.cb_place.addItem("Випадкова (seed)", "random")
        self.cb_place.setCurrentIndex(0 if plan.distractor_seed is None else 1)
        self.cb_place.setToolTip("Фіксована -- перші 3 як в експериментах docs/MEMORY.md; випадкова -- поведінки, "
                                 "розміри, відтінки й блимання з seed (той самий seed -- та сама сцена).")
        f.addRow("Розстановка", self.cb_place)
        self.sp_seed = QSpinBox()
        self.sp_seed.setRange(0, 99999)
        self.sp_seed.setValue(plan.distractor_seed if isinstance(plan.distractor_seed, int) else 5)
        f.addRow("Seed", self.sp_seed)
        self.cb_sel = QComboBox()
        for n in SELECTORS.names():
            self.cb_sel.addItem(SELECTORS.meta(n)["title"], n)
        self.cb_sel.setCurrentIndex(max(self.cb_sel.findData(plan.selector), 0))
        self.cb_sel.setToolTip("Вибір цілі серед кількох об'єктів (з відволікачами -- «Пам'ять про об'єкт»).")
        f.addRow("Вибір цілі", self.cb_sel)
        grid.addWidget(g, 1, 0)

        # Траєкторія
        g = QGroupBox("Рух цілі і траєкторія")
        f = QFormLayout(g)
        self.ed_speed = QLineEdit(", ".join(f"{x:g}" for x in plan.speeds))
        self.ed_speed.setToolTip("Середня лінійна швидкість цілі, м/с, через кому (0.2–30). C1 її не використовує.")
        f.addRow("Швидкість, м/с", self.ed_speed)
        self.ed_dist = QLineEdit(", ".join(f"{x:g}" for x in plan.distances))
        self.ed_dist.setToolTip("Середня відстань від установки до цілі, м, через кому (1–100).")
        f.addRow("Відстань, м", self.ed_dist)
        self.ed_height = QLineEdit(", ".join(f"{x:g}" for x in plan.heights))
        self.ed_height.setToolTip("Висота центру траєкторії над землею, м, через кому (2.5–50; камера на 1.2 м "
                                  "і нижче горизонту не опускається).")
        f.addRow("Висота, м", self.ed_height)
        grid.addWidget(g, 1, 1)

        # Прогін
        g = QGroupBox("Прогін")
        f = QFormLayout(g)
        self.sp_dur = QSpinBox()
        self.sp_dur.setRange(5, 600)
        self.sp_dur.setSuffix(" с")
        self.sp_dur.setValue(int(plan.duration_s))
        f.addRow("Тривалість одного прогону", self.sp_dur)
        self.sp_rep = QSpinBox()
        self.sp_rep.setRange(1, 20)
        self.sp_rep.setValue(plan.repeats)
        self.sp_rep.setToolTip("Скільки разів повторити кожну комбінацію (для статистики, парні порівняння за repeat).")
        f.addRow("Повторів", self.sp_rep)
        grid.addWidget(g, 2, 0, 1, 2)

        self.lb_info = QLabel()
        self.lb_info.setWordWrap(True)
        v.addWidget(self.lb_info)
        self.buttons = QDialogButtonBox()
        self.bt_run = self.buttons.addButton("▶  Запустити серію", QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.addButton("Скасувати", QDialogButtonBox.ButtonRole.RejectRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        v.addWidget(self.buttons)

        for w in (self.ed_distr, self.ed_speed, self.ed_dist, self.ed_height):
            w.textChanged.connect(self._update)
        for w in (self.sp_horizon, self.sp_seed, self.sp_dur, self.sp_rep):
            w.valueChanged.connect(self._update)
        for w in (self.cb_place, self.cb_sel):
            w.currentIndexChanged.connect(self._update)
        for w in (self.ls_scen, self.ls_pred):
            w.itemChanged.connect(self._update)
        self._plan = None
        self._update()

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
        """TestPlan з полів або ValueError з поясненням."""
        scen, pred = self._checked(self.ls_scen), self._checked(self.ls_pred)
        if not scen:
            raise ValueError("оберіть хоча б один сценарій")
        if not pred:
            raise ValueError("оберіть хоча б один предиктор")
        try:
            distr = _parse_list(self.ed_distr.text(), int, 0, MAX_DISTRACTORS)
        except ValueError as exc:
            raise ValueError(f"відволікачі: {exc}")
        out = {}
        for key, name, ed, lo, hi in (("speeds", "швидкість", self.ed_speed, 0.2, 30.0),
                                      ("distances", "відстань", self.ed_dist, 1.0, 100.0),
                                      ("heights", "висота", self.ed_height, 2.5, 50.0)):
            try:
                out[key] = _parse_list(ed.text(), float, lo, hi)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}")
        seed = self.sp_seed.value() if self.cb_place.currentData() == "random" else None
        return TestPlan(scenarios=scen, predictors=pred, distractors=distr, selector=self.cb_sel.currentData(),
                        distractor_seed=seed, horizon_s=self.sp_horizon.value() / 1000.0,
                        duration_s=float(self.sp_dur.value()), repeats=self.sp_rep.value(), **out)

    def _update(self, *_):
        self.sp_seed.setEnabled(self.cb_place.currentData() == "random")
        try:
            plan = self._build()
        except ValueError as exc:
            self._plan = None
            self.lb_info.setText(f"⚠ {exc}")
            self.bt_run.setEnabled(False)
            return
        n = len(plan.runs())
        m = plan.estimate_s() / 60
        warn = ""
        if max(plan.distractors) > 0 and plan.selector == "primary":
            warn = " · ⚠ з відволікачами варто обрати «Пам'ять про об'єкт»"
        self.lb_info.setText(f"Прогонів: <b>{n}</b> ({len(plan.scenarios)} сцен. × {len(plan.predictors)} предикт. × "
                             f"{len(plan.distractors)} × {len(plan.speeds)} × {len(plan.distances)} × "
                             f"{len(plan.heights)} × {plan.repeats} повт.) · орієнтовно <b>{m:.0f} хв</b> · "
                             f"серво: справжні, порт {self._port or '—'}{warn}")
        self._plan = plan
        self.bt_run.setEnabled(n > 0 and bool(self._port))

    def result_plan(self):
        return self._plan


# ------------------------------------------------------------------ серія у фоновому потоці
def make_series_worker(base_cls):
    """Клас робітника серії на основі PipelineWorker з gui.py (без циклічного імпорту)."""

    class SeriesWorker(base_cls):
        """Проганяє TestPlan: прогін за прогоном, той самий драйвер серво; потім метрики."""

        series_done = Signal(str)  # папка серії (після підрахунку метрик)

        def __init__(self, base_opts, plan: TestPlan, runs_dir="runs"):
            super().__init__(base_opts, log_dir=runs_dir)
            self.plan = plan
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.series_dir = os.path.join(runs_dir, f"test_{stamp}")
            self.done_runs = []
            self.total = len(plan.runs())
            self.current_text = "Тест: підготовка"  # плашка оглядової сцени

        def _run(self):
            from tracker.pipeline import build_pipeline
            error, driver = "", None
            try:
                os.makedirs(self.series_dir, exist_ok=True)
                with open(os.path.join(self.series_dir, "plan.json"), "w", encoding="utf-8") as fh:
                    json.dump(asdict(self.plan), fh, ensure_ascii=False, indent=2)
                base_sim = self.opts.sim_params
                for i, r in enumerate(self.plan.runs(), 1):
                    if self._stop.is_set():
                        break
                    sim = base_sim.with_(speed_m_s=r["speed"], distance_m=r["distance"], height_m=r["height"],
                                         distractors=r["distractors"], distractor_seed=self.plan.distractor_seed)
                    opts = replace(self.opts, source="sim", scenario=r["scenario"], predictor=r["predictor"],
                                   selector=r["selector"], horizon_s=self.plan.horizon_s, sim_params=sim,
                                   calibrate=self.opts.calibrate and driver is None, detector="red_blob",
                                   detector_params={}, camera_delay_s=None)
                    self.current_text = (f"Тест {i}/{self.total} · {r['scenario']} · "
                                         f"{PREDICTORS.meta(r['predictor'])['title']} · відволікачів "
                                         f"{r['distractors']} · {r['speed']:g} м/с · {r['distance']:g} м · "
                                         f"H {r['height']:g} м · повтор {r['repeat']}")
                    self.status.emit(f"Тест {i}/{self.total}: {r['scenario']} · {r['predictor']} · "
                                     f"відволікачів {r['distractors']} · {r['speed']:g} м/с · "
                                     f"{r['distance']:g} м · H {r['height']:g} м · повтор {r['repeat']}")
                    self.pipeline = build_pipeline(opts, log=lambda *_: None, driver=driver)
                    driver = self.pipeline.driver
                    meta = PREDICTORS.meta(r["predictor"])
                    cfg = run_config(self.pipeline, source="sim", driver=opts.driver,
                                     mode=meta.get("mode", "reactive"), horizon_s=opts.horizon_s,
                                     filter_name=meta.get("filter", "ema"), scenario=r["scenario"],
                                     repeat=r["repeat"], sim_params=sim, port=opts.port,
                                     duration_s=self.plan.duration_s, note=f"test {os.path.basename(self.series_dir)}",
                                     opts=opts)
                    cfg["test"] = dict(r, index=i, series=os.path.basename(self.series_dir))
                    self.logger = start_run_logging(self.pipeline, self.series_dir, cfg, run_name(i, r))
                    self.pipeline.home(details="старт")
                    self.pipeline.run(self._stop, on_frame=self._on_frame, duration=self.plan.duration_s)
                    finish_run_logging(self.pipeline, self.logger)
                    # Драйвер живе далі -- відв'язати від закритого запису до наступного прогону.
                    driver.sample_listener = driver.echo_listener = driver.event_listener = None
                    if not self._stop.is_set():
                        self.done_runs.append((self.logger.path, r))
                    self.logger = None
                    self.pipeline.camera.close()
            except Exception as exc:
                traceback.print_exc()
                error = f"{type(exc).__name__}: {exc}"
            finally:
                p = self.pipeline
                for action in ((lambda: p.home(wait=False, details="вихід")) if p is not None else None,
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
                    self.status.emit(f"Рахую метрики {len(self.done_runs)} прогонів…")
                    summarize_series(self.series_dir, self.done_runs)
                    self.series_done.emit(self.series_dir)
                except Exception as exc:
                    traceback.print_exc()
                    error = error or f"метрики: {type(exc).__name__}: {exc}"
            self.finished.emit(error)

    return SeriesWorker


# ------------------------------------------------------------------ метрики серії
def summarize_series(series_dir, done_runs):
    """Метрики кожного прогону -> summary.csv у папці серії; повертає DataFrame."""
    import pandas as pd
    from analysis.io import load_run
    from analysis.metrics import run_metrics

    rows = []
    for path, r in done_runs:
        res = run_metrics(load_run(path))
        s = res[0] if isinstance(res, tuple) else res
        row = {"run": os.path.basename(path), **r}
        row.update({k: s.get(k) for k, *_ in METRICS})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(series_dir, "summary.csv"), index=False, encoding="utf-8-sig")
    return df


def load_summary(series_dir):
    import pandas as pd
    return pd.read_csv(os.path.join(series_dir, "summary.csv"))


# ------------------------------------------------------------------ вікно результатів
class ResultsDialog(QDialog):
    """Зведення серії: таблиця за групою (середнє по прогонах) і таблиця всіх прогонів."""

    def __init__(self, parent, series_dir):
        super().__init__(parent)
        self.series_dir = series_dir
        self.df = load_summary(series_dir)
        self.setWindowTitle(f"Результати тесту: {os.path.basename(series_dir)}")
        self.resize(1100, 560)
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel(f"Прогонів: {len(self.df)} · папка: {series_dir}"))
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
        v.addLayout(top)

        tabs = QTabWidget()
        self.tb_group = QTableWidget()
        self.tb_runs = QTableWidget()
        tabs.addTab(self.tb_group, "Зведення за групою (середнє)")
        tabs.addTab(self.tb_runs, "Усі прогони")
        v.addWidget(tabs)
        hint = QLabel("Найкраще значення в кожній колонці -- жирним. Повний аналіз серії (гіпотези, графіки): "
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

    def _fill_group(self, *_):
        key = self.cb_group.currentData()
        cols = self._metric_cols()
        g = self.df.groupby(key, sort=False)
        agg = g[[k for k, *_ in cols]].mean(numeric_only=True)
        counts = g.size()
        head = [dict(FACTORS).get(key, key), "Прогонів"] + [t for _, t, _, _ in cols]
        best = {k: self._best(agg[k], hi) for k, _, _, hi in cols}
        rows = []
        for val, r in agg.iterrows():
            title = PREDICTORS.meta(val)["title"] if key == "predictor" and val in PREDICTORS else str(val)
            row = [(title, False), (str(int(counts[val])), False)]
            for k, _, fmt, _ in cols:
                x = r[k]
                row.append((self._fmt(fmt, x), best[k] is not None and x == best[k] and agg[k].nunique() > 1))
            rows.append(row)
        self._fill(self.tb_group, head, rows, best)

    def _fill_runs(self):
        cols = self._metric_cols()
        params = [k for k, _ in FACTORS if k in self.df] + ["repeat"]
        head = ["№"] + [dict(FACTORS).get(k, "Повтор") for k in params] + [t for _, t, _, _ in cols]
        rows = []
        for i, r in self.df.iterrows():
            row = [(str(i + 1), False)] + [(str(r[k]), False) for k in params]
            row += [(self._fmt(fmt, r[k]), False) for k, _, fmt, _ in cols]
            rows.append(row)
        self._fill(self.tb_runs, head, rows, {})

    def _open_viewer(self):
        viewer = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer.py")
        try:
            subprocess.Popen([sys.executable, viewer, self.series_dir])
        except OSError as exc:
            QMessageBox.warning(self, "Переглядач", f"Не вдалося запустити переглядач: {exc}")


__all__ = ["TestPlan", "TestDialog", "ResultsDialog", "make_series_worker", "summarize_series", "run_name"]
