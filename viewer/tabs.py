"""Вкладки переглядача: «Підсумок», «Графіки», «Таблиці», «Порівняння», «Серія»."""

import math
import os

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QListWidget, QPushButton, QSizePolicy,
                               QSplitter, QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

from analysis.runinfo import (UNIT_FORMATS, key_params, metric_rows, read_report, runtime_params,
                              summaries_table)

from . import charts
from .style import DARK
from .table_model import DataTable


def fmt_metric(value, unit):
    """Значення метрики для таблиці: кількість знаків за одиницями (як у xlsx)."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "так" if value else "ні"
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return "—"
        fmt = UNIT_FORMATS.get(unit)
        if fmt:
            decimals = len(fmt.split(".")[1]) if "." in fmt else 0
            return f"{value:.{decimals}f}"
        return f"{value:.4g}"
    return str(value)


def _caption(text=""):
    lb = QLabel(text)
    lb.setObjectName("caption")
    lb.setWordWrap(True)
    lb.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lb


class PlotPanel(QWidget):
    """Полотно matplotlib з панеллю інструментів (зум, зсув, збереження)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(8, 6))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setIconSize(QSize(18, 18))
        self.toolbar.setStyleSheet("QToolButton { padding: 3px; }")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)

    def draw(self, func, data, opts):
        msg = charts.render(self.figure, func, data, DARK, opts)
        self.canvas.draw_idle()
        return msg


# ---------------------------------------------------------------- Підсумок
class SummaryTab(QWidget):
    """Параметри з config.json і runtime.json, метрики з одиницями і поясненнями."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lb_source = _caption()
        self.lb_errors = QLabel()
        self.lb_errors.setObjectName("error")
        self.lb_errors.setWordWrap(True)
        self.lb_errors.hide()
        self.params = DataTable(show_filter=False)
        self.metrics = DataTable()
        self.metrics.view.setToolTip("Опис метрик і формул -- docs/METRICS.md, розділи 4–6")
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(QLabel("Параметри прогону (config.json, runtime.json)"))
        lv.addWidget(self.params, 1)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(QLabel("Метрики (analysis.metrics.run_metrics)"))
        rv.addWidget(self.metrics, 1)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([420, 760])
        lay = QVBoxLayout(self)
        lay.addWidget(self.lb_source)
        lay.addWidget(self.lb_errors)
        lay.addWidget(split, 1)

    def set_data(self, data):
        run = data.run
        rows = [("Папка", run.path)] + key_params(run.config) + [("— runtime.json —", "")]
        rt = runtime_params(run.runtime)
        rows += rt or [("runtime.json", "немає (прогін не завершено або identify.py)")]
        self.params.set_frame(pd.DataFrame(rows, columns=["Параметр", "Значення"]).astype(str))
        m = [(name or key, fmt_metric(value, unit), unit, note, key)
             for key, name, value, unit, note in metric_rows(data.summary)]
        self.metrics.set_frame(pd.DataFrame(m, columns=["Метрика", "Значення", "Одиниці", "Пояснення", "Ключ"]))
        self.lb_source.setText(f"Метрики: {data.source}.  Файли: "
                               + ", ".join(sorted(n for n in os.listdir(run.path)
                                                  if n.endswith((".csv", ".json")))))
        if data.errors:
            self.lb_errors.setText("Не все пораховано (можливо, нові колонки з іншої гілки): "
                                   + " | ".join(data.errors))
            self.lb_errors.show()
        else:
            self.lb_errors.hide()


# ---------------------------------------------------------------- Графіки
class PlotsTab(QWidget):
    """Графіки одного прогону з вибором типу і накладками подій та фаз сценарію."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = None
        self.cb_plot = QComboBox()
        self.cb_plot.setMinimumWidth(320)
        self.ch_events = QCheckBox("Події")
        self.ch_events.setChecked(True)
        self.ch_events.setToolTip("Вертикальні позначки подій з events.csv (колір -- тип події)")
        self.ch_segments = QCheckBox("Фази сценарію")
        self.ch_segments.setChecked(True)
        self.ch_segments.setToolTip("Тонування фаз truth.segment: С1 -- ступені ω, С4 -- зупинки, С5 -- зникнення")
        self.ch_cmd = QCheckBox("Команда регулятора")
        self.ch_cmd.setToolTip("На графіку кутів: завдання регулятора cmd_p / cmd_t з frames.csv")
        self.bt_save = QPushButton("Зберегти графік PNG/SVG…")
        self.bt_save.setToolTip("Той самий графік у світлій темі: PNG 300 dpi і SVG для звіту")
        self.lb_note = _caption()
        for w in (self.cb_plot,):
            w.currentIndexChanged.connect(lambda _: self.redraw())
        for ch in (self.ch_events, self.ch_segments, self.ch_cmd):
            ch.toggled.connect(lambda _: self.redraw())
        self.panel = PlotPanel()
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Графік:"))
        bar.addWidget(self.cb_plot)
        bar.addWidget(self.ch_events)
        bar.addWidget(self.ch_segments)
        bar.addWidget(self.ch_cmd)
        bar.addStretch(1)
        bar.addWidget(self.bt_save)
        lay = QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(self.panel, 1)
        lay.addWidget(self.lb_note)

    def options(self):
        return {"events": self.ch_events.isChecked(), "segments": self.ch_segments.isChecked(),
                "cmd": self.ch_cmd.isChecked()}

    def set_data(self, data):
        self.data = data
        key = self.cb_plot.currentData()
        self.cb_plot.blockSignals(True)
        self.cb_plot.clear()
        for k, title, _ in charts.plots_for(data):
            self.cb_plot.addItem(title, k)
        idx = self.cb_plot.findData(key)
        self.cb_plot.setCurrentIndex(max(0, idx))
        self.cb_plot.blockSignals(False)
        self.redraw()

    def current_func(self):
        key = self.cb_plot.currentData()
        for k, _, func in charts.RUN_PLOTS:
            if k == key:
                return func
        return None

    def select_plot(self, key):
        idx = self.cb_plot.findData(key)
        if idx >= 0:
            self.cb_plot.setCurrentIndex(idx)

    def redraw(self):
        self.ch_cmd.setEnabled(self.cb_plot.currentData() == "angles")
        func = self.current_func()
        if self.data is None or func is None:
            return
        msg = self.panel.draw(func, self.data, self.options())
        self.lb_note.setText(msg or _PLOT_NOTES.get(self.cb_plot.currentData(), ""))


_PLOT_NOTES = {
    "angles": "φ_ref -- truth.csv, інтерпольовано на t_cap; θ -- servo.csv (theta_*_meas за t_mcu_pc) на t_cap; "
              "φ, φ_pred -- frames.csv. Розрахунок -- analysis.metrics.frame_errors.",
    "errors": "e -- кут по сфері між напрямом на ціль φ_ref і віссю камери θ на t_cap (лише симуляція), "
              "e_x / e_y -- його складові в кадрі; e_img = √(α² + β²) з frames.csv; червона смуга -- "
              "кадри у стані втрати (колонка lost, frame_errors; ціль поза кадром -- за truth.csv).",
    "servo": "cmd -- завдання регулятора (frames.csv, дійсне), точки -- надіслані округлені команди (cmds.csv, "
             "t_cmd_sent), уставка на МК і виміряний кут -- servo.csv за часом МК.",
    "latency": "τ_det = t_det_end − t_det_start, τ_proc = t_cmd_ready − t_det_end (frames.csv); τ_tx -- cmds.csv "
               "(analysis.latency.run_samples).",
    "flash": "τ_cap = t_cap_seen − t_flash (flash.csv, identify.py flash).",
    "steps": "τ_act = t_end − t_cmd, апроксимація a + b·|Δθ| (analysis.latency.fit_actuation).",
}


# ---------------------------------------------------------------- Таблиці
class TablesTab(QWidget):
    """Кожен CSV прогону у віртуальній таблиці з сортуванням і фільтром."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = None
        self._frames = {}
        self.cb_table = QComboBox()
        self.cb_table.setMinimumWidth(260)
        self.cb_table.currentIndexChanged.connect(self._show)
        self.table = DataTable()
        self.lb_note = _caption()
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Файл:"))
        bar.addWidget(self.cb_table)
        bar.addWidget(self.lb_note, 1)
        lay = QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(self.table, 1)

    def set_data(self, data):
        self.data = data
        run = data.run
        cur = self.cb_table.currentData()
        self._frames = {}
        known = {"frames": run.frames, "servo": run.servo, "truth": run.truth, "events": run.events,
                 "cmds": run.cmds, **run.extra}
        for name in sorted(n[:-4] for n in os.listdir(run.path) if n.lower().endswith(".csv")):
            self._frames[f"{name}.csv"] = known.get(name)  # None -- прочитати при показі
        if data.err is not None:
            self._frames["похибки по кадрах (frame_errors)"] = data.err
        for name, df in data.tables.items():
            if f"{name}.csv" not in self._frames:
                self._frames[f"{name} (пораховано)"] = df
        self.cb_table.blockSignals(True)
        self.cb_table.clear()
        for name in self._frames:
            self.cb_table.addItem(name, name)
        self.cb_table.setCurrentIndex(max(0, self.cb_table.findData(cur)))
        self.cb_table.blockSignals(False)
        self._show()

    def select_table(self, name):
        idx = self.cb_table.findData(name)
        if idx >= 0:
            self.cb_table.setCurrentIndex(idx)

    def _show(self, *_):
        name = self.cb_table.currentData()
        if self.data is None or name is None:
            self.table.set_frame(pd.DataFrame())
            return
        df = self._frames.get(name)
        if df is None:
            p = os.path.join(self.data.path, name)
            try:
                df = pd.read_csv(p) if os.path.getsize(p) > 0 else pd.DataFrame()
            except (OSError, ValueError, pd.errors.EmptyDataError) as exc:
                df = pd.DataFrame({"помилка": [str(exc)]})
            self._frames[name] = df
        self.table.set_frame(df)
        self.lb_note.setText(f"{df.shape[1]} колонок. Опис колонок -- docs/METRICS.md, розділ 3."
                             if df.shape[1] else "Файл порожній.")


# ---------------------------------------------------------------- Порівняння
class CompareTab(QWidget):
    """Кілька обраних прогонів: e(t), e_x(t), e_y(t) на одному графіку + таблиця метрик."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.datas = []
        self.lb_info = _caption("Оберіть у дереві кілька прогонів (Ctrl/Shift + клік).")
        self.bt_save = QPushButton("Зберегти графік PNG/SVG…")
        self.panel = PlotPanel()
        self.table = DataTable(digits=5)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.panel)
        split.addWidget(self.table)
        split.setSizes([520, 260])
        bar = QHBoxLayout()
        bar.addWidget(self.lb_info, 1)
        bar.addWidget(self.bt_save)
        lay = QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(split, 1)

    def set_datas(self, datas):
        self.datas = list(datas)
        self.panel.draw(charts.draw_compare, self.datas, {})
        if self.datas:
            table = summaries_table(self.datas)
            self.table.set_frame(table)
            self.lb_info.setText(f"Обрано прогонів: {len(self.datas)}. Таблиця -- рядок на прогін "
                                 "(усі ключі summary).")
        else:
            self.table.set_frame(pd.DataFrame())
            self.lb_info.setText("Оберіть у дереві кілька прогонів (Ctrl/Shift + клік).")


# ---------------------------------------------------------------- Серія
class SeriesTab(QWidget):
    """Звіт серії з _report/ (analyze.py all): гіпотези, таблиці, рисунки."""

    compute_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.series_dir = None
        self.lb_info = _caption("Оберіть серію (папку з прогонами) у дереві.")
        self.bt_compute = QPushButton("Порахувати зараз")
        self.bt_compute.setToolTip("Порахувати results / groups / comparisons / гіпотези в пам'яті "
                                   "(файли не пишуться; для _report/ -- python analyze.py all <серія>)")
        self.bt_compute.clicked.connect(lambda: self.series_dir and self.compute_requested.emit(self.series_dir))
        self.bt_compute.hide()
        self.tabs = QTabWidget()
        self.md = QTextBrowser()
        self.md.setOpenExternalLinks(True)
        self.tables = {name: DataTable(digits=5) for name in ("results", "groups", "comparisons")}
        self.tabs.addTab(self.md, "Гіпотези")
        for name, w in self.tables.items():
            self.tabs.addTab(w, name)
        # Рисунки.
        fig = QWidget()
        self.lst_fig = QListWidget()
        self.lst_fig.setMaximumWidth(240)
        self.lst_fig.currentRowChanged.connect(self._show_figure)
        self.lb_img = ScaledImage()
        fl = QHBoxLayout(fig)
        fl.addWidget(self.lst_fig)
        fl.addWidget(self.lb_img, 1)
        self.tabs.addTab(fig, "Рисунки")
        self._figures = []
        bar = QHBoxLayout()
        bar.addWidget(self.lb_info, 1)
        bar.addWidget(self.bt_compute)
        lay = QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(self.tabs, 1)

    def set_series(self, series_dir):
        self.series_dir = series_dir
        rep = read_report(series_dir)
        if rep["tables"] or rep["markdown"]:
            self.lb_info.setText(f"Серія: {series_dir}\nЗвіт: {rep['dir']} (analyze.py all)")
            self.bt_compute.hide()
        else:
            self.lb_info.setText(f"Серія: {series_dir}\nНемає _report/ -- запустіть "
                                 f"python analyze.py all \"{series_dir}\" або «Порахувати зараз».")
            self.bt_compute.show()
        self.show_tables({**rep["tables"], "markdown": rep["markdown"]}, rep["figures"])

    def show_tables(self, tabs, figures=()):
        md = tabs.get("markdown")
        self.md.setMarkdown(md or "_Немає hypotheses.md._")
        for name, w in self.tables.items():
            df = tabs.get(name)
            w.set_frame(df if isinstance(df, pd.DataFrame) else pd.DataFrame())
        self._figures = list(figures)
        self.lst_fig.clear()
        for p in self._figures:
            self.lst_fig.addItem(os.path.splitext(os.path.basename(p))[0])
        if self._figures:
            self.lst_fig.setCurrentRow(0)
        else:
            self.lb_img.set_image(None, "Рисунків немає (_report/figures).")

    def show_computed(self, tabs):
        self.lb_info.setText(f"Серія: {self.series_dir}\nТаблиці: {tabs.get('source')}")
        self.show_tables(tabs)

    def _show_figure(self, row):
        if 0 <= row < len(self._figures):
            self.lb_img.set_image(self._figures[row])


class ScaledImage(QLabel):
    """Картинка, вписана в розмір віджета зі збереженням пропорцій (перемасштабовується при зміні розміру)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setStyleSheet("background: white; border-radius: 6px; color: #555;")

    def set_image(self, path, text=""):
        self._pixmap = QPixmap(path) if path else None
        if self._pixmap is None:
            self.setPixmap(QPixmap())
            self.setText(text)
        else:
            self.setToolTip(path)
            self._rescale()

    def _rescale(self):
        if self._pixmap is not None and not self._pixmap.isNull():
            self.setPixmap(self._pixmap.scaled(self.size() * 0.98, Qt.AspectRatioMode.KeepAspectRatio,
                                               Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()
