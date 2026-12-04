"""Viewer tabs: "Summary", "Plots", "Tables", "Comparison", "Series"."""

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
    """Metric value for the table: the number of digits by units (as in xlsx)."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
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
    """matplotlib canvas with a toolbar (zoom, pan, save)."""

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


# ---------------------------------------------------------------- Summary
class SummaryTab(QWidget):
    """Parameters from config.json and runtime.json, metrics with units and explanations."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lb_source = _caption()
        self.lb_errors = QLabel()
        self.lb_errors.setObjectName("error")
        self.lb_errors.setWordWrap(True)
        self.lb_errors.hide()
        self.params = DataTable(show_filter=False)
        self.metrics = DataTable()
        self.metrics.view.setToolTip("Description of the metrics and formulas -- docs/METRICS.md, sections 4–6")
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(QLabel("Run parameters (config.json, runtime.json)"))
        lv.addWidget(self.params, 1)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(QLabel("Metrics (analysis.metrics.run_metrics)"))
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
        rows = [("Folder", run.path)] + key_params(run.config) + [("— runtime.json —", "")]
        rt = runtime_params(run.runtime)
        rows += rt or [("runtime.json", "missing (the run is not finished or identify.py)")]
        self.params.set_frame(pd.DataFrame(rows, columns=["Parameter", "Value"]).astype(str))
        m = [(name or key, fmt_metric(value, unit), unit, note, key)
             for key, name, value, unit, note in metric_rows(data.summary)]
        self.metrics.set_frame(pd.DataFrame(m, columns=["Metric", "Value", "Units", "Explanation", "Key"]))
        self.lb_source.setText(f"Metrics: {data.source}.  Files: "
                               + ", ".join(sorted(n for n in os.listdir(run.path)
                                                  if n.endswith((".csv", ".json")))))
        if data.errors:
            self.lb_errors.setText("Not everything was computed (possibly new columns from another branch): "
                                   + " | ".join(data.errors))
            self.lb_errors.show()
        else:
            self.lb_errors.hide()


# ---------------------------------------------------------------- Plots
class PlotsTab(QWidget):
    """Plots of one run with a choice of type and overlays of events and scenario phases."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = None
        self.cb_plot = QComboBox()
        self.cb_plot.setMinimumWidth(320)
        self.ch_events = QCheckBox("Events")
        self.ch_events.setChecked(True)
        self.ch_events.setToolTip("Vertical markers of events from events.csv (color -- event type)")
        self.ch_segments = QCheckBox("Scenario phases")
        self.ch_segments.setChecked(True)
        self.ch_segments.setToolTip("Shading of the truth.segment phases: C1 -- ω steps, C4 -- stops, C5 -- disappearance")
        self.ch_cmd = QCheckBox("Controller command")
        self.ch_cmd.setToolTip("On the angles plot: the controller setpoint cmd_p / cmd_t from frames.csv")
        self.bt_save = QPushButton("Save plot PNG/SVG…")
        self.bt_save.setToolTip("The same plot in the light theme: PNG 300 dpi and SVG for the report")
        self.lb_note = _caption()
        for w in (self.cb_plot,):
            w.currentIndexChanged.connect(lambda _: self.redraw())
        for ch in (self.ch_events, self.ch_segments, self.ch_cmd):
            ch.toggled.connect(lambda _: self.redraw())
        self.panel = PlotPanel()
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Plot:"))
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
    "angles": "φ_ref -- truth.csv, interpolated to t_cap; θ -- servo.csv (theta_*_meas by t_mcu_pc) at t_cap; "
              "φ, φ_pred -- frames.csv. Computation -- analysis.metrics.frame_errors.",
    "errors": "e -- angle on the sphere between the direction to the target φ_ref and the camera axis θ at t_cap (simulation only), "
              "e_x / e_y -- its components in the frame; e_img = √(α² + β²) from frames.csv; red band -- "
              "frames in the lost state (column lost, frame_errors; target outside the frame -- by truth.csv).",
    "servo": "cmd -- the controller setpoint (frames.csv, float), dots -- sent rounded commands (cmds.csv, "
             "t_cmd_sent), the setpoint on the MCU and the measured angle -- servo.csv by MCU time.",
    "latency": "τ_det = t_det_end − t_det_start, τ_proc = t_cmd_ready − t_det_end (frames.csv); τ_tx -- cmds.csv "
               "(analysis.latency.run_samples).",
    "flash": "τ_cap = t_cap_seen − t_flash (flash.csv, identify.py flash).",
    "steps": "τ_act = t_end − t_cmd, fit a + b·|Δθ| (analysis.latency.fit_actuation).",
}


# ---------------------------------------------------------------- Tables
class TablesTab(QWidget):
    """Each CSV of the run in a virtual table with sorting and filtering."""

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
        bar.addWidget(QLabel("File:"))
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
            self._frames[f"{name}.csv"] = known.get(name)  # None -- read on display
        if data.err is not None:
            self._frames["per-frame errors (frame_errors)"] = data.err
        for name, df in data.tables.items():
            if f"{name}.csv" not in self._frames:
                self._frames[f"{name} (computed)"] = df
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
                df = pd.DataFrame({"error": [str(exc)]})
            self._frames[name] = df
        self.table.set_frame(df)
        self.lb_note.setText(f"{df.shape[1]} columns. Description of the columns -- docs/METRICS.md, section 3."
                             if df.shape[1] else "The file is empty.")


# ---------------------------------------------------------------- Comparison
class CompareTab(QWidget):
    """Several selected runs: e(t), e_x(t), e_y(t) on one plot + a table of metrics."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.datas = []
        self.lb_info = _caption("Select several runs in the tree (Ctrl/Shift + click).")
        self.bt_save = QPushButton("Save plot PNG/SVG…")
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
            self.lb_info.setText(f"Runs selected: {len(self.datas)}. Table -- a row per run "
                                 "(all summary keys).")
        else:
            self.table.set_frame(pd.DataFrame())
            self.lb_info.setText("Select several runs in the tree (Ctrl/Shift + click).")


# ---------------------------------------------------------------- Series
class SeriesTab(QWidget):
    """Series report from _report/ (analyze.py all): hypotheses, tables, figures."""

    compute_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.series_dir = None
        self.lb_info = _caption("Choose a series (folder with runs) in the tree.")
        self.bt_compute = QPushButton("Compute now")
        self.bt_compute.setToolTip("Compute results / groups / comparisons / hypotheses in memory "
                                   "(no files are written; for _report/ -- python analyze.py all <series>)")
        self.bt_compute.clicked.connect(lambda: self.series_dir and self.compute_requested.emit(self.series_dir))
        self.bt_compute.hide()
        self.tabs = QTabWidget()
        self.md = QTextBrowser()
        self.md.setOpenExternalLinks(True)
        self.tables = {name: DataTable(digits=5) for name in ("results", "groups", "comparisons")}
        self.tabs.addTab(self.md, "Hypotheses")
        for name, w in self.tables.items():
            self.tabs.addTab(w, name)
        # Figures.
        fig = QWidget()
        self.lst_fig = QListWidget()
        self.lst_fig.setMaximumWidth(240)
        self.lst_fig.currentRowChanged.connect(self._show_figure)
        self.lb_img = ScaledImage()
        fl = QHBoxLayout(fig)
        fl.addWidget(self.lst_fig)
        fl.addWidget(self.lb_img, 1)
        self.tabs.addTab(fig, "Figures")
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
            self.lb_info.setText(f"Series: {series_dir}\nReport: {rep['dir']} (analyze.py all)")
            self.bt_compute.hide()
        else:
            self.lb_info.setText(f"Series: {series_dir}\nNo _report/ -- run "
                                 f"python analyze.py all \"{series_dir}\" or \"Compute now\".")
            self.bt_compute.show()
        self.show_tables({**rep["tables"], "markdown": rep["markdown"]}, rep["figures"])

    def show_tables(self, tabs, figures=()):
        md = tabs.get("markdown")
        self.md.setMarkdown(md or "_No hypotheses.md._")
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
            self.lb_img.set_image(None, "No figures (_report/figures).")

    def show_computed(self, tabs):
        self.lb_info.setText(f"Series: {self.series_dir}\nTables: {tabs.get('source')}")
        self.show_tables(tabs)

    def _show_figure(self, row):
        if 0 <= row < len(self._figures):
            self.lb_img.set_image(self._figures[row])


class ScaledImage(QLabel):
    """An image fitted to the widget size preserving the aspect ratio (rescaled on resize)."""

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
