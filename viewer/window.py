"""Main window of the viewer: tree of runs on the left, tabs on the right, export."""

import os
import threading
import traceback

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QFileDialog, QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QSizePolicy, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from analysis import export
from analysis.runinfo import load_run_data

from . import charts
from .style import LIGHT
from .tabs import CompareTab, PlotsTab, SeriesTab, SummaryTab, TablesTab
from .tree import RunTree


class Job(QObject):
    """A long action (export, series computation) in a background thread with signals to the GUI."""

    progress = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self._func, self._args, self._kwargs = func, args, kwargs

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            res = self._func(*self._args, progress=self.progress.emit, **self._kwargs)
            self.done.emit(res)
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MainWindow(QMainWindow):
    def __init__(self, runs_dir="runs"):
        super().__init__()
        self.setWindowTitle("Run viewer — pan-tilt tracking")
        self.resize(1500, 900)
        self._cache = {}
        self._jobs = []
        self.current_run = None  # RunData
        self.current_series = None
        self._selected = []
        self._compare_dirty = False

        # Left panel.
        self.tree = RunTree()
        self.lb_root = QLabel()
        self.lb_root.setObjectName("caption")
        self.lb_root.setWordWrap(True)
        # A long path without spaces must not widen the left panel.
        self.lb_root.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bt_open = QPushButton("Open folder…")
        bt_open.setToolTip("Choose the runs/ folder or a series")
        bt_open.clicked.connect(self.choose_dir)
        bt_refresh = QPushButton("Refresh")
        bt_refresh.setToolTip("Rescan the folder and reread the runs (new files, summary.json)")
        bt_refresh.clicked.connect(self.refresh)
        top = QHBoxLayout()
        top.addWidget(bt_open, 1)
        top.addWidget(bt_refresh)

        self.bt_exp_run = QPushButton("Export run to Excel…")
        self.bt_exp_run.setObjectName("accent")
        self.bt_exp_run.setToolTip("Current run -> .xlsx: summary, configuration, charts, every CSV")
        self.bt_exp_series = QPushButton("Export series…")
        self.bt_exp_series.setToolTip("Series (current folder or the folder of the current run) -> .xlsx: results, "
                                      "groups, comparisons, hypotheses")
        self.bt_exp_sel = QPushButton("Export selected runs…")
        self.bt_exp_sel.setToolTip("Summary table of metrics of the runs selected in the tree -> .xlsx")
        self.bt_save_fig = QPushButton("Save plot PNG/SVG…")
        self.bt_save_fig.setToolTip("Plot from the \"Plots\" or \"Comparison\" tab in the light theme (PNG 300 dpi + SVG)")
        self.bt_exp_run.clicked.connect(self.export_run)
        self.bt_exp_series.clicked.connect(self.export_series)
        self.bt_exp_sel.clicked.connect(self.export_selected)
        self.bt_save_fig.clicked.connect(self.save_figure)
        grp = QGroupBox("Export")
        gl = QVBoxLayout(grp)
        for b in (self.bt_exp_run, self.bt_exp_series, self.bt_exp_sel, self.bt_save_fig):
            gl.addWidget(b)

        left = QWidget()
        left.setObjectName("panel")
        lv = QVBoxLayout(left)
        lv.addLayout(top)
        lv.addWidget(self.lb_root)
        lv.addWidget(self.tree, 1)
        lv.addWidget(grp)

        # On the right -- tabs.
        self.lb_title = QLabel("Choose a run in the tree")
        self.lb_title.setObjectName("title")
        self.lb_title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.tabs = QTabWidget()
        self.summary_tab = SummaryTab()
        self.plots_tab = PlotsTab()
        self.tables_tab = TablesTab()
        self.compare_tab = CompareTab()
        self.series_tab = SeriesTab()
        self.tabs.addTab(self.summary_tab, "Summary")
        self.tabs.addTab(self.plots_tab, "Plots")
        self.tabs.addTab(self.tables_tab, "Tables")
        self.tabs.addTab(self.compare_tab, "Comparison")
        self.tabs.addTab(self.series_tab, "Series")
        self.tabs.currentChanged.connect(self._on_tab)
        self.plots_tab.bt_save.clicked.connect(self.save_figure)
        self.compare_tab.bt_save.clicked.connect(self.save_figure)
        self.series_tab.compute_requested.connect(self.compute_series)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.addWidget(self.lb_title)
        rv.addWidget(self.tabs, 1)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([480, 1020])
        self.setCentralWidget(split)

        self.tree.current_changed.connect(self._on_current)
        self.tree.selection_changed.connect(self._on_selection)
        self._update_buttons()
        self.open_dir(runs_dir)

    # ------------------------------------------------------------ folder
    def open_dir(self, path):
        self.runs_dir = os.path.abspath(path)
        self.lb_root.setText(self.runs_dir)
        self._cache.clear()
        self.tree.load(self.runs_dir)
        self.statusBar().showMessage(self.tree.lb_count.text(), 5000)

    def choose_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with runs", self.runs_dir)
        if d:
            self.open_dir(d)

    def refresh(self):
        cur = self.tree.current_path()
        self._cache.clear()
        self.tree.load(self.runs_dir)
        if cur:
            self.tree.select_path(cur)
            self._on_current(cur, self.tree.current_kind())

    # ------------------------------------------------------------ data
    def run_data(self, path):
        """RunData from the cache or loaded (metrics -- summary.json or run_metrics)."""
        if path not in self._cache:
            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self.statusBar().showMessage(f"Loading {os.path.basename(path)}…")
                QGuiApplication.processEvents()
                self._cache[path] = load_run_data(path)
            finally:
                QGuiApplication.restoreOverrideCursor()
                self.statusBar().clearMessage()
        return self._cache[path]

    def _on_current(self, path, kind):
        if not path:
            return
        if kind == "run":
            try:
                data = self.run_data(path)
            except Exception as exc:
                traceback.print_exc()
                QMessageBox.warning(self, "Error", f"Failed to read the run:\n{type(exc).__name__}: {exc}")
                return
            self.current_run = data
            self.current_series = os.path.dirname(os.path.normpath(path))
            self.lb_title.setText(data.run.run_id)
            self.summary_tab.set_data(data)
            self.plots_tab.set_data(data)
            self.tables_tab.set_data(data)
            if self.tabs.currentWidget() is self.series_tab:
                self.tabs.setCurrentWidget(self.summary_tab)
        else:
            self.current_series = path
            self.lb_title.setText(f"Series: {os.path.basename(os.path.normpath(path))}")
            self.tabs.setCurrentWidget(self.series_tab)
        self.series_tab.set_series(self.current_series)
        self._update_buttons()

    def _on_selection(self, paths):
        self._selected = paths
        self._compare_dirty = True
        if self.tabs.currentWidget() is self.compare_tab:
            self._update_compare()
        self._update_buttons()

    def _on_tab(self, _):
        if self.tabs.currentWidget() is self.compare_tab and self._compare_dirty:
            self._update_compare()

    def _update_compare(self):
        datas = []
        for p in self._selected:
            try:
                datas.append(self.run_data(p))
            except Exception as exc:
                self.statusBar().showMessage(f"{os.path.basename(p)}: {exc}", 8000)
        self.compare_tab.set_datas(datas)
        self._compare_dirty = False

    def _update_buttons(self):
        busy = bool(self._jobs)
        self.bt_exp_run.setEnabled(self.current_run is not None and not busy)
        self.bt_exp_series.setEnabled(self.current_series is not None and not busy)
        self.bt_exp_sel.setEnabled(bool(self._selected) and not busy)

    # ------------------------------------------------------------ export
    def _ask_xlsx(self, title, default):
        path, _ = QFileDialog.getSaveFileName(self, title, default, "Excel workbook (*.xlsx)")
        if path and not path.lower().endswith(".xlsx"):
            path += ".xlsx"
        return path

    def _start_job(self, title, func, *args, **kwargs):
        job = Job(func, *args, **kwargs)
        self._jobs.append(job)
        job.progress.connect(lambda msg: self.statusBar().showMessage(f"{title}: {msg}"))
        job.done.connect(lambda res: self._job_done(job, title, res))
        job.failed.connect(lambda msg: self._job_failed(job, title, msg))
        self._update_buttons()
        self.statusBar().showMessage(f"{title}…")
        job.start()
        return job

    def _job_finished(self, job):
        if job in self._jobs:
            self._jobs.remove(job)
        self._update_buttons()

    def _job_done(self, job, title, res):
        self._job_finished(job)
        if isinstance(res, str):
            size = os.path.getsize(res) / 1024 if os.path.exists(res) else 0
            self.statusBar().showMessage(f"{title}: saved {res} ({size:.0f} KB)", 15000)
        else:
            self.statusBar().showMessage(f"{title}: done", 8000)
        self.last_result = res

    def _job_failed(self, job, title, msg):
        self._job_finished(job)
        self.statusBar().showMessage(f"{title}: error", 10000)
        QMessageBox.warning(self, title, msg)

    def export_run(self, out=None):
        if self.current_run is None:
            return None
        path = self.current_run.path
        out = out or self._ask_xlsx("Export run to Excel", export.default_out(path))
        if out:
            return self._start_job("Export run", export.export_run, path, out, data=self.current_run)
        return None

    def export_series(self, out=None):
        if self.current_series is None:
            return None
        out = out or self._ask_xlsx("Export series to Excel", export.default_out(self.current_series, "_series"))
        if out:
            return self._start_job("Export series", export.export_series, self.current_series, out)
        return None

    def export_selected(self, out=None):
        if not self._selected:
            return None
        default = os.path.join(self.runs_dir, "selected_runs.xlsx")
        out = out or self._ask_xlsx("Export selected runs", default)
        if out:
            datas = [self.run_data(p) for p in self._selected]
            return self._start_job("Export selected", export.export_runs_summary, self._selected, out, datas=datas)
        return None

    def compute_series(self, series_dir):
        job = self._start_job("Series computation", export.series_tables, series_dir)
        job.done.connect(lambda tabs: self.series_tab.show_computed(tabs)
                         if series_dir == self.series_tab.series_dir else None)
        return job

    def save_figure(self, base=None):
        """Current plot (Plots or Comparison) in the light theme -> PNG 300 dpi + SVG."""
        if self.tabs.currentWidget() is self.compare_tab:
            func, data, opts, name = charts.draw_compare, self.compare_tab.datas, {}, "comparison"
            if not data:
                return None
            start_dir = self.runs_dir
        else:
            if self.current_run is None:
                return None
            if self.tabs.currentWidget() is not self.plots_tab:
                self.tabs.setCurrentWidget(self.plots_tab)
            func, data, opts = self.plots_tab.current_func(), self.current_run, self.plots_tab.options()
            name = f"{self.current_run.run.run_id}_{self.plots_tab.cb_plot.currentData()}"
            start_dir = self.current_run.path
        if base is None:
            path, _ = QFileDialog.getSaveFileName(self, "Save plot", os.path.join(start_dir, f"{name}.png"),
                                                  "PNG + SVG (*.png)")
            if not path:
                return None
            base = os.path.splitext(path)[0]
        paths = charts.export_figure(func, data, LIGHT, opts, base)
        self.statusBar().showMessage("Saved: " + ", ".join(paths), 15000)
        return paths
