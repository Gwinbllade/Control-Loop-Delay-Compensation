"""runs/ tree: series and runs, filter by scenario, mode, filter, date, search."""

import os

from PySide6.QtCore import QDate, QItemSelectionModel, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDateEdit, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
                               QWidget)

from analysis.runinfo import iter_runs, scan_runs

ANY = "all"
PATH_ROLE = Qt.ItemDataRole.UserRole
KIND_ROLE = Qt.ItemDataRole.UserRole + 1
COLUMNS = ("Run / series", "Scenario", "Mode", "Filter", "Date", "Frames")


class RunTree(QWidget):
    """Tree of runs with filters. Signals: the current node changed, the set of selected ones changed."""

    current_changed = Signal(str, str)  # path, "run" | "series"
    selection_changed = Signal(list)  # paths of the selected runs

    def __init__(self, parent=None):
        super().__init__(parent)
        self.root_dir = None
        self._root = None

        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("Search by name, scenario, mode…")
        self.ed_search.setClearButtonEnabled(True)
        self.cb_scenario = QComboBox()
        self.cb_mode = QComboBox()
        self.cb_filter = QComboBox()
        for cb, tip in ((self.cb_scenario, "Scenario (config.json: scenario)"),
                        (self.cb_mode, "Aiming mode (config.json: mode)"),
                        (self.cb_filter, "Predictor filter (config.json: filter.name)")):
            cb.setToolTip(tip)
            cb.currentIndexChanged.connect(self._apply_filter)
        self.ch_date = QCheckBox("Date from")
        self.ch_date.setToolTip("Filter by the run start date (config.json: started)")
        self.de_from = QDateEdit()
        self.de_to = QDateEdit()
        for de in (self.de_from, self.de_to):
            de.setCalendarPopup(True)
            de.setMaximumWidth(130)
            de.setDisplayFormat("yyyy-MM-dd")
            de.setDate(QDate.currentDate())
            de.setEnabled(False)
            de.dateChanged.connect(self._apply_filter)
        self.ch_date.toggled.connect(self._on_date_toggled)
        self.ed_search.textChanged.connect(self._apply_filter)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(len(COLUMNS))
        self.tree.setHeaderLabels(COLUMNS)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.tree.setToolTip("Click -- open a run or a series. Ctrl/Shift + click -- several runs "
                             "for the \"Comparison\" tab.")
        hh = self.tree.header()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        hh.resizeSection(0, 260)
        for i in range(1, len(COLUMNS)):
            hh.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.currentItemChanged.connect(self._on_current)
        self.tree.itemSelectionChanged.connect(self._on_selection)
        self.lb_count = QLabel()
        self.lb_count.setObjectName("caption")

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(self.ed_search, 0, 0, 1, 4)
        grid.addWidget(QLabel("Scenario"), 1, 0)
        grid.addWidget(self.cb_scenario, 1, 1)
        grid.addWidget(QLabel("Mode"), 1, 2)
        grid.addWidget(self.cb_mode, 1, 3)
        grid.addWidget(QLabel("Filter"), 2, 0)
        grid.addWidget(self.cb_filter, 2, 1)
        dates = QHBoxLayout()
        dates.addWidget(self.ch_date)
        dates.addWidget(self.de_from)
        dates.addWidget(QLabel("to"))
        dates.addWidget(self.de_to)
        grid.addLayout(dates, 3, 0, 1, 4)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(grid)
        lay.addWidget(self.tree, 1)
        lay.addWidget(self.lb_count)

    # ------------------------------------------------------------ data
    def load(self, root_dir):
        """Scans root_dir and builds the tree; keeps the selection if the paths remain."""
        self.root_dir = os.path.normpath(root_dir)
        current = self.current_path()
        selected = set(self.selected_runs())
        self._root = scan_runs(self.root_dir) if os.path.isdir(self.root_dir) else None
        self.tree.setSortingEnabled(False)
        self.tree.clear()
        if self._root is None:
            self.lb_count.setText(f"No folder: {self.root_dir}")
            return
        self._fill_combos()
        top = self._make_item(self._root, is_root=True)
        self.tree.addTopLevelItem(top)
        top.setExpanded(True)
        for i in range(top.childCount()):
            top.child(i).setExpanded(True)
        self.tree.setSortingEnabled(True)
        self._apply_filter()
        # Restoring the selection.
        for item in self._iter_items():
            p = item.data(0, PATH_ROLE)
            if p in selected:
                item.setSelected(True)
            if p == current:
                self.tree.setCurrentItem(item, 0, QItemSelectionModel.SelectionFlag.NoUpdate)

    def _make_item(self, node, is_root=False):
        info = node.info
        if node.kind == "run":
            started = (info.get("started") or "").replace("T", " ")
            frames = info.get("frames")
            cols = [node.name, str(info.get("scenario") or ""), str(info.get("mode") or ""),
                    str(info.get("filter") or ""), started, "" if frames is None else str(frames)]
        else:
            n = sum(1 for _ in iter_runs(node))
            label = node.name
            cols = [label, "", "", "", "", f"{n} runs"]
        item = _SortItem(cols)
        item.setData(0, PATH_ROLE, node.path)
        item.setData(0, KIND_ROLE, node.kind)
        item.setData(0, Qt.ItemDataRole.UserRole + 2, info)
        if node.kind == "series":
            f = item.font(0)
            f.setBold(True)
            item.setFont(0, f)
            item.setForeground(0, QBrush(QColor("#8fb4ff")))
            tip = node.path + ("\n_report/ present (analyze.py all)" if info.get("has_report") else "")
            item.setToolTip(0, tip)
        else:
            if not info.get("complete"):
                item.setForeground(0, QBrush(QColor("#ffb86b")))
                item.setToolTip(0, node.path + "\nNo runtime.json: the run is not finished or identify.py")
            else:
                item.setToolTip(0, node.path)
        for ch in node.children:
            item.addChild(self._make_item(ch))
        return item

    def _fill_combos(self):
        runs = list(iter_runs(self._root))
        for cb, key in ((self.cb_scenario, "scenario"), (self.cb_mode, "mode"), (self.cb_filter, "filter")):
            cur = cb.currentText()
            values = sorted({str(r.info.get(key)) for r in runs if r.info.get(key)})
            cb.blockSignals(True)
            cb.clear()
            cb.addItem(ANY)
            cb.addItems(values)
            cb.setCurrentIndex(max(0, cb.findText(cur)))
            cb.blockSignals(False)
        dates = sorted(r.info.get("started", "")[:10] for r in runs if r.info.get("started"))
        if dates and not self.ch_date.isChecked():
            self.de_from.setDate(QDate.fromString(dates[0], "yyyy-MM-dd"))
            self.de_to.setDate(QDate.fromString(dates[-1], "yyyy-MM-dd"))

    # ------------------------------------------------------------ filter
    def _on_date_toggled(self, on):
        self.de_from.setEnabled(on)
        self.de_to.setEnabled(on)
        self._apply_filter()

    def _matches(self, info, name):
        text = self.ed_search.text().strip().lower()
        if text:
            hay = " ".join(str(x) for x in (name, info.get("scenario"), info.get("mode"), info.get("filter"),
                                            info.get("detector"), info.get("started"))).lower()
            if not all(word in hay for word in text.split()):
                return False
        for cb, key in ((self.cb_scenario, "scenario"), (self.cb_mode, "mode"), (self.cb_filter, "filter")):
            if cb.currentText() not in ("", ANY) and str(info.get(key) or "") != cb.currentText():
                return False
        if self.ch_date.isChecked():
            day = (info.get("started") or "")[:10]
            lo = self.de_from.date().toString("yyyy-MM-dd")
            hi = self.de_to.date().toString("yyyy-MM-dd")
            if not day or not (lo <= day <= hi):
                return False
        return True

    def _apply_filter(self, *_):
        shown = total = 0

        def visit(item):
            nonlocal shown, total
            if item.data(0, KIND_ROLE) == "run":
                total += 1
                ok = self._matches(item.data(0, Qt.ItemDataRole.UserRole + 2) or {}, item.text(0))
                item.setHidden(not ok)
                shown += ok
                return ok
            any_child = False
            for i in range(item.childCount()):
                any_child |= visit(item.child(i))
            item.setHidden(not any_child and item.parent() is not None)
            return any_child

        for i in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(i))
        self.lb_count.setText(f"Runs: {shown} of {total}" if shown != total else f"Runs: {total}")

    # ------------------------------------------------------------ selection
    def _iter_items(self):
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            yield item
            stack.extend(item.child(i) for i in range(item.childCount()))

    def current_path(self):
        item = self.tree.currentItem()
        return item.data(0, PATH_ROLE) if item else None

    def current_kind(self):
        item = self.tree.currentItem()
        return item.data(0, KIND_ROLE) if item else None

    def selected_runs(self):
        return [it.data(0, PATH_ROLE) for it in self.tree.selectedItems()
                if it.data(0, KIND_ROLE) == "run" and not it.isHidden()]

    def select_path(self, path):
        """Programmatically make a node current (for tests and opening from the command line)."""
        path = os.path.normpath(path)
        for item in self._iter_items():
            if os.path.normpath(item.data(0, PATH_ROLE)) == path:
                self.tree.setCurrentItem(item)
                return True
        return False

    def select_paths(self, paths):
        wanted = {os.path.normpath(p) for p in paths}
        self.tree.clearSelection()
        for item in self._iter_items():
            if os.path.normpath(item.data(0, PATH_ROLE)) in wanted:
                item.setSelected(True)

    def _on_current(self, item, _prev):
        if item is not None:
            self.current_changed.emit(item.data(0, PATH_ROLE), item.data(0, KIND_ROLE))

    def _on_selection(self):
        self.selection_changed.emit(self.selected_runs())


class _SortItem(QTreeWidgetItem):
    """Series above runs; "Frames" -- as a number."""

    def __lt__(self, other):
        tree = self.treeWidget()
        col = tree.sortColumn() if tree else 0
        ka, kb = self.data(0, KIND_ROLE), other.data(0, KIND_ROLE)
        if ka != kb:
            return ka == "series"
        if col == len(COLUMNS) - 1:
            try:
                return float(self.text(col).split()[0] or 0) < float(other.text(col).split()[0] or 0)
            except (ValueError, IndexError):
                pass
        return self.text(col) < other.text(col)

