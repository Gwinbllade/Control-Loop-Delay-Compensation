"""Virtual pandas table for QTableView: sorting and filtering without copying the data into Qt.

The model stores columns as numpy arrays and the row order (indices after filtering and
sorting). data() takes a value from the array on request, so 100k+ rows are shown immediately.
"""

import math
import re

import numpy as np
import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QTableView, QVBoxLayout, QWidget)

_RANGE = re.compile(r"^\s*(-?[\d.eE+-]+)\s*\.\.\s*(-?[\d.eE+-]+)\s*$")
_CMP = re.compile(r"^\s*(<=|>=|!=|<|>|=)\s*(.+?)\s*$")
ALL_COLUMNS = -1


def format_value(v, digits=12):
    """Value for display: NaN -> empty, floats -- up to digits significant digits."""
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        if not math.isfinite(v):
            return ""
        return f"{float(v):.{digits}g}"
    if isinstance(v, (np.integer,)):
        return str(int(v))
    if v is pd.NA or v is pd.NaT:
        return ""
    return str(v)


class DataFrameModel(QAbstractTableModel):
    """QAbstractTableModel over a DataFrame: sorting by column, filtering by expression."""

    def __init__(self, df=None, parent=None):
        super().__init__(parent)
        self._df = pd.DataFrame()
        self._arrays = []
        self._numeric = []
        self._index = np.arange(0)
        self._sort = None  # (column, order)
        self._filter = (ALL_COLUMNS, "")
        self._str_cache = {}
        self.digits = 12  # significant digits of floats (perf_counter time needs 12)
        if df is not None:
            self.set_frame(df)

    # ------------------------------------------------------------ data
    def set_frame(self, df):
        self.beginResetModel()
        self._df = (df if df is not None else pd.DataFrame()).reset_index(drop=True)
        self._arrays = [self._df.iloc[:, i].to_numpy() for i in range(self._df.shape[1])]
        self._numeric = [pd.api.types.is_numeric_dtype(self._df.dtypes.iloc[i]) and
                         not pd.api.types.is_bool_dtype(self._df.dtypes.iloc[i])
                         for i in range(self._df.shape[1])]
        self._str_cache = {}
        self._sort = None
        self._filter = (ALL_COLUMNS, "")
        self._index = np.arange(len(self._df))
        self.endResetModel()

    @property
    def frame(self):
        return self._df

    def visible_frame(self):
        """Rows after filtering and sorting (for exporting what is visible)."""
        return self._df.iloc[self._index]

    def total_rows(self):
        return len(self._df)

    # ------------------------------------------------------------ Qt
    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._index)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self._df.shape[1]

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return format_value(self._arrays[index.column()][self._index[index.row()]], self.digits)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            if self._numeric[index.column()]:
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.ToolTipRole:
            v = format_value(self._arrays[index.column()][self._index[index.row()]])
            return v if len(v) > 30 else None
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return str(self._df.columns[section]) if section < self._df.shape[1] else None
        return str(int(self._index[section])) if section < len(self._index) else None

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        self.layoutAboutToBeChanged.emit()
        self._sort = (column, order)
        self._apply()
        self.layoutChanged.emit()

    # ------------------------------------------------------------ filter
    def set_filter(self, column, text):
        """Filter: column = ALL_COLUMNS or a column number; text -- an expression.

        Expressions: ">5", ">=5", "<5", "<=5", "=5", "!=5", "a..b" (range, inclusive) --
        for numeric columns; otherwise -- case-insensitive substring search.
        Returns an expression error message or None.
        """
        self.beginResetModel()
        self._filter = (column, text or "")
        msg = self._apply()
        self.endResetModel()
        return msg

    def _strings(self, i):
        if i not in self._str_cache:
            self._str_cache[i] = self._df.iloc[:, i].map(format_value).str.lower()
        return self._str_cache[i]

    def _mask(self):
        column, text = self._filter
        text = text.strip()
        n = len(self._df)
        if not text or n == 0:
            return np.ones(n, bool), None
        cols = range(self._df.shape[1]) if column == ALL_COLUMNS else [column]
        m = _RANGE.match(text)
        c = _CMP.match(text) if m is None else None
        if (m or c) and all(self._numeric[i] for i in cols) and column != ALL_COLUMNS:
            x = pd.to_numeric(self._df.iloc[:, column], errors="coerce").to_numpy(float)
            try:
                if m:
                    lo, hi = sorted((float(m.group(1)), float(m.group(2))))
                    return (x >= lo) & (x <= hi), None
                op, val = c.group(1), float(c.group(2))
            except ValueError:
                return np.ones(n, bool), f"Not a number in the expression: {text}"
            with np.errstate(invalid="ignore"):
                res = {"<": x < val, ">": x > val, "<=": x <= val, ">=": x >= val,
                       "=": np.isclose(x, val), "!=": ~np.isclose(x, val)}[op]
            return res, None
        if c and c.group(1) in ("=", "!=") and column != ALL_COLUMNS:
            s = self._strings(column).to_numpy()
            eq = s == c.group(2).lower()
            return (eq if c.group(1) == "=" else ~eq), None
        needle = text.lower()
        mask = np.zeros(n, bool)
        for i in cols:
            mask |= self._strings(i).str.contains(needle, regex=False).to_numpy(bool)
        return mask, None

    def _apply(self):
        mask, msg = self._mask()
        idx = np.flatnonzero(mask)
        if self._sort is not None and self._sort[0] < self._df.shape[1] and len(idx):
            col, order = self._sort
            series = self._df.iloc[idx, col]
            if self._numeric[col]:
                key = pd.to_numeric(series, errors="coerce").to_numpy(float)
                desc = order == Qt.SortOrder.DescendingOrder
                # NaN always at the bottom; mergesort -- stable sorting.
                k = np.where(np.isnan(key), np.inf, -key if desc else key)
                idx = idx[np.argsort(k, kind="mergesort")]
            else:
                key = series.map(format_value).str.lower().to_numpy(dtype=object)
                order_idx = np.argsort(key.astype(str), kind="mergesort")
                if order == Qt.SortOrder.DescendingOrder:
                    order_idx = order_idx[::-1]
                idx = idx[order_idx]
        self._index = idx
        return msg


class DataTable(QWidget):
    """Table with a filter row: column, expression, row counter."""

    filtered = Signal()

    def __init__(self, parent=None, show_filter=True, digits=12):
        super().__init__(parent)
        self.model = DataFrameModel(parent=self)
        self.model.digits = digits
        self.view = QTableView()
        self.view.setModel(self.model)
        self.view.setSortingEnabled(True)
        self.view.setAlternatingRowColors(True)
        self.view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.view.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        vh = self.view.verticalHeader()
        vh.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vh.setDefaultSectionSize(22)
        hh = self.view.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hh.setResizeContentsPrecision(200)
        hh.setSortIndicatorShown(True)
        hh.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)

        self.cb_column = QComboBox()
        self.cb_column.setMinimumWidth(150)
        self.cb_column.setToolTip("Column the filter is applied to")
        self.ed_filter = QLineEdit()
        self.ed_filter.setPlaceholderText("Filter: text, >5, <=0.1, =1, !=0, 10..20")
        self.ed_filter.setToolTip("Numeric columns: >, >=, <, <=, =, != and the range a..b.\n"
                                  "Otherwise -- substring search (case-insensitive).\n"
                                  "Click a column header -- sorting.")
        self.ed_filter.setClearButtonEnabled(True)
        self.lb_count = QLabel()
        self.lb_count.setObjectName("caption")
        self.ed_filter.returnPressed.connect(self._apply_filter)
        self.ed_filter.textChanged.connect(lambda t: self._apply_filter() if not t else None)
        self.cb_column.currentIndexChanged.connect(lambda _: self._apply_filter())

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addWidget(QLabel("Filter:"))
        bar.addWidget(self.cb_column)
        bar.addWidget(self.ed_filter, 1)
        bar.addWidget(self.lb_count)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        if show_filter:
            lay.addLayout(bar)
        else:
            self.lb_count.hide()
            vh.hide()
            hh.setStretchLastSection(True)
        lay.addWidget(self.view, 1)

    def set_frame(self, df, fit_columns=True):
        self.model.set_frame(df)
        self.view.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.cb_column.blockSignals(True)
        self.cb_column.clear()
        self.cb_column.addItem("all columns", ALL_COLUMNS)
        for i, c in enumerate(self.model.frame.columns):
            self.cb_column.addItem(str(c), i)
        self.cb_column.blockSignals(False)
        self.ed_filter.blockSignals(True)
        self.ed_filter.clear()
        self.ed_filter.blockSignals(False)
        if fit_columns:
            self.view.resizeColumnsToContents()
            hh = self.view.horizontalHeader()
            for i in range(self.model.columnCount()):
                hh.resizeSection(i, min(max(hh.sectionSize(i), 60), 420))
        self._update_count()

    def _apply_filter(self):
        msg = self.model.set_filter(self.cb_column.currentData(), self.ed_filter.text())
        self._update_count(msg)
        self.filtered.emit()

    def _update_count(self, msg=None):
        shown, total = self.model.rowCount(), self.model.total_rows()
        text = f"{shown:,} of {total:,} rows".replace(",", " ") if shown != total else f"{total:,} rows".replace(",", " ")
        self.lb_count.setText(text + (f" · {msg}" if msg else ""))
