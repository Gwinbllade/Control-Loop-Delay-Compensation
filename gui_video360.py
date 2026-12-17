"""Вікно «Каталог 360-відео» для GUI: тестове відео, завантаження, вибір (docs/VIDEO360.md).

Записи -- tracker/sim/video_sources.SOURCES. «Створити»/«Завантажити» працює у фоновому
потоці з прогресом і скасуванням; «Використати» підставляє відео (і розмітку, якщо є)
у групу «360-відео» головного вікна. Джерела з формою запиту чи входом відкриваються
в браузері -- такі файли завантажити вручну і вибрати кнопкою «…» у головному вікні.
"""

import os
import threading

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel, QProgressBar,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from tracker.sim import video_sources as vs

ROOT = os.path.dirname(os.path.abspath(__file__))
VIDEO_BASE = os.path.join(ROOT, vs.VIDEO_DIR)

KIND_TEXT = {"generate": "створюється", "zip_member": "завантаження", "file": "завантаження",
             "page": "лише сторінка"}


class _Bridge(QObject):
    """Сигнали з потоку завантаження в потік GUI."""

    progress = Signal(float)
    done = Signal(str, str, str)  # ключ, шлях відео, шлях розмітки ("" -- немає)
    failed = Signal(str, str)  # ключ, текст помилки ("" -- скасовано)


class VideoCatalogDialog(QDialog):
    """chosen(шлях відео, шлях розмітки або "", ціль "drone"|"video") -- «Використати»."""

    chosen = Signal(str, str, str)

    COLS = ("Відео", "Що в кадрі", "Розмір", "Ліцензія", "Стан")

    def __init__(self, parent=None, base=VIDEO_BASE):
        super().__init__(parent)
        self.setWindowTitle("Каталог 360-відео")
        self.resize(980, 560)
        self.base = base
        self._thread = None
        self._cancel = None
        self._busy_key = None
        self._bridge = _Bridge()
        self._bridge.progress.connect(self._on_progress)
        self._bridge.done.connect(self._on_done)
        self._bridge.failed.connect(self._on_failed)

        v = QVBoxLayout(self)
        head = QLabel("Відео 360° (equirectangular, нерухома камера) для симуляції. Завантажені й створені "
                      f"файли — у теці <b>{vs.VIDEO_DIR}/</b> проєкту. Огляд джерел — docs/VIDEO360.md.")
        head.setWordWrap(True)
        v.addWidget(head)

        self.table = QTableWidget(len(vs.SOURCES), len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for c in (2, 3, 4):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._update)
        self.table.cellDoubleClicked.connect(lambda *_: self._activate())
        v.addWidget(self.table, 1)

        self.lb_note = QLabel()
        self.lb_note.setWordWrap(True)
        self.lb_note.setTextFormat(Qt.TextFormat.RichText)
        self.lb_note.setOpenExternalLinks(True)
        self.lb_note.setMinimumHeight(48)
        self.lb_note.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        v.addWidget(self.lb_note)

        row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(True)
        self.progress.setVisible(False)
        self.lb_status = QLabel()
        self.lb_status.setObjectName("status")
        row.addWidget(self.progress, 1)
        row.addWidget(self.lb_status, 1)
        v.addLayout(row)

        row = QHBoxLayout()
        self.bt_get = QPushButton("Завантажити")
        self.bt_get.clicked.connect(self._get)
        self.bt_cancel = QPushButton("Скасувати")
        self.bt_cancel.clicked.connect(self._cancel_job)
        self.bt_page = QPushButton("Відкрити сторінку")
        self.bt_page.clicked.connect(self._open_page)
        self.bt_folder = QPushButton("Відкрити теку")
        self.bt_folder.clicked.connect(self._open_folder)
        self.bt_use = QPushButton("Використати")
        self.bt_use.setDefault(True)
        self.bt_use.clicked.connect(self._use)
        self.bt_close = QPushButton("Закрити")
        self.bt_close.clicked.connect(self.close)
        for b in (self.bt_get, self.bt_cancel, self.bt_page, self.bt_folder):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.bt_use)
        row.addWidget(self.bt_close)
        v.addLayout(row)

        self._fill()
        self.table.selectRow(0)

    # ---- таблиця ----
    def _fill(self):
        for r, src in enumerate(vs.SOURCES):
            size = "" if src.size_mb is None else (f"{src.size_mb / 1000:.1f} ГБ" if src.size_mb >= 1000
                                                   else f"{src.size_mb:.0f} МБ")
            cells = (src.title, src.content, size, src.license, self._state_text(src))
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(src.note)
                self.table.setItem(r, c, item)

    def _state_text(self, src):
        if src.key == self._busy_key:
            return "триває…"
        if src.kind == "page":
            return "лише сторінка"
        path, _ = vs.local_files(src, self.base)
        return "✓ є на диску" if path else KIND_TEXT[src.kind]

    def _refresh_states(self):
        for r, src in enumerate(vs.SOURCES):
            self.table.item(r, 4).setText(self._state_text(src))

    def _current(self):
        rows = self.table.selectionModel().selectedRows()
        return vs.SOURCES[rows[0].row()] if rows else None

    def _update(self):
        src = self._current()
        busy = self._thread is not None
        have = src is not None and vs.local_files(src, self.base)[0] is not None
        self.bt_get.setText("Створити заново" if src is not None and src.kind == "generate" and have
                            else "Створити" if src is not None and src.kind == "generate"
                            else "Завантажити")
        self.bt_get.setEnabled(not busy and src is not None and src.downloadable()
                               and (src.kind == "generate" or not have))
        self.bt_cancel.setEnabled(busy)
        self.bt_page.setEnabled(src is not None and bool(src.page))
        self.bt_use.setEnabled(not busy and have)
        if src is None:
            self.lb_note.setText("")
            return
        static = {True: "камера нерухома", False: "камера рухається", None: "нерухомість камери не перевірено"}
        link = f' · <a href="{src.page}">сторінка джерела</a>' if src.page else ""
        self.lb_note.setText(f"<b>{src.title}</b> — {src.note} <i>({static[src.static]})</i>{link}")

    # ---- дії ----
    def _activate(self):
        src = self._current()
        if src is None:
            return
        if vs.local_files(src, self.base)[0] is not None:
            self._use()
        elif src.downloadable():
            self._get()
        elif src.page:
            self._open_page()

    def _get(self):
        src = self._current()
        if src is None or self._thread is not None or not src.downloadable():
            return
        self._busy_key = src.key
        self._cancel = threading.Event()
        self.progress.setValue(0)
        self.progress.setVisible(True)
        verb = "Створюю" if src.kind == "generate" else "Завантажую"
        self.lb_status.setText(f"{verb}: {src.title}")
        bridge, cancel, base = self._bridge, self._cancel, self.base

        def job():
            try:
                video, truth = vs.obtain(src, base, progress=bridge.progress.emit, cancel=cancel)
                bridge.done.emit(src.key, video, truth or "")
            except vs.Cancelled:
                bridge.failed.emit(src.key, "")
            except Exception as exc:  # мережа, диск, формат -- показати в рядку стану
                bridge.failed.emit(src.key, f"{type(exc).__name__}: {exc}")

        self._thread = threading.Thread(target=job, name="video360-get", daemon=True)
        self._thread.start()
        self._refresh_states()
        self._update()

    def _cancel_job(self):
        if self._cancel is not None:
            self._cancel.set()
            self.lb_status.setText("Скасовую…")

    def _finish(self):
        self._thread = None
        self._cancel = None
        self._busy_key = None
        self.progress.setVisible(False)
        self._refresh_states()
        self._update()

    def _on_progress(self, frac):
        self.progress.setValue(int(frac * 1000))

    def _on_done(self, key, video, truth):
        self._finish()
        self.lb_status.setText(f"Готово: {os.path.basename(video)}"
                               + (f" + розмітка {os.path.basename(truth)}" if truth else ""))

    def _on_failed(self, key, error):
        self._finish()
        self.lb_status.setText("Скасовано." if not error else f"Помилка: {error}")

    def _open_page(self):
        src = self._current()
        if src is not None and src.page:
            QDesktopServices.openUrl(QUrl(src.page))

    def _open_folder(self):
        os.makedirs(self.base, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.base))

    def _use(self):
        src = self._current()
        if src is None:
            return
        video, truth = vs.local_files(src, self.base)
        if video is None:
            return
        # Є розмітка -- ціль у відео (тестове з кулею); інакше: фон без цілі -- дрон,
        # справжні відео -- об'єкт у відео (люди, тварини; без розмітки -- без похибок).
        target = "video" if truth or src.kind != "generate" else "drone"
        self.chosen.emit(video, truth or "", target)
        self.close()

    def closeEvent(self, event):
        if self._thread is not None:
            self._cancel_job()
            self._thread.join(timeout=3.0)
        super().closeEvent(event)
