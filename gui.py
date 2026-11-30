"""Графічний інтерфейс: віртуальна сцена і супровід цілі поворотною камерою (PySide6).

Запуск: python gui.py

Ліва панель -- джерело кадрів (реальна камера / симуляція), серво (Arduino),
компоненти конвеєра (детектор, вибір цілі, прогноз -- списки з реєстрів
tracker/registry.py), параметри симуляції, Старт/Стоп.
Головне поле -- оглядова 3D-сцена з вільної камери (ЛКМ -- орбіта, колесо --
зум, ПКМ -- зсув), вставка "Кадр камери" -- кадр трекера з накладками.

Конвеєр (tracker.pipeline) працює в окремому потоці; кадри приходять у GUI
сигналом Qt, оглядова сцена перемальовується таймером (~30 кадр/с).
"""

import inspect
import os
import random
import sys
import threading
import traceback

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QPushButton,
                               QRadioButton, QScrollArea, QSizePolicy, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)

from tracker import clock, config
from tracker.detection import DETECTORS
from tracker.pipeline import PipelineOptions, build_pipeline, draw_overlay
from tracker.prediction import PREDICTORS
from tracker.selection import SELECTORS
from tracker.runlog import finish_run_logging, run_config, start_run_logging
from tracker.sim import Renderer, Scene, SimParams, make_trajectory, settings
from tracker.sim.panorama import EquirectProjector, detect_letterbox
from tracker.sim.scene import DISTRACTOR_COLORS
from tracker.sim.trajectory import MAX_DISTRACTORS, distractor_specs, make_distractors
from tracker.sim.overview import (COLOR_AXIS, COLOR_CMD, COLOR_EST, COLOR_TRUE, OrbitCamera,
                                  OverviewRenderer, estimate_direction)

TITLE = "Віртуальна сцена: супровід цілі поворотною камерою"

SCENARIO_NAMES = {
    "complex": "Складна 3D-траєкторія",
    "C1": "C1 — дуга, ω ступенями",
    "C2": "C2 — гармонічний рух",
    "C3": "C3 — різка зміна напрямку",
    "C4": "C4 — рух із зупинками",
    "C5": "C5 — зникнення цілі",
    "sweep": "Горизонтальний проліт (pan 5–175°)",
    "overhead": "Проліт через зеніт (tilt 20–178°)",
    "dome": "Обліт усього купола",
    "random": "Випадкові точки по всьому полю",
}
# Підказки до сценаріїв (показуються в списку і на самому списку).
SCENARIO_TIPS = {
    "complex": "Плавна 3D-«вісімка» перед установкою: ліворуч-праворуч, вгору-вниз, ближче-далі.",
    "C1": "Рух по дузі з кутовою швидкістю, що росте ступенями 10, 20, … 90 °/с по 6 с — для ω_max. "
          "Швидкість об'єкта не використовує.",
    "C2": "Гармонічні коливання по горизонталі і вертикалі з різними періодами.",
    "C3": "Рух по ламаній з постійною швидкістю: різка зміна напрямку у вершинах.",
    "C4": "Та сама «вісімка», але 3 с рух, 2 с зупинка — перерегулювання і час встановлення.",
    "C5": "«Вісімка», ціль періодично зникає на 3–10 кадрів — повторне захоплення.",
    "sweep": "Проліт від лівого до правого краю (pan 5–175°) низько над горизонтом.",
    "overhead": "Проліт спереду через зеніт назад і знову вперед (tilt 178° → 90° → 20°): "
                "камера переходить через зеніт і дивиться назад догори ногами.",
    "dome": "Ліссажу по pan і tilt: за кілька циклів ціль проходить усі допустимі кути — "
            "спереду, згори і позаду.",
    "random": "Випадкові точки по всьому діапазону кутів, рух між ними по прямих: "
              "різкі зміни напрямку в будь-якій частині поля.",
}
MAX_SPEED_M_S = 30.0  # максимальна швидкість цілі в інтерфейсі, м/с
RESOLUTIONS = [(640, 480), (800, 600), (1280, 720)]
MAX_RENDER_WIDTH = 1400  # ширше -- рендеримо менше і масштабуємо
PANEL_WIDTH = 350  # ширина лівої панелі (разом зі смугою прокрутки), px
WINDOW_SIZE = (1440, 860)  # бажаний розмір вікна; на меншому екрані -- під доступну площу

STYLE = """
QWidget { background: #1c2027; color: #d6dbe3; font-size: 13px; }
QLabel { background: transparent; }
QLabel#title { font-size: 18px; font-weight: 600; color: #eef2f7; padding: 4px 2px; }
QLabel#caption { color: #9aa5b4; font-size: 12px; padding: 2px; }
QLabel#status { color: #9aa5b4; font-size: 12px; }
QScrollArea, QWidget#panel { background: #232831; border: none; }
QGroupBox { background: #232831; border: 1px solid #353c48; border-radius: 8px;
            margin-top: 14px; padding: 10px 8px 8px 8px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #8fb4ff; }
QGroupBox:disabled { color: #626b78; }
QComboBox, QSpinBox, QDoubleSpinBox { background: #2c323d; border: 1px solid #3c4452;
            border-radius: 5px; padding: 3px 6px; min-height: 20px; }
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled { color: #5d6573; background: #262b33; }
QComboBox QAbstractItemView { background: #2c323d; selection-background-color: #2f6fe4; }
QPushButton, QToolButton { background: #2f3642; border: 1px solid #424a59; border-radius: 6px;
            padding: 6px 10px; }
QPushButton:hover, QToolButton:hover { background: #38404e; }
QPushButton:disabled { color: #5d6573; background: #262b33; border-color: #323844; }
QPushButton#start { background: #2563eb; border-color: #3b82f6; color: white; font-weight: 600; }
QPushButton#start:disabled { background: #22304a; color: #6b7a96; }
QPushButton#stop { background: #9f2d2d; border-color: #c24141; color: white; font-weight: 600; }
QPushButton#stop:disabled { background: #3a2a2a; color: #7d6a6a; border-color: #4a3434; }
QPushButton#view { background: rgba(20, 24, 31, 190); border: 1px solid rgba(255,255,255,40);
            color: #e8edf5; padding: 4px 10px; border-radius: 6px; }
QPushButton#view:hover { background: rgba(37, 99, 235, 210); }
QRadioButton, QCheckBox { background: transparent; spacing: 7px; }
QRadioButton::indicator, QCheckBox::indicator { width: 13px; height: 13px; border: 1px solid #5c6678;
            background: #2c323d; }
QRadioButton::indicator { border-radius: 7px; }
QCheckBox::indicator { border-radius: 3px; }
QRadioButton::indicator:checked { border: 1px solid #3b82f6;
            background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
                        stop:0 #5b9bff, stop:0.45 #3b82f6, stop:0.55 #2c323d, stop:1 #2c323d); }
QCheckBox::indicator:checked { background: #3b82f6; border-color: #3b82f6; }
QRadioButton::indicator:disabled, QCheckBox::indicator:disabled { border-color: #3a414c; }
QRadioButton:disabled, QCheckBox:disabled { color: #5d6573; }
"""


def segment_label(seg):
    """Мітка фази сценарію (trajectory.py) -> підпис у плашці."""
    names = {"visible": "ціль видно", "hidden": "ціль зникла", "move": "рух", "stop": "зупинка"}
    if isinstance(seg, str) and seg.startswith("leg"):
        return f"відрізок {int(seg[3:]) + 1}"
    if isinstance(seg, str) and seg.startswith("wp"):
        return f"до точки {int(seg[2:]) + 2}"
    return names.get(seg, str(seg))


def bgr_to_qimage(img):
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    return QImage(img.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()


def qcolor_bgr(bgr):
    return QColor(int(bgr[2]), int(bgr[1]), int(bgr[0]))


def compact_combo(cb, min_chars=8):
    """Список не розтягує панель під найдовший пункт: сам віджет вужчий (текст
    обрізається), а розкритий список -- на всю ширину пунктів."""
    cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    cb.setMinimumContentsLength(min_chars)
    cb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    view = cb.view()
    view.setTextElideMode(Qt.TextElideMode.ElideNone)
    widest = max((view.fontMetrics().horizontalAdvance(cb.itemText(i)) for i in range(cb.count())), default=0)
    view.setMinimumWidth(widest + 40)
    return cb


# ---------------------------------------------------------------- конвеєр у потоці
class PipelineWorker(QObject):
    """Збирає і крутить TrackingPipeline у фоновому потоці.

    frame_ready(dict) -- стан кожного кадру (кадр з накладками, кути, ціль,
    стан сцени); status(str) -- повідомлення; finished(str) -- текст помилки
    або порожній рядок.
    """

    frame_ready = Signal(object)
    status = Signal(str)
    finished = Signal(str)

    def __init__(self, opts, log_dir=None):
        super().__init__()
        self.opts = opts
        self.log_dir = log_dir  # None -- прогін не записується, інакше папка прогонів (runs)
        self.logger = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="Pipeline", daemon=True)
        self.pipeline = None
        self._fps_t, self._fps_n, self.fps = clock.now(), 0, 0.0

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()

    def join(self, timeout=None):
        self._thread.join(timeout)

    def is_alive(self):
        return self._thread.is_alive()

    def _run(self):
        error = ""
        try:
            self.status.emit("Запуск…")
            self.pipeline = build_pipeline(self.opts, log=self.status.emit)
            if self.log_dir:
                o = self.opts
                meta = PREDICTORS.meta(o.predictor)
                cfg = run_config(self.pipeline, source=o.source, driver=o.driver,
                                 mode=meta.get("mode", "reactive"), horizon_s=o.horizon_s,
                                 filter_name=meta.get("filter", "ema"),
                                 scenario=o.scenario if o.source == "sim" else None,
                                 sim_params=o.sim_params if o.source == "sim" else None, port=o.port,
                                 camera_index=o.camera_index if o.source == "camera" else None,
                                 note="gui", opts=o)
                self.logger = start_run_logging(self.pipeline, self.log_dir, cfg)
            if not self._stop.is_set():
                self.status.emit("Камера їде в домашню позицію…")
                self.pipeline.home(details="старт")
                delay = (f" · затримка камери {config.CAMERA_DELAY_S * 1000:.0f} мс"
                         if self.opts.source == "camera" else "")
                self.status.emit("Працює" + delay + (f" · запис: {self.logger.path}" if self.logger else ""))
                self.pipeline.run(self._stop, on_frame=self._on_frame)
        except Exception as exc:
            traceback.print_exc()
            error = f"{type(exc).__name__}: {exc}"
        finally:
            p = self.pipeline
            if p is not None:
                # Як у main.py: додому (без очікування), закрити лог, драйвер і камеру.
                for action in (lambda: p.home(wait=False, details="вихід"),
                               lambda: finish_run_logging(p, self.logger), p.driver.close, p.camera.close):
                    try:
                        action()
                    except Exception:
                        traceback.print_exc()
            self.finished.emit(error)

    def _on_frame(self, state):
        p = self.pipeline
        truth = state["truth"]
        payload = dict(state)
        payload["overlay"] = draw_overlay(state["frame"], state["detection"], state["target"],
                                          state["pan"], state["tilt"], state["measured"],
                                          state["detections"], ctx=state["ctx"])
        payload["scene"] = p.camera.scene_state() if hasattr(p.camera, "scene_state") else None
        # Кут камери для оглядової сцени: виміряний на момент, який показує кадр
        # (у симуляції -- t_display), інакше зараз.
        t = truth["t_display"] if truth else clock.now()
        payload["meas_scene"] = p.driver.angles_at(t)
        payload["frame_angles"] = ((truth["cam_pan"], truth["cam_tilt"]) if truth
                                   else (state["measured"] or (state["pan"], state["tilt"])))
        payload["frame_size"] = (state["frame"].shape[1], state["frame"].shape[0])
        payload["hfov"] = config.CAMERA_HFOV_DEG
        self._fps_n += 1
        now = clock.now()
        if now - self._fps_t >= 1.0:
            self.fps = self._fps_n / (now - self._fps_t)
            self._fps_t, self._fps_n = now, 0
        payload["fps"] = self.fps
        self.frame_ready.emit(payload)
        return True


# ---------------------------------------------------------------- вставка "Кадр камери"
from gui_testmode import ResultsDialog, TestDialog, TestPlan, make_series_worker  # noqa: E402

# Режим тесту: серія прогонів на штучних сценах (gui_testmode.py).
SeriesWorker = make_series_worker(PipelineWorker)


class InsetView(QWidget):
    """Кадр трекера в синій заокругленій рамці; клік -- збільшити/зменшити."""

    clicked = Signal()
    CAPTION_H = 22  # висота вкладки-підпису над рамкою

    def __init__(self, parent):
        super().__init__(parent)
        self._image = None
        self.enlarged = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Клік — збільшити / зменшити")

    def set_image(self, image):
        self._image = image
        self.update()

    def aspect(self):
        if self._image is None:
            return 0.75
        return self._image.height() / max(1, self._image.width())

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        cap_h = self.CAPTION_H
        frame_rect = QRectF(1.5, cap_h + 1.5, self.width() - 3, self.height() - cap_h - 3)
        path = QPainterPath()
        path.addRoundedRect(frame_rect, 10, 10)
        p.fillPath(path, QColor(16, 19, 25, 245))
        if self._image is not None:
            p.save()
            p.setClipPath(path)
            p.drawImage(frame_rect, self._image)
            p.restore()
        else:
            p.setPen(QColor("#8a94a3"))
            p.drawText(frame_rect, Qt.AlignmentFlag.AlignCenter, "Немає кадру")
        p.setPen(QPen(QColor("#3b82f6"), 3))
        p.drawPath(path)
        # Підпис-вкладка над рамкою.
        font = QFont(self.font())
        font.setPointSizeF(9.5)
        font.setBold(True)
        p.setFont(font)
        text = "Кадр камери" + ("  (клік — зменшити)" if self.enlarged else "")
        # Вкладка не ширша за рамку: на вузькій вставці текст обрізається.
        max_tw = max(self.width() - 20, 30)
        text = p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, max_tw - 18)
        tw = min(p.fontMetrics().horizontalAdvance(text) + 18, max_tw)
        tab = QRectF(10, 0, tw, cap_h + 4)
        tab_path = QPainterPath()
        tab_path.addRoundedRect(tab, 6, 6)
        p.fillPath(tab_path, QColor("#3b82f6"))
        p.setPen(QColor("white"))
        p.drawText(tab.adjusted(0, 0, 0, -4), Qt.AlignmentFlag.AlignCenter, text)
        p.end()


# ---------------------------------------------------------------- оглядова сцена
class SceneView(QWidget):
    """Оглядова 3D-сцена: зображення рендерера + плашки, легенда, кнопки, вставка.

    Розкладка (layout_children) не дає накладкам перекриватися за будь-якого розміру:
    кнопки -- ліворуч унизу; легенда -- праворуч унизу, а якщо поруч із кнопками не
    вміщується -- над ними; вставка -- праворуч угорі, не нижче легенди і не ширша, ніж
    дозволяє плашка зліва (PLAQUE_MIN_W); плашка переносить рядки по своїй ширині.
    """

    view_changed = Signal()

    LEGEND = [(COLOR_TRUE, "Напрям на ціль"), (COLOR_AXIS, "Вісь камери (виміряний кут)"),
              (COLOR_CMD, "Уставка на MCU (команда)"), (COLOR_EST, "Оцінка фільтра")]
    MARGIN = 12
    PLAQUE_MIN_W = 220  # плашці «t = …» лишається щонайменше стільки ліворуч від вставки
    INSET_MIN_H = 70  # менша вставка не показується

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.orbit = OrbitCamera("back")
        self._image = None
        self.time_text = "t = 0.0 с"
        self.mode_text = "Очікування"
        self.extra_text = ""
        self._drag = None
        self._legend_rect = QRectF()
        self._plaque_max_w = 0
        self.inset = InsetView(self)
        self.inset.clicked.connect(self._toggle_inset)
        self._buttons = []
        for text, slot in (("Ззаду", lambda: self._preset("back")), ("Зверху", lambda: self._preset("top")),
                           ("Збоку", lambda: self._preset("side")), ("+", lambda: self._zoom(1 / 1.25)),
                           ("−", lambda: self._zoom(1.25))):
            b = QPushButton(text, self)
            b.setObjectName("view")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(slot)
            self._buttons.append(b)

    def render_size(self):
        w, h = self.width(), self.height()
        if w > MAX_RENDER_WIDTH:
            h = int(h * MAX_RENDER_WIDTH / w)
            w = MAX_RENDER_WIDTH
        return max(w, 16), max(h, 16)

    def set_image(self, image):
        self._image = image
        self.update()

    def _preset(self, name):
        self.orbit.set_preset(name)
        self.view_changed.emit()

    def _zoom(self, factor):
        self.orbit.zoom(factor)
        self.view_changed.emit()

    def _toggle_inset(self):
        self.inset.enlarged = not self.inset.enlarged
        self.layout_children()
        self.inset.update()

    def resizeEvent(self, event):
        self.layout_children()
        self.view_changed.emit()

    def layout_children(self):
        m = self.MARGIN
        w, h = self.width(), self.height()
        # Кнопки вигляду -- ліворуч унизу.
        x, bh = m, 0
        for b in self._buttons:
            hint = b.sizeHint()
            bw = max(hint.width(), 36)
            b.setGeometry(x, h - hint.height() - m, bw, hint.height())
            x += bw + 6
            bh = max(bh, hint.height())
        buttons_right, buttons_top = x - 6, h - bh - m
        # Легенда -- праворуч унизу; якщо налазить на кнопки -- над ними.
        lw, lh = self._legend_size()
        top = h - lh - m
        if w - lw - m < buttons_right + m:
            top = buttons_top - 6 - lh
        self._legend_rect = QRectF(w - lw - m, top, lw, lh)
        # Вставка -- праворуч угорі, між верхом і легендою, ліворуч лишається місце плашці.
        cap = InsetView.CAPTION_H
        aspect = self.inset.aspect()
        frac = 0.62 if self.inset.enlarged else 0.33
        iw = min(w * frac, w - self.PLAQUE_MIN_W - 3 * m)
        ih = iw * aspect + cap
        max_ih = top - 2 * m
        if ih > max_ih:
            ih = max_ih
            iw = (ih - cap) / aspect
        if ih >= self.INSET_MIN_H and iw >= 2 * cap:
            self.inset.setGeometry(int(w - iw - m), m, int(iw), int(ih))
            self.inset.show()
            self._plaque_max_w = self.inset.x() - 2 * m
        else:
            self.inset.hide()
            self._plaque_max_w = w - 2 * m
        self.update()

    def _legend_fonts(self):
        font = QFont(self.font())
        font.setPointSizeF(9.5)
        fm = QFontMetricsF(font)
        return font, fm, fm.height() + 4

    def _legend_size(self):
        _, fm, row_h = self._legend_fonts()
        tw = max(fm.horizontalAdvance(t) for _, t in self.LEGEND)
        return tw + 64, row_h * len(self.LEGEND) + 14

    # ---- миша: ЛКМ -- орбіта, ПКМ -- зсув, колесо -- зум ----
    def mousePressEvent(self, event):
        self._drag = (event.button(), event.position())

    def mouseMoveEvent(self, event):
        if self._drag is None:
            return
        button, last = self._drag
        pos = event.position()
        dx, dy = pos.x() - last.x(), pos.y() - last.y()
        if button == Qt.MouseButton.LeftButton:
            self.orbit.orbit(dx, dy)
        elif button in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self.orbit.shift(dx, dy)
        self._drag = (button, pos)
        self.view_changed.emit()

    def mouseReleaseEvent(self, event):
        self._drag = None

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        self.orbit.zoom(0.88 ** steps)
        self.view_changed.emit()

    # ---- малювання ----
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self._image is not None:
            p.drawImage(QRectF(0, 0, self.width(), self.height()), self._image)
        else:
            p.fillRect(self.rect(), QColor("#20252d"))
        self._draw_plaque(p)
        self._draw_legend(p)
        p.end()

    def _panel(self, p, rect):
        path = QPainterPath()
        path.addRoundedRect(rect, 8, 8)
        p.fillPath(path, QColor(18, 22, 29, 185))

    def _draw_plaque(self, p):
        big = QFont(self.font())
        big.setPointSizeF(15)
        big.setBold(True)
        small = QFont(self.font())
        small.setPointSizeF(10)
        lines = [(big, self.time_text, QColor("white")), (small, self.mode_text, QColor("#cfd8e6"))]
        if self.extra_text:
            lines.append((small, self.extra_text, QColor("#9fb0c6")))
        pad_x, pad_y = 14, 9
        # Ширина -- за найдовшим рядком, але не більше місця ліворуч від вставки;
        # довші рядки переносяться по словах.
        text_w = max(QFontMetricsF(f).horizontalAdvance(t) for f, t, _ in lines) + 2
        text_w = max(min(text_w, self._plaque_max_w - 2 * pad_x), 60)
        flags = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop) | int(Qt.TextFlag.TextWordWrap)
        boxes = [QFontMetricsF(f).boundingRect(QRectF(0, 0, text_w, 10000), flags, t).height()
                 for f, t, _ in lines]
        rect = QRectF(self.MARGIN, self.MARGIN, text_w + 2 * pad_x, sum(boxes) + 2 * pad_y)
        self._panel(p, rect)
        y = rect.top() + pad_y
        for (font, text, color), bh in zip(lines, boxes):
            p.setFont(font)
            p.setPen(color)
            p.drawText(QRectF(rect.left() + pad_x, y, text_w, bh), flags, text)
            y += bh

    def _draw_legend(self, p):
        font, _, row_h = self._legend_fonts()
        p.setFont(font)
        rect = self._legend_rect
        self._panel(p, rect)
        y = rect.top() + 7
        for color, text in self.LEGEND:
            p.setPen(QPen(qcolor_bgr(color), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(rect.left() + 14, y + row_h / 2), QPointF(rect.left() + 42, y + row_h / 2))
            p.setPen(QColor("#e3e8ef"))
            p.drawText(QRectF(rect.left() + 52, y, rect.width() - 56, row_h), Qt.AlignmentFlag.AlignVCenter, text)
            y += row_h


# ---------------------------------------------------------------- головне вікно
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.resize(*WINDOW_SIZE)
        self.worker = None
        self._payload = None
        self._dirty = True
        self._run_t0 = None
        self._test_plan = TestPlan()  # останній план режиму тесту (заповнює вікно наступного разу)
        self._series_dir = None  # папка завершеної серії -- показати результати після finished

        self.scene = Scene()
        self.renderer = Renderer(self.scene.ground)
        self.overview = OverviewRenderer(self.scene, self.renderer)

        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)
        layout.addWidget(self._build_panel())

        right = QVBoxLayout()
        right.setSpacing(6)
        title = QLabel(TITLE)
        title.setObjectName("title")
        title.setWordWrap(True)  # на вузькому вікні -- у два рядки, а не розпирає ширину
        right.addWidget(title)
        self.view = SceneView()
        self.view.view_changed.connect(self._mark_dirty)
        right.addWidget(self.view, 1)
        caption = QLabel("Позначки: червона — напрям на ціль (правда сцени); синя — вісь камери за "
                         "виміряним кутом серво; фіолетова — уставка, надіслана на MCU; зелена — оцінка "
                         "фільтра (Target предиктора в кутах); синій каркас — поле зору камери трекера; "
                         "рожева крива — слід цілі. Миша: ЛКМ — обертати, колесо — зум, ПКМ — зсув.")
        caption.setObjectName("caption")
        caption.setWordWrap(True)
        right.addWidget(caption)
        layout.addLayout(right, 1)
        self.setCentralWidget(root)

        self._update_enabled()
        self._refresh_ports()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    def show_fitted(self):
        """Показати вікно в межах доступної площі екрана (без панелі задач).

        Бажаний розмір WINDOW_SIZE на ноутбуці (1366×768, або 1920×1080 з масштабом
        150 % -- 1280×720 логічних) більший за екран, і низ вікна з кнопками сцени й
        підписом опинявся б за краєм. Якщо екран менший за мінімальний розмір вікна --
        розгорнути на весь екран (ліва панель і так прокручується).
        """
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            self.show()
            return
        avail = screen.availableGeometry()
        self._fit_panel_width()
        min_hint = self.minimumSizeHint()
        if avail.width() < min_hint.width() + 40 or avail.height() < min_hint.height() + 60:
            self.showMaximized()
            return
        # Рамка й заголовок вікна ОС не входять у resize -- запас ~40 px по висоті.
        w = min(WINDOW_SIZE[0], avail.width() - 20)
        h = min(WINDOW_SIZE[1], avail.height() - 50)
        self.resize(w, h)
        self.move(avail.x() + (avail.width() - w) // 2, avail.y() + max(0, (avail.height() - h - 40) // 2))
        self.show()

    # ---- ліва панель ----
    def _build_panel(self):
        panel = QWidget()
        panel.setObjectName("panel")
        v = QVBoxLayout(panel)
        v.setContentsMargins(8, 4, 8, 8)
        v.setSpacing(6)

        g = QGroupBox("Джерело відео")
        f = QFormLayout(g)
        self.rb_camera = QRadioButton("Реальна камера")
        self.rb_camera.setToolTip("Кадри з USB-камери на установці. Параметри симуляції неактивні.")
        self.rb_sim = QRadioButton("Симуляція (віртуальна камера)")
        self.rb_sim.setToolTip("Кадри рендеряться у віртуальній 3D-сцені з кутів, які виміряли "
                               "потенціометри справжніх серво (режим HIL). Ціль літає за обраним сценарієм.")
        self.rb_sim.setChecked(True)
        self.source_group = QButtonGroup(self)
        for rb in (self.rb_camera, self.rb_sim):
            self.source_group.addButton(rb)
            f.addRow(rb)
            rb.toggled.connect(self._on_options_changed)
        self.sp_camera = QSpinBox()
        self.sp_camera.setRange(0, 9)
        self.sp_camera.setToolTip("Номер USB-камери в системі (0 — перша). Якщо не відкривається, спробуйте 1.")
        f.addRow("Індекс камери", self.sp_camera)
        self.sp_cam_delay = QSpinBox()
        self.sp_cam_delay.setRange(0, 500)
        self.sp_cam_delay.setSingleStep(10)
        self.sp_cam_delay.setSuffix(" мс")
        self.sp_cam_delay.setValue(int(round(config.REAL_CAMERA_DELAY_S * 1000)))
        self.sp_cam_delay.setToolTip(
            "На скільки кадр реальної камери знято раніше, ніж отримано (CAMERA_DELAY_S, як --camera-delay).\n"
            f"За замовчуванням {config.REAL_CAMERA_DELAY_S * 1000:.0f} мс — оцінка з живих прогонів. Замале "
            "значення розгойдує камеру навколо людини, що стоїть;\nзавелике лише трохи сповільнює наведення. "
            "Перевірити за своїми прогонами: python analyze.py camdelay runs/<прогони> (docs/REAL_CAMERA.md).\n"
            "У симуляції не діє — там «Латентність камери».")
        f.addRow("Затримка камери", self.sp_cam_delay)
        self.sp_cam_delay.valueChanged.connect(self._on_options_changed)
        v.addWidget(g)

        g = QGroupBox("Сервоприводи (Arduino)")
        g.setToolTip("Завжди справжні серво: Arduino з pan_tilt_control.ino по Serial.")
        f = QFormLayout(g)
        row = QHBoxLayout()
        self.cb_port = compact_combo(QComboBox())
        self.cb_port.setEditable(True)
        self.cb_port.setToolTip("Serial-порт Arduino (COM3 тощо). Можна вписати вручну. "
                                "Закрийте Serial Monitor в Arduino IDE — інакше порт зайнятий.")
        self.bt_ports = QToolButton()
        self.bt_ports.setText("⟳")
        self.bt_ports.setToolTip("Оновити список портів")
        self.bt_ports.clicked.connect(self._refresh_ports)
        row.addWidget(self.cb_port)
        row.addWidget(self.bt_ports)
        f.addRow("COM-порт", row)
        self.ch_calibrate = QCheckBox("Калібрувати потенціометри при старті")
        self.ch_calibrate.setToolTip("Серво по черзі повільно пройдуть свої межі (~10–20 с), калібрування "
                                     "збережеться в EEPROM. Потрібно один раз і після зміни меж "
                                     "або перестановки кронштейна.")
        f.addRow(self.ch_calibrate)
        self.ch_log = QCheckBox("Записувати прогін у runs/")
        self.ch_log.setChecked(True)
        self.ch_log.setToolTip("Записати прогін у runs/<дата>_<сценарій>_<режим>/: frames/servo/truth/"
                               "events/cmds.csv і config.json (опис — docs/METRICS.md).\n"
                               "Метрики: python analyze.py run <папка> --plot")
        f.addRow(self.ch_log)
        v.addWidget(g)

        v.addWidget(self._build_pipeline_group())

        g = QGroupBox("Параметри симуляції")
        self.sim_group = g
        f = QFormLayout(g)
        f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.cb_res = QComboBox()
        for w, h in RESOLUTIONS:
            self.cb_res.addItem(f"{w}×{h}", (w, h))
        self.cb_res.setToolTip("Роздільність кадру віртуальної камери. Більша — точніше, але повільніший рендер.")
        f.addRow("Роздільність", self.cb_res)
        self.cb_scenario = QComboBox()
        for key in settings.SCENARIOS:
            self.cb_scenario.addItem(SCENARIO_NAMES[key], key)
            self.cb_scenario.setItemData(self.cb_scenario.count() - 1, SCENARIO_TIPS[key],
                                         Qt.ItemDataRole.ToolTipRole)
        self.cb_scenario.currentIndexChanged.connect(
            lambda _: self.cb_scenario.setToolTip(SCENARIO_TIPS[self.cb_scenario.currentData()]))
        self.cb_scenario.setToolTip(SCENARIO_TIPS[self.cb_scenario.currentData()])
        compact_combo(self.cb_res)
        compact_combo(self.cb_scenario)
        f.addRow("Сценарій", self.cb_scenario)
        self.sp_speed = self._dspin(0.2, MAX_SPEED_M_S, settings.DEFAULT_SPEED_M_S, 0.5, " м/с",
                                    f"Середня лінійна швидкість цілі вздовж траєкторії, 0.2–{MAX_SPEED_M_S:.0f} м/с.\n"
                                    "Кутова швидкість ≈ лінійна / відстань: 8 м/с на 8 м ≈ 57 °/с. "
                                    "Серво повертається до ~150 °/с (обмеження регулятора), тож на великих "
                                    "швидкостях ціль вилітатиме з кадру.\n"
                                    "Сценарій C1 її не використовує: там кутова швидкість росте "
                                    "ступенями 10, 20, … 90 °/с.")
        f.addRow("Швидкість об'єкта", self.sp_speed)
        self.sp_distance = self._dspin(3.0, 40.0, settings.DEFAULT_DISTANCE_M, 0.5, " м",
                                       "Середня відстань від установки до цілі. Ближче — та сама швидкість "
                                       "дає більшу кутову швидкість, а ціль у кадрі більша.")
        f.addRow("Відстань до цілі", self.sp_distance)
        # Не нижче 2.5 м: траєкторії коливаються по висоті на ±1.2 м, а камера (на 1.2 м)
        # нижче горизонту не опускається (tilt 180° -- горизонт, це межа TILT_MAX).
        self.sp_height = self._dspin(2.5, 10.0, settings.DEFAULT_HEIGHT_M, 0.5, " м",
                                     "Висота центру траєкторії над землею (камера — на 1.2 м і нижче "
                                     "горизонту не дивиться, тому не менше 2.5 м).\n"
                                     "Сценарії sweep, overhead, dome, random її не використовують: "
                                     "висоту в них задає кут tilt.")
        f.addRow("Висота траєкторії", self.sp_height)
        self.sp_hfov = self._dspin(20.0, 100.0, settings.DEFAULT_HFOV_DEG, 1.0, "°",
                                   "Горизонтальний кут огляду віртуальної камери; вертикальний рахується з "
                                   "пропорції кадру.\nДля порівняння з реальною камерою поставте її кут огляду "
                                   "(CAMERA_HFOV_DEG у config.py).")
        f.addRow("Кут огляду HFOV", self.sp_hfov)
        self.lb_vfov = QLabel()
        self.lb_vfov.setObjectName("status")
        self.lb_vfov.setToolTip("Вертикальний кут огляду пінхол-камери з тією самою фокусною відстанню")
        f.addRow(self.lb_vfov)
        self.sp_size = self._dspin(0.2, 3.0, settings.DEFAULT_TARGET_SIZE_M, 0.1, " м",
                                   "Розмах цілі-дрона (від пропелера до пропелера). Замала далеко — "
                                   "детектор її не побачить (MIN_CONTOUR_AREA).")
        f.addRow("Розмір цілі", self.sp_size)
        self.sp_latency = QSpinBox()
        self.sp_latency.setRange(0, 500)
        self.sp_latency.setSingleStep(10)
        self.sp_latency.setSuffix(" мс")
        self.sp_latency.setValue(int(round(settings.DEFAULT_LATENCY_S * 1000)))
        self.sp_latency.setToolTip("Імітована затримка камери: кадр показує сцену такою, якою вона "
                                   "була стільки мілісекунд тому.\nРегулятор вважає її рівною CAMERA_DELAY_S "
                                   "(50 мс); інше значення перевіряє вплив помилки цієї оцінки.")
        f.addRow("Латентність камери", self.sp_latency)
        self.sp_distractors = QSpinBox()
        self.sp_distractors.setRange(0, MAX_DISTRACTORS)
        f.addRow("Відволікачі", self.sp_distractors)
        self.cb_dist_mode = compact_combo(QComboBox())
        self.cb_dist_mode.addItem("Фіксована", None)
        self.cb_dist_mode.addItem("Випадкова (seed)", "random")
        self.cb_dist_mode.setToolTip(
            "Фіксована — перші 3 відволікачі як в експериментах docs/MEMORY.md (назустріч, слідом, "
            "назустріч ближче), решта — однакові щоразу.\nВипадкова — усі згенеровано з seed: різні "
            "поведінки (назустріч, слідом/попереду, зависає біля шляху цілі, власний шлях), розміри, "
            "відтінки червоного; частина блимає. Той самий seed — та сама сцена.")
        f.addRow("Розстановка", self.cb_dist_mode)
        row = QHBoxLayout()
        self.sp_dist_seed = QSpinBox()
        self.sp_dist_seed.setRange(0, 99999)
        self.sp_dist_seed.setValue(1)
        self.sp_dist_seed.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.sp_dist_seed.setToolTip("Seed випадкової розстановки відволікачів (пишеться в config.json "
                                     "прогону — сцену можна відтворити: --distractor-seed).")
        self.bt_dist_seed = QToolButton()
        self.bt_dist_seed.setText("🎲")
        self.bt_dist_seed.setToolTip("Новий випадковий seed")
        self.bt_dist_seed.clicked.connect(lambda: self.sp_dist_seed.setValue(random.randrange(100000)))
        row.addWidget(self.sp_dist_seed)
        row.addWidget(self.bt_dist_seed)
        f.addRow("Seed", row)
        for w in (self.cb_res, self.cb_scenario, self.cb_dist_mode):
            w.currentIndexChanged.connect(self._on_options_changed)
        for w in (self.sp_speed, self.sp_distance, self.sp_height, self.sp_hfov, self.sp_size,
                  self.sp_distractors, self.sp_dist_seed):
            w.valueChanged.connect(self._on_options_changed)
        v.addWidget(g)
        v.addWidget(self._build_video_group())

        row = QHBoxLayout()
        self.bt_start = QPushButton("▶  Старт")
        self.bt_start.setObjectName("start")
        self.bt_start.clicked.connect(self.start)
        self.bt_start.setToolTip("Відкрити порт Arduino, (за потреби) відкалібрувати, повести камеру "
                                 "в домашню позицію і почати стеження")
        self.bt_stop = QPushButton("■  Стоп")
        self.bt_stop.setObjectName("stop")
        self.bt_stop.clicked.connect(self.stop)
        self.bt_stop.setToolTip("Зупинити стеження, повільно повернути камеру додому, закрити запис прогону")
        self.bt_stop.setEnabled(False)
        row.addWidget(self.bt_start)
        row.addWidget(self.bt_stop)
        v.addLayout(row)
        self.bt_test = QPushButton("🧪  Тест…")
        self.bt_test.clicked.connect(self.open_test)
        self.bt_test.setToolTip("Режим тесту: серія прогонів на штучних сценах -- кілька сценаріїв, "
                                "предикторів, кількостей об'єктів, швидкостей і параметрів траєкторії.\n"
                                "Параметри -- у вікні, що відкриється; результати -- зведення метрик після серії.")
        v.addWidget(self.bt_test)
        self.lb_status = QLabel("Готово до запуску")
        self.lb_status.setObjectName("status")
        self.lb_status.setWordWrap(True)
        # Шлях прогону -- одне довге «слово»: без Ignored він розпирав би панель.
        self.lb_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lb_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.lb_status)
        v.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(PANEL_WIDTH)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Смуга прокрутки завжди на місці: інакше при її появі ширина вмісту стрибає.
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        # Горизонтально панель не прокручується ніколи. Інакше, якщо вміст хоч трохи
        # ширший, QScrollArea при переході фокуса (Старт -> Стоп) підсуває до нього
        # вміст убік, і панель «їде».
        hbar = scroll.horizontalScrollBar()
        hbar.valueChanged.connect(lambda v: v and hbar.setValue(0))
        self.panel_scroll = scroll
        return scroll

    def _file_row(self, edit, title, filters):
        """Рядок «поле шляху + …» для вибору файлу."""
        row = QHBoxLayout()
        edit.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        edit.setClearButtonEnabled(True)
        bt = QToolButton()
        bt.setText("…")
        bt.setToolTip("Вибрати файл")

        def pick():
            start = os.path.dirname(edit.text()) if edit.text() else os.getcwd()
            path, _ = QFileDialog.getOpenFileName(self, title, start, filters)
            if path:
                edit.setText(path)

        bt.clicked.connect(pick)
        edit.textChanged.connect(self._on_options_changed)
        row.addWidget(edit, 1)
        row.addWidget(bt)
        return row, bt

    def _build_video_group(self):
        """Група «360-відео»: панорама як фон віртуальної камери (docs/VIDEO360.md)."""
        g = QGroupBox("360-відео (замість 3D-сцени)")
        self.video_group = g
        f = QFormLayout(g)
        f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.ed_video = QLineEdit()
        self.ed_video.setPlaceholderText("порожньо — 3D-сцена")
        self.ed_video.setToolTip("Відео 360° у форматі equirectangular (кадр 2:1), знято нерухомою камерою.\n"
                                 "Кадр віртуальної камери — перспективна проєкція панорами на поточні кути "
                                 "серво.\nEAC з YouTube спершу перетворити (docs/VIDEO360.md). "
                                 "Тестове: python tools/make_test360.py")
        row, self.bt_video = self._file_row(self.ed_video, "360-відео",
                                            "Відео (*.mp4 *.mkv *.webm *.mov *.avi);;Усі файли (*)")
        f.addRow("Файл", row)
        self.bt_catalog = QPushButton("📂  Каталог відео…")
        self.bt_catalog.setToolTip("Тестове відео з розміткою (створюється на місці), відео 360° для "
                                   "завантаження (Salient360, Wikimedia Commons)\nі посилання на набори "
                                   "даних з людьми та дронами. Вибране відео підставляється сюди.")
        self.bt_catalog.clicked.connect(self.open_video_catalog)
        f.addRow(self.bt_catalog)
        self.cb_video_target = compact_combo(QComboBox())
        self.cb_video_target.addItem("Віртуальний дрон", "drone")
        self.cb_video_target.addItem("Об'єкт у відео", "video")
        self.cb_video_target.setToolTip(
            "Віртуальний дрон — летить за сценарієм поверх відео, правда точна (усі метрики).\n"
            "Об'єкт у відео — ціль уже є у відео (людина, машина, птах…); сценарій і параметри дрона "
            "не діють,\nдетектори людей і облич дозволені. Похибку наведення можна порахувати лише "
            "з розміткою.")
        self.cb_video_target.currentIndexChanged.connect(self._on_options_changed)
        f.addRow("Ціль", self.cb_video_target)
        self.sp_video_yaw = QDoubleSpinBox()
        self.sp_video_yaw.setMinimumWidth(96)
        self.sp_video_yaw.setRange(-180.0, 180.0)
        self.sp_video_yaw.setSingleStep(15.0)
        self.sp_video_yaw.setDecimals(1)
        self.sp_video_yaw.setSuffix("°")
        self.sp_video_yaw.setWrapping(True)
        self.sp_video_yaw.setToolTip("Куди дивиться «перед» відео (центр панорами): 0 — у домашній позиції "
                                     "камера бачить центр відео;\nдодатний — «перед» відео ліворуч. "
                                     "Перегляд — у вставці «Кадр камери» до старту.")
        f.addRow("Поворот відео", self.sp_video_yaw)
        self.sp_video_pitch = self._dspin(-45.0, 45.0, 0.0, 0.5, "°",
                                          "Вирівнювання горизонту: підняти «перед» відео (додатний — вгору).\n"
                                          "У вставці до старту горизонт відео має лягти на пунктир.")
        f.addRow("Нахил горизонту", self.sp_video_pitch)
        self.sp_video_roll = self._dspin(-45.0, 45.0, 0.0, 0.5, "°",
                                         "Завал горизонту: поворот відео навколо його осі «вперед».\n"
                                         "У вставці до старту горизонт відео має лягти на пунктир.")
        f.addRow("Завал горизонту", self.sp_video_roll)
        self.sp_video_start = self._dspin(0.0, 36000.0, 0.0, 1.0, " с",
                                          "З якої секунди відео починати (і показувати у вставці до старту).")
        f.addRow("Початок", self.sp_video_start)
        self.cb_video_loop = compact_combo(QComboBox())
        self.cb_video_loop.addItem("З початку", "restart")
        self.cb_video_loop.addItem("Туди-назад", "pingpong")
        self.cb_video_loop.addItem("Ні (стоп-кадр)", "off")
        self.cb_video_loop.setToolTip(
            "Що робити, коли відео скінчилося:\n"
            "З початку — знову з кадру 0.\n"
            "Туди-назад — кожен другий повтор у зворотному напрямку (0 → кінець → 0 → …), без стрибка\n"
            "сцени на стику; кадри тримаються в пам'яті (до 2 ГБ), що не влізло — декодується назад повільніше.\n"
            "Ні — лишається останній кадр.")
        self.cb_video_loop.currentIndexChanged.connect(self._on_options_changed)
        f.addRow("Повтор", self.cb_video_loop)
        self.cb_video_width = compact_combo(QComboBox())
        for text, value in (("Без зменшення", None), ("3840 px (4K)", 3840), ("2880 px", 2880),
                            ("1920 px", 1920)):
            self.cb_video_width.addItem(text, value)
        self.cb_video_width.setToolTip("Зменшити панораму перед проєкцією: для 6K–8K відео — швидше і менше "
                                       "пам'яті.\nДля кадру 640 px з HFOV 60° потрібно ≈ 3840 px "
                                       "(менше — картинка розмита).")
        f.addRow("Ширина панорами", self.cb_video_width)
        for w in (self.sp_video_yaw, self.sp_video_pitch, self.sp_video_roll, self.sp_video_start):
            w.valueChanged.connect(self._on_options_changed)
        self.ed_video_truth = QLineEdit()
        self.ed_video_truth.setPlaceholderText("необов'язково")
        self.ed_video_truth.setToolTip("CSV розмітки цілі у відео (для «Об'єкт у відео»): стовпці t або frame, "
                                       "lon_deg/lat_deg або u_px/v_px,\nнеобов'язково visible. З нею в прогоні "
                                       "є phi_ref і рахуються похибки наведення (docs/VIDEO360.md).")
        row, self.bt_video_truth = self._file_row(self.ed_video_truth, "Розмітка цілі",
                                                  "CSV (*.csv);;Усі файли (*)")
        f.addRow("Розмітка", row)
        self.lb_video_info = QLabel()
        self.lb_video_info.setObjectName("status")
        self.lb_video_info.setWordWrap(True)
        self.lb_video_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        f.addRow(self.lb_video_info)
        return g

    def video_path(self):
        return self.ed_video.text().strip() or None

    def open_video_catalog(self):
        from gui_video360 import VideoCatalogDialog
        dlg = VideoCatalogDialog(self)
        dlg.chosen.connect(self._use_catalog_video)
        dlg.exec()

    def _use_catalog_video(self, video, truth, target):
        self.ed_video.setText(video)
        self.cb_video_target.setCurrentIndex(self.cb_video_target.findData(target))
        self.ed_video_truth.setText(truth)

    def _video_preview(self):
        """Кадр камери в домашній позиції з поточного 360-відео (до старту): горизонт -- пунктир."""
        path = self.video_path()
        if path is None or not self.rb_sim.isChecked() or not os.path.isfile(path):
            return None
        import cv2
        key = (path, self.sp_video_start.value())
        if getattr(self, "_pv_key", None) != key:
            cap = cv2.VideoCapture(path)
            if self.sp_video_start.value() > 0:
                cap.set(cv2.CAP_PROP_POS_MSEC, self.sp_video_start.value() * 1000.0)
            ok, pano = cap.read()
            cap.release()
            crop = detect_letterbox(pano) if ok else None
            if crop is not None:
                pano = np.ascontiguousarray(pano[crop[1]:crop[3], crop[0]:crop[2]])
            self._pv_key, self._pv_pano = key, (pano if ok else None)
        if self._pv_pano is None:
            return None
        w, h = self.cb_res.currentData()
        pkey = (w, h, self.sp_hfov.value(), self.sp_video_yaw.value(), self.sp_video_pitch.value(),
                self.sp_video_roll.value())
        if getattr(self, "_pv_proj_key", None) != pkey:
            self._pv_proj_key, self._pv_proj = pkey, EquirectProjector(*pkey)
        yaw, pitch = settings.map_servo_to_camera(*settings.SIM_HOME)
        img = self._pv_proj.render(self._pv_pano, yaw, pitch)
        # Горизонт світу в домашній позиції (pitch 0) -- середній рядок кадру.
        y = h // 2
        for x in range(0, w, 16):
            cv2.line(img, (x, y), (min(x + 8, w - 1), y), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "horizon", (6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(img, (w // 2, h // 2), (255, 255, 0), cv2.MARKER_CROSS, 16, 1)
        return img

    def video_is_target(self):
        return self.video_path() is not None and self.cb_video_target.currentData() == "video"

    def _video_info(self):
        """Короткий опис файлу відео під полем (розмір, частота) або помилка; кешується за шляхом."""
        path = self.video_path()
        if path is None:
            return ""
        cache = getattr(self, "_video_info_cache", None)
        if cache is not None and cache[0] == path:
            return cache[1]
        import cv2
        if not os.path.isfile(path):
            text = "⚠ Файл не знайдено"
        else:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                text = "⚠ OpenCV не відкриває цей файл"
            else:
                w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 0
                n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                ok, first = cap.read()
                crop = detect_letterbox(first) if ok else None
                text = f"{w}×{h}, {fps:.0f} кадр/с" + (f", {n / fps:.1f} с" if fps and n else "")
                if crop is not None:
                    w, h = crop[2] - crop[0], crop[3] - crop[1]
                    text += f" — чорні смуги обрізаються, панорама {w}×{h}"
                if h and abs(w / h - 2.0) > 0.05:
                    text += " — ⚠ не 2:1, можливо не equirectangular"
                cap.release()
        self._video_info_cache = (path, text)
        return text

    def _fit_panel_width(self):
        """Ширина лівої панелі -- не менше за мінімальну ширину вмісту.

        Мінімум вмісту залежить від шрифту системи і масштабу (стилі застосовуються
        під час показу), тому рахується в showEvent, а не під час створення.
        """
        scroll = self.panel_scroll
        panel = scroll.widget()
        panel.ensurePolished()
        panel.layout().activate()
        need = (panel.minimumSizeHint().width() + scroll.verticalScrollBar().sizeHint().width()
                + 2 * scroll.frameWidth())
        scroll.setFixedWidth(max(PANEL_WIDTH, need))

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_panel_width()

    @staticmethod
    def _registry_combo(registry, default, **where):
        """Список компонентів з реєстру: текст -- meta title, дані -- ім'я, підказка -- meta tip."""
        cb = QComboBox()
        for name in registry.names(**where):
            meta = registry.meta(name)
            cb.addItem(meta["title"], name)
            cb.setItemData(cb.count() - 1, meta.get("tip", ""), Qt.ItemDataRole.ToolTipRole)
        compact_combo(cb)
        i = cb.findData(default)
        cb.setCurrentIndex(max(i, 0))

        def sync_tip(_=None):
            name = cb.currentData()
            cb.setToolTip(registry.meta(name).get("tip", "") if name else "")
        cb.currentIndexChanged.connect(sync_tip)
        sync_tip()
        return cb

    def _build_pipeline_group(self):
        """Детектор, вибір цілі, прогноз руху і горизонт -- з реєстрів (нові з'являються самі)."""
        g = QGroupBox("Конвеєр")
        g.setToolTip("Компоненти обробки кадру. Списки заповнюються з реєстрів (tracker/registry.py): "
                     "новий детектор, селектор чи предиктор з'являється тут без змін у GUI.")
        self.pipe_group = g
        f = QFormLayout(g)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.cb_detector = self._registry_combo(DETECTORS, "red_blob")
        f.addRow("Детектор", self.cb_detector)
        self.cb_selector = self._registry_combo(SELECTORS, "primary")
        f.addRow("Вибір цілі", self.cb_selector)
        self.cb_predictor = self._registry_combo(PREDICTORS, "ema")
        f.addRow("Прогноз руху", self.cb_predictor)
        self.sp_horizon = QSpinBox()
        self.sp_horizon.setRange(0, 1000)
        self.sp_horizon.setSingleStep(10)
        self.sp_horizon.setSuffix(" мс")
        self.sp_horizon.setValue(250)
        self.sp_horizon.setToolTip("Горизонт прогнозу: на скільки вперед предиктор зсуває ціль, щоб "
                                   "компенсувати затримку контуру (≈ τ_Σ з analyze.py latency).\n"
                                   "Для режиму без прогнозу не використовується.")
        f.addRow("Горизонт", self.sp_horizon)

        # Вимірювальний фронтенд людини/обличчя для методів компенсації затримки
        # (tracker/prediction/measure.py, docs/PEOPLE_MEASUREMENT.md) -- як --predictor-param.
        self.cb_people = compact_combo(QComboBox())
        for text, key, tip in (
                ("Авто: люди й обличчя", "auto",
                 "Для детекторів людей і облич (label person/face) -- точка наведення з урахуванням "
                 "обрізаних краєм кадру країв і розміру цілі, шум ∝ розміру рамки; для дрона -- центр рамки."),
                ("Для всіх цілей", "on", "Фронтенд і для об'єктів без класу (червоний дрон)."),
                ("Вимкнено: центр рамки", "off",
                 "Як до фронтенду: центр рамки зі сталим шумом (для порівняння «як було»).")):
            self.cb_people.addItem(text, key)
            self.cb_people.setItemData(self.cb_people.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        self.cb_people.setToolTip(
            "Вимірювання цілі для методів компенсації затримки (people). Людина й обличчя зблизька -- "
            "не точкова ціль: рамку обрізає край кадру, вона «дихає» на градуси.\n"
            "Фронтенд перетворює рамку на точку наведення з дисперсією; прогноз (фільтр, TA-IMM-FF) той самий. "
            "docs/PEOPLE_MEASUREMENT.md")
        f.addRow("Вимірювання цілі", self.cb_people)
        self.ch_hold = QCheckBox("Утримувати людину, що стоїть")
        self.ch_hold.setChecked(bool(config.BOX_HOLD))
        self.ch_hold.setToolTip(
            "Вісь стоїть, поки точка наведення в межах частини рамки (≤ 0.2 пів кута огляду), і рушає, "
            "коли вийде за неї або ціль справді рухається (> 15 °/с).\nКамера не смикається за тремтінням "
            "рамки людини, що стоїть (hold). Лише для людей і облич.")
        f.addRow(self.ch_hold)
        self.sp_r_rel = QSpinBox()
        self.sp_r_rel.setRange(1, 30)
        self.sp_r_rel.setSuffix(" % розміру")
        self.sp_r_rel.setValue(int(round(config.BOX_R_REL * 100)))
        self.sp_r_rel.setToolTip(
            "Шум краю рамки як частка її розміру (meas_r_rel, за замовч. 4 %). Більше -- камера спокійніша, "
            "але трохи більше запізнюється.\nНа відтворенні живих прогонів 8 % зменшує рух камери з TA-IMM-FF "
            "на ~20 %. Лише для людей і облич.")
        f.addRow("Шум рамки", self.sp_r_rel)
        self.ch_imm = QCheckBox("IMM: модель маневру (TA-IMM-FF)")
        self.ch_imm.setChecked(bool(config.TAIMM_IMM))
        self.ch_imm.setToolTip(
            "TA-IMM-FF з двома моделями руху (стала швидкість + маневр Зінгера). Без неї -- лише стала "
            "швидкість (imm=false):\nна справжніх рамках людини камера рухається приблизно в 1.5 раза менше, "
            "але повільніше реагує на розвороти. Лише для TA-IMM-FF.")
        f.addRow(self.ch_imm)
        self.cb_people.currentIndexChanged.connect(self._on_options_changed)
        for w in (self.ch_hold, self.ch_imm):
            w.toggled.connect(self._on_options_changed)
        self.sp_r_rel.valueChanged.connect(self._on_options_changed)

        self.lb_pipe_warn = QLabel()
        self.lb_pipe_warn.setObjectName("status")
        self.lb_pipe_warn.setWordWrap(True)
        f.addRow(self.lb_pipe_warn)
        for w in (self.cb_detector, self.cb_selector, self.cb_predictor):
            w.currentIndexChanged.connect(self._on_options_changed)
        return g

    def pipeline_warning(self):
        """Попередження про несумісний вибір (детектор лише для реальної камери в симуляції)."""
        meta = DETECTORS.meta(self.cb_detector.currentData())
        if not self.rb_sim.isChecked() and self.sp_cam_delay.value() < 100:
            return (f"⚠ Затримка камери {self.sp_cam_delay.value()} мс замала: реальна — 120–220 мс "
                    f"(analyze.py camdelay). З меншою камера розгойдується і губить людину; "
                    f"рекомендовано {config.REAL_CAMERA_DELAY_S * 1000:.0f} мс.")
        if self.rb_sim.isChecked() and self.video_path() is not None and not os.path.isfile(self.video_path()):
            return "⚠ Файл 360-відео не знайдено."
        if self.rb_sim.isChecked() and not self.video_is_target() and not meta.get("sim_ok", True):
            return (f"⚠ «{meta['title']}» працює лише з реальною камерою: у віртуальній сцені "
                    "таких об'єктів немає, камера стоятиме.")
        return ""

    @staticmethod
    def _dspin(lo, hi, value, step, suffix, tip):
        s = QDoubleSpinBox()
        s.setMinimumWidth(96)
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(1)
        s.setSuffix(suffix)
        s.setValue(value)
        s.setToolTip(tip)
        return s

    def _refresh_ports(self):
        current = self.cb_port.currentText()
        self.cb_port.clear()
        try:
            from serial.tools import list_ports
            ports = sorted(p.device for p in list_ports.comports())
        except Exception:
            ports = []
        self.cb_port.addItems(ports)
        compact_combo(self.cb_port)  # ширина розкритого списку -- під нові пункти
        if current:
            self.cb_port.setCurrentText(current)

    def _on_options_changed(self, *_):
        self._update_enabled()
        self._mark_dirty()

    def _update_enabled(self):
        running = self.worker is not None
        sim = self.rb_sim.isChecked()
        for w in (self.rb_camera, self.rb_sim):
            w.setEnabled(not running)
        self.sp_camera.setEnabled(not running and not sim)
        self.sp_cam_delay.setEnabled(not running and not sim)
        self.cb_port.setEnabled(not running)
        self.bt_ports.setEnabled(not running)
        self.ch_calibrate.setEnabled(not running)
        self.ch_log.setEnabled(not running)
        self.sim_group.setEnabled(not running and sim)
        self.video_group.setEnabled(not running and sim)
        has_video = self.video_path() is not None
        for w in (self.cb_video_target, self.sp_video_yaw, self.sp_video_pitch, self.sp_video_roll,
                  self.sp_video_start, self.cb_video_loop, self.cb_video_width):
            w.setEnabled(has_video)
        self.ed_video_truth.setEnabled(self.video_is_target())
        self.bt_video_truth.setEnabled(self.video_is_target())
        self.lb_video_info.setText(self._video_info())
        self.lb_video_info.setVisible(has_video)
        # Ціль з відео рухається сама: сценарій і параметри дрона не діють.
        for w in (self.cb_scenario, self.sp_speed, self.sp_height, self.sp_size):
            w.setEnabled(not self.video_is_target())
        self.pipe_group.setEnabled(not running)
        warn = self.pipeline_warning()
        self.lb_pipe_warn.setText(warn)
        self.lb_pipe_warn.setVisible(bool(warn))
        self.sp_horizon.setEnabled(not running and
                                   PREDICTORS.meta(self.cb_predictor.currentData()).get("mode") != "reactive")
        accepted = self._predictor_accepts()
        people_on = self.cb_people.currentData() != "off"
        self.cb_people.setEnabled(not running and "people" in accepted)
        self.ch_hold.setEnabled(not running and "hold" in accepted and people_on)
        self.sp_r_rel.setEnabled(not running and "meas_r_rel" in accepted and people_on)
        self.ch_imm.setEnabled(not running and "imm" in accepted)
        self.bt_start.setEnabled(not running)
        self.bt_test.setEnabled(not running)
        self.bt_stop.setEnabled(running)
        w, h = self.cb_res.currentData()
        self.lb_vfov.setText(f"VFOV = {settings.vfov_from_hfov(self.sp_hfov.value(), w, h):.1f}° "
                             f"— з пропорції кадру {w}×{h}")
        n = self.sp_distractors.value()
        self.cb_dist_mode.setEnabled(n > 0)
        self.sp_dist_seed.setEnabled(n > 0 and self.distractor_seed() is not None)
        self.bt_dist_seed.setEnabled(self.sp_dist_seed.isEnabled())
        self.sp_distractors.setToolTip(self._distractors_tip())

    def distractor_seed(self):
        """None -- фіксована розстановка відволікачів, інакше seed випадкової."""
        return self.sp_dist_seed.value() if self.cb_dist_mode.currentData() == "random" else None

    def _distractors_tip(self):
        head = (f"Додаткові червоні дрони-відволікачі (0–{MAX_DISTRACTORS}). З'являються по черзі з 1.5 с — "
                "після захоплення цілі.\nПеревірка вибору цілі «Пам'ять про об'єкт» (docs/MEMORY.md).")
        specs = distractor_specs(self.sp_distractors.value(), self.distractor_seed(),
                                 self.cb_scenario.currentData())
        if not specs:
            return head
        return head + "\n\nПоточні:\n" + "\n".join(f"{i}. {s.describe()}" for i, s in enumerate(specs, 1))

    def sim_params(self):
        w, h = self.cb_res.currentData()
        return SimParams(width=w, height=h, hfov_deg=self.sp_hfov.value(), distance_m=self.sp_distance.value(),
                         speed_m_s=self.sp_speed.value(), height_m=self.sp_height.value(),
                         target_size_m=self.sp_size.value(), latency_s=self.sp_latency.value() / 1000.0,
                         distractors=self.sp_distractors.value(), distractor_seed=self.distractor_seed(),
                         video_path=self.video_path(), video_target=self.cb_video_target.currentData(),
                         video_yaw_deg=self.sp_video_yaw.value(), video_pitch_deg=self.sp_video_pitch.value(),
                         video_roll_deg=self.sp_video_roll.value(), video_start_s=self.sp_video_start.value(),
                         video_loop=self.cb_video_loop.currentData(),
                         video_max_width=self.cb_video_width.currentData(),
                         video_truth=(self.ed_video_truth.text().strip() or None) if self.video_is_target()
                         else None)

    def mode_text(self):
        if self.worker is not None and getattr(self.worker, "current_text", None):
            return self.worker.current_text  # режим тесту: поточний прогін серії
        if self.rb_sim.isChecked():
            if self.video_is_target():
                src = f"360-відео {os.path.basename(self.video_path())} · ціль у відео"
            else:
                src = f"Симуляція · {SCENARIO_NAMES[self.cb_scenario.currentData()]}"
                if self.video_path():
                    src += f" · фон 360 {os.path.basename(self.video_path())}"
            n = self.sp_distractors.value()
            if n:
                seed = self.distractor_seed()
                src += f" · відволікачів {n}" + (f" (seed {seed})" if seed is not None else "")
        else:
            src = f"Реальна камера #{self.sp_camera.value()}"
        return (f"{src} · {self.cb_detector.currentText()} · {self.cb_selector.currentText()} · "
                f"{self.cb_predictor.currentText()} · серво {self.cb_port.currentText().strip() or '—'}")

    # ---- старт / стоп ----
    def _predictor_accepts(self):
        """Імена параметрів конструктора обраного предиктора."""
        try:
            return set(inspect.signature(PREDICTORS.factory(self.cb_predictor.currentData())).parameters)
        except (TypeError, ValueError, KeyError):
            return set()

    def predictor_params(self):
        """Параметри предиктора з панелі (як --predictor-param), лише ті, які він приймає."""
        people = self.cb_people.currentData()
        params = {"people": people, "hold": self.ch_hold.isChecked(),
                  "meas_r_rel": self.sp_r_rel.value() / 100.0, "imm": self.ch_imm.isChecked()}
        if PREDICTORS.factory(self.cb_predictor.currentData()).__name__ == "BoxAwarePredictor":
            params = {"hold": self.ch_hold.isChecked()}  # box має власну обробку рамки
        accepted = self._predictor_accepts()
        return {k: v for k, v in params.items() if k in accepted}

    def options(self):
        """PipelineOptions з панелі -- ті самі, що збирає main.py з аргументів."""
        sim = self.rb_sim.isChecked()
        return PipelineOptions(source="sim" if sim else "camera", driver="serial",
                               port=self.cb_port.currentText().strip() or None,
                               camera_index=self.sp_camera.value(),
                               calibrate=self.ch_calibrate.isChecked(),
                               scenario=self.cb_scenario.currentData(), sim_params=self.sim_params(),
                               detector=self.cb_detector.currentData(),
                               selector=self.cb_selector.currentData(),
                               predictor=self.cb_predictor.currentData(),
                               predictor_params=self.predictor_params(),
                               horizon_s=self.sp_horizon.value() / 1000.0,
                               # Як --camera-delay: для симуляції None -- CAMERA_DELAY_S з config.py.
                               camera_delay_s=None if sim else self.sp_cam_delay.value() / 1000.0)

    def start(self):
        if self.worker is not None:
            return
        if not self.cb_port.currentText().strip():
            self.lb_status.setText("Вкажіть COM-порт Arduino.")
            return
        opts = self.options()
        self.overview.set_target_size(self.sp_size.value())
        self._payload = None
        self._run_t0 = None
        self.view.inset.set_image(None)
        self.worker = PipelineWorker(opts, log_dir="runs" if self.ch_log.isChecked() else None)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.status.connect(self.lb_status.setText)
        self.worker.finished.connect(self._on_finished)
        self._update_enabled()
        self.worker.start()

    def stop(self):
        if self.worker is not None:
            self.lb_status.setText("Зупинка…")
            self.bt_stop.setEnabled(False)
            self.worker.stop()

    def _on_finished(self, error):
        saved = None
        series = None
        if self.worker is not None:
            self.worker.join(2.0)
            saved = self.worker.logger.path if self.worker.logger else None
            series = self.worker if hasattr(self.worker, "series_dir") else None
        self.worker = None
        text = f"Помилка: {error}" if error else "Зупинено"
        if saved:
            text += f". Прогін: {saved} (python analyze.py run {saved} --plot)"
        if series is not None:
            text = (f"{'Помилка: ' + error + '. ' if error else ''}Тест: виконано {len(series.done_runs)} з "
                    f"{series.total} прогонів · {series.series_dir}")
        self.lb_status.setText(text)
        self._update_enabled()
        self._mark_dirty()
        if self._series_dir:
            path, self._series_dir = self._series_dir, None
            ResultsDialog(self, path).exec()

    # ---- режим тесту ----
    def open_test(self):
        """Модальне вікно плану серії; «Запустити» -- серія у фоновому потоці."""
        if self.worker is not None:
            return
        port = self.cb_port.currentText().strip()
        dlg = TestDialog(self, self._test_plan, SCENARIO_NAMES, port)
        if dlg.exec() != TestDialog.DialogCode.Accepted or dlg.result_plan() is None:
            return
        self._test_plan = dlg.result_plan()
        self.start_series(self._test_plan)

    def start_series(self, plan):
        """Запуск серії тестів за планом (порт, роздільність, кут огляду, затримка, розмір цілі -- з панелі)."""
        if self.worker is not None:
            return
        if not self.cb_port.currentText().strip():
            self.lb_status.setText("Вкажіть COM-порт Arduino.")
            return
        base = self.options()
        self.overview.set_target_size(self.sp_size.value())
        self._payload = None
        self._run_t0 = None
        self._series_dir = None
        self.view.inset.set_image(None)
        self.worker = SeriesWorker(base, plan)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.status.connect(self.lb_status.setText)
        self.worker.series_done.connect(self._on_series_done)
        self.worker.finished.connect(self._on_finished)
        self._update_enabled()
        self.worker.start()

    def _on_series_done(self, path):
        self._series_dir = path

    def closeEvent(self, event):
        if self.worker is not None:
            self.worker.stop()
            self.worker.join(3.0)
        super().closeEvent(event)

    # ---- оновлення сцени ----
    def _on_frame(self, payload):
        self._payload = payload
        self._dirty = True

    def _mark_dirty(self):
        self._dirty = True

    def _tick(self):
        if not self._dirty:
            return
        self._dirty = False
        state, payload = self._scene_state()
        w, h = self.view.render_size()
        img = self.overview.render(self.view.orbit, w, h, state)
        self.view.set_image(bgr_to_qimage(img))
        if payload is not None:
            self.view.inset.set_image(bgr_to_qimage(payload["overlay"]))
            self.view.layout_children()
        elif self.worker is None:
            # До старту: кадр з 360-відео в домашній позиції -- для вирівнювання горизонту.
            preview = self._video_preview()
            self.view.inset.set_image(None if preview is None else bgr_to_qimage(preview))
            self.view.layout_children()

    def _scene_state(self):
        """Стан для оглядової сцени: з останнього кадру конвеєра або попередній перегляд."""
        payload = self._payload if self.worker is not None else None
        self.view.mode_text = self.mode_text()
        if payload is None:
            return self._preview_state(), None

        scene = payload["scene"]
        w, h = payload["frame_size"]
        state = {"cmd": (payload["pan"], payload["tilt"]), "meas": payload["meas_scene"],
                 "hfov": payload["hfov"], "aspect": h / w}
        if payload["target"] is not None:
            state["est_dir"] = estimate_direction((payload["target"].x, payload["target"].y),
                                                  payload["frame_angles"], w, h, payload["hfov"])
        if scene is not None:
            state.update(target_pos=scene["target_pos"], visible=scene["visible"], trail=scene["trail"],
                         distractors=scene.get("distractors"))
            t = scene["t_scen"]
            seg = scene["segment"]
            if isinstance(seg, (int, float)):
                extra = f"ω = {seg} °/с"
            else:
                plain = ("complex", "harmonic", "sweep", "overhead", "dome")
                extra = "" if seg in plain else f"фаза: {segment_label(seg)}"
        else:
            if self._run_t0 is None:
                self._run_t0 = payload["t_cap"]
            t = payload["t_cap"] - self._run_t0
            extra = ""
        det = "ціль знайдено" if payload["detection"] is not None else "ціль не знайдено"
        self.view.time_text = f"t = {t:.1f} с"
        self.view.extra_text = f"{extra}{' · ' if extra else ''}{det} · {payload['fps']:.0f} кадр/с"
        return state, payload

    def _preview_state(self):
        """До старту: установка в домашній позиції і (для симуляції) ціль у момент t = 0."""
        self.view.time_text = "t = 0.0 с"
        self.view.extra_text = "Натисніть «Старт»"
        w, h = self.cb_res.currentData()
        state = {"cmd": settings.SIM_HOME, "meas": settings.SIM_HOME, "hfov": self.sp_hfov.value(),
                 "aspect": h / w}
        if self.rb_sim.isChecked() and not self.video_is_target():
            p = self.sim_params()
            traj = make_trajectory(self.cb_scenario.currentData(), p.distance_m, p.speed_m_s, p.height_m)
            state["target_pos"] = np.array(traj.sample(0.0, 0).pos)
            state["trail"] = np.array([traj.sample(t, 0).pos for t in np.arange(0.0, 4.0, 0.05)])
            # Відволікачі -- у момент появи (на старті їх ще немає в кадрі).
            state["distractors"] = [
                {"pos": np.array(d.sample(d.spec.appear_s, 0).pos), "scale": d.spec.scale,
                 "color": DISTRACTOR_COLORS[d.spec.shade], "visible": True}
                for d in make_distractors(self.cb_scenario.currentData(), p.distractors, p.distance_m,
                                          p.speed_m_s, p.height_m, seed=p.distractor_seed)]
            self.overview.set_target_size(p.target_size_m)
        return state


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    pal = app.palette()
    for role, color in ((QPalette.ColorRole.Window, "#1c2027"), (QPalette.ColorRole.Base, "#2c323d"),
                        (QPalette.ColorRole.Text, "#d6dbe3"), (QPalette.ColorRole.WindowText, "#d6dbe3"),
                        (QPalette.ColorRole.Button, "#2f3642"), (QPalette.ColorRole.ButtonText, "#d6dbe3"),
                        (QPalette.ColorRole.Highlight, "#2f6fe4")):
        pal.setColor(role, QColor(color))
    app.setPalette(pal)
    app.setStyleSheet(STYLE)
    win = MainWindow()
    win.show_fitted()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
