"""Graphical interface: a virtual scene and target tracking by a pan-tilt camera (PySide6).

Run: python gui.py

Left panel -- frame source (real camera / simulation), servos (Arduino),
pipeline components (detector, prediction -- lists from the registries of tracker/registry.py;
person and face detectors, the box predictor and the memory selector are not shown in the interface,
they remain in main.py), simulation parameters, Start/Stop, test mode.
The target in the GUI is chosen by the primary selector (the largest/most confident detection).
The main area -- an overview 3D scene from a free camera (LMB -- orbit, wheel --
zoom, RMB -- pan), the "Camera frame" inset -- the tracker frame with overlays.

The pipeline (tracker.pipeline) runs in a separate thread; frames come to the GUI
via a Qt signal, the overview scene is redrawn by a timer (~30 fps).
"""

import inspect
import os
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
from tracker.runlog import finish_run_logging, run_config, start_run_logging
from tracker.sim import Renderer, Scene, SimParams, make_trajectory, settings
from tracker.sim.panorama import EquirectProjector, detect_letterbox
from tracker.sim.trajectory import MAX_SPEED_VAR
from tracker.sim.overview import (COLOR_AXIS, COLOR_CMD, COLOR_EST, COLOR_TRUE, OrbitCamera,
                                  OverviewRenderer, estimate_direction)

TITLE = "Віртуальна сцена: супровід цілі поворотною камерою"

SCENARIO_NAMES = {
    "complex": "Складна 3D-траєкторія по всій сфері",
    "complex_front": "Складна траєкторія в передній півсфері",
    "C1": "C1 — дуга, ω ступенями",
    "C2": "C2 — гармонічний рух",
    "C3": "C3 — різка зміна напрямку",
    "C4": "C4 — рух із зупинками",
    "C5": "C5 — зникнення цілі",
    "sweep": "Горизонтальний проліт (pan 5–175°)",
    "overhead": "Проліт через зеніт (tilt 20–178°)",
    "dome": "Політ по всьому куполу",
    "random": "Випадкові точки по всьому полю",
}
# Scenario tooltips (shown in the list and on the list itself).
SCENARIO_TIPS = {
    "complex": "Складна неперіодична 3D-траєкторія по всій сфері, яку бачить камера: спереду від горизонту "
               "до зеніту, через зеніт позаду установки, від краю до краю по pan;\nрозмахи різної тривалості, "
               "петлі-маневри, ціль то ближче, то далі. Що довший тест і вища швидкість, то більшу частину "
               "сфери охоплено (2 м/с: ~45 % за 1 хв, ~90 % за 4 хв).",
    "complex_front": "Та сама складна неперіодична траєкторія, що й «по всій сфері», але лише перед установкою: "
                     "pan 5–175° (±85° від напрямку вперед), кут місця від 2° до 70° над горизонтом —\nбез зеніту "
                     "й ділянки позаду, камера ніколи не перевертається. Середня лінійна швидкість — та сама, "
                     "що задана.",
    "C1": "Рух по дузі з кутовою швидкістю, що зростає ступенями 10, 20, … 90 °/с по 6 с — для ω_max. "
          "Швидкість об'єкта не використовується.",
    "C2": "Гармонічні коливання по горизонталі й вертикалі з різними періодами.",
    "C3": "Рух ламаною зі сталою швидкістю: різка зміна напрямку у вершинах.",
    "C4": "3D-«вісімка» перед установкою: 3 с руху, 2 с зупинки — перерегулювання і час встановлення.",
    "C5": "3D-«вісімка», ціль періодично зникає на 3–10 кадрів — повторне захоплення.",
    "sweep": "Проліт від лівого до правого краю (pan 5–175°) низько над горизонтом.",
    "overhead": "Проліт спереду через зеніт назад і знову вперед (tilt 178° → 90° → 20°): "
                "камера проходить зеніт і дивиться назад догори ногами.",
    "dome": "Ліссажу по pan і tilt: за кілька циклів ціль проходить усі дозволені кути — "
            "спереду, вгорі й позаду.",
    "random": "Випадкові точки по всьому діапазону кутів, рух між ними по прямій: "
              "різкі зміни напрямку в будь-якій частині поля.",
}
MAX_SPEED_M_S = 30.0  # maximum target speed in the interface, m/s
# Not shown in the interface (remain in main.py: --detector, --mode/--filter, --selector):
# everything related to people and faces.
HIDDEN_DETECTORS = ("yolo_person", "yolox_person", "hog_person", "yunet_face")
HIDDEN_PREDICTORS = ("box",)
SPEED_VAR_TIP = (
    "Зміна швидкості цілі в процесі руху: кожні 1.5–4 с ціль плавно розганяється або гальмує до нової "
    "швидкості з діапазону «швидкість × (1 ± N %)».\nФорма шляху та сама, змінюється темп руху по ньому; "
    "середня швидкість ≈ заданої. Розклад однаковий в усіх тестах (порівняння предикторів на однаковому русі).\n"
    "0 % — сталий темп; 100 % — від зупинки до подвійної швидкості. C1 не використовує.")
RESOLUTIONS = [(640, 480), (800, 600), (1280, 720)]
MAX_RENDER_WIDTH = 1400  # wider -- render smaller and scale
PANEL_WIDTH = 350  # width of the left panel (including the scroll bar), px
WINDOW_SIZE = (1440, 860)  # desired window size; on a smaller screen -- fit to the available area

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
    """Scenario phase label (trajectory.py) -> caption in the plaque."""
    names = {"visible": "ціль видно", "hidden": "ціль прихована", "move": "рух", "stop": "зупинка",
             "front": "спереду", "zenith": "біля зеніту", "back": "позаду"}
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
    """The list does not stretch the panel to the longest item: the widget itself is narrower (the text
    is clipped), and the popup list is as wide as the items."""
    cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    cb.setMinimumContentsLength(min_chars)
    cb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    view = cb.view()
    view.setTextElideMode(Qt.TextElideMode.ElideNone)
    widest = max((view.fontMetrics().horizontalAdvance(cb.itemText(i)) for i in range(cb.count())), default=0)
    view.setMinimumWidth(widest + 40)
    return cb


# ---------------------------------------------------------------- pipeline in a thread
class PipelineWorker(QObject):
    """Builds and runs TrackingPipeline in a background thread.

    frame_ready(dict) -- the state of each frame (frame with overlays, angles, target,
    scene state); status(str) -- messages; finished(str) -- error text
    or an empty string.
    """

    frame_ready = Signal(object)
    status = Signal(str)
    finished = Signal(str)

    def __init__(self, opts, log_dir=None):
        super().__init__()
        self.opts = opts
        self.log_dir = log_dir  # None -- the run is not recorded, otherwise the runs folder (runs)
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
                self.status.emit("Камера рухається в домашню позицію…")
                self.pipeline.home(details="start")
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
                # As in main.py: home (without waiting), close the log, the driver and the camera.
                for action in (lambda: p.home(wait=False, details="exit"),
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
                                          state["detections"], ctx=state["ctx"],
                                          searching=state.get("searching", False))
        payload["scene"] = p.camera.scene_state() if hasattr(p.camera, "scene_state") else None
        # Camera angle for the overview scene: measured at the moment the frame shows
        # (in simulation -- t_display), otherwise now.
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


# ---------------------------------------------------------------- "Camera frame" inset
from gui_testmode import ResultsDialog, TestDialog, TestPlan, make_series_worker  # noqa: E402

# Test mode: a series of runs on synthetic scenes (gui_testmode.py).
SeriesWorker = make_series_worker(PipelineWorker)


class InsetView(QWidget):
    """The tracker frame in a blue rounded border; click -- enlarge/shrink."""

    clicked = Signal()
    CAPTION_H = 22  # height of the caption tab above the border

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
        # Caption tab above the border.
        font = QFont(self.font())
        font.setPointSizeF(9.5)
        font.setBold(True)
        p.setFont(font)
        text = "Кадр камери" + ("  (клік — зменшити)" if self.enlarged else "")
        # The tab is not wider than the border: on a narrow inset the text is clipped.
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


# ---------------------------------------------------------------- overview scene
class SceneView(QWidget):
    """Overview 3D scene: the renderer image + plaques, legend, buttons, inset.

    The layout (layout_children) keeps the overlays from overlapping at any size:
    buttons -- bottom left; legend -- bottom right, and if it does not fit next to the buttons --
    above them; inset -- top right, not below the legend and not wider than
    the plaque on the left allows (PLAQUE_MIN_W); the plaque wraps lines to its width.
    """

    view_changed = Signal()

    LEGEND = [(COLOR_TRUE, "Напрям на ціль"), (COLOR_AXIS, "Вісь камери (виміряний кут)"),
              (COLOR_CMD, "Уставка на МК (команда)"), (COLOR_EST, "Оцінка фільтра")]
    MARGIN = 12
    PLAQUE_MIN_W = 220  # the "t = …" plaque keeps at least this much to the left of the inset
    INSET_MIN_H = 70  # a smaller inset is not shown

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
        # View buttons -- bottom left.
        x, bh = m, 0
        for b in self._buttons:
            hint = b.sizeHint()
            bw = max(hint.width(), 36)
            b.setGeometry(x, h - hint.height() - m, bw, hint.height())
            x += bw + 6
            bh = max(bh, hint.height())
        buttons_right, buttons_top = x - 6, h - bh - m
        # Legend -- bottom right; if it overlaps the buttons -- above them.
        lw, lh = self._legend_size()
        top = h - lh - m
        if w - lw - m < buttons_right + m:
            top = buttons_top - 6 - lh
        self._legend_rect = QRectF(w - lw - m, top, lw, lh)
        # Inset -- top right, between the top and the legend, room left for the plaque on the left.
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

    # ---- mouse: LMB -- orbit, RMB -- pan, wheel -- zoom ----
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

    # ---- drawing ----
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
        # Width -- by the longest line, but not more than the room left of the inset;
        # longer lines are wrapped by words.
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


# ---------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.resize(*WINDOW_SIZE)
        self.worker = None
        self._payload = None
        self._dirty = True
        self._run_t0 = None
        self._test_plan = TestPlan()  # the last test mode plan (fills the window next time)
        self._series_dir = None  # folder of a finished series -- show the results after finished
        self._preview_key = self._preview_path = None  # trajectory cache for the preview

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
        title.setWordWrap(True)  # on a narrow window -- in two lines instead of widening
        right.addWidget(title)
        self.view = SceneView()
        self.view.view_changed.connect(self._mark_dirty)
        right.addWidget(self.view, 1)
        caption = QLabel("Позначки: червона — напрям на ціль (правда сцени); синя — вісь камери за "
                         "виміряним кутом серво; фіолетова — уставка, надіслана на МК; зелена — оцінка "
                         "фільтра (Target предиктора в кутах); синій каркас — поле зору камери трекера; "
                         "рожева крива — слід цілі. Миша: ЛКМ — орбіта, колесо — зум, ПКМ — зсув.")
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
        """Show the window within the available screen area (without the taskbar).

        The desired size WINDOW_SIZE on a laptop (1366×768, or 1920×1080 at 150 %
        scaling -- 1280×720 logical) is larger than the screen, and the bottom of the window with the scene buttons and
        the caption would end up beyond the edge. If the screen is smaller than the minimum window size --
        maximize it (the left panel scrolls anyway).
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
        # The OS window frame and title are not included in resize -- a margin of ~40 px in height.
        w = min(WINDOW_SIZE[0], avail.width() - 20)
        h = min(WINDOW_SIZE[1], avail.height() - 50)
        self.resize(w, h)
        self.move(avail.x() + (avail.width() - w) // 2, avail.y() + max(0, (avail.height() - h - 40) // 2))
        self.show()

    # ---- left panel ----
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
        self.rb_sim.setToolTip("Кадри рендеряться у віртуальній 3D-сцені за кутами, виміряними "
                               "потенціометрами справжніх серво (режим HIL). Ціль летить за обраним сценарієм.")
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
            "На скільки раніше кадр реальної камери знято, ніж отримано (CAMERA_DELAY_S, як --camera-delay).\n"
            f"За замовчуванням {config.REAL_CAMERA_DELAY_S * 1000:.0f} мс — оцінка за живими тестами. Замале "
            "значення розгойдує камеру навколо нерухомої цілі;\nзавелике лише трохи сповільнює наведення. "
            "Перевірте за своїми тестами: python analyze.py camdelay runs/<тести> (docs/REAL_CAMERA.md).\n"
            "У симуляції не діє — там це «Латентність камери».")
        f.addRow("Затримка камери", self.sp_cam_delay)
        self.sp_cam_delay.valueChanged.connect(self._on_options_changed)
        v.addWidget(g)

        g = QGroupBox("Сервоприводи (Arduino)")
        g.setToolTip("Завжди справжні серво: Arduino з pan_tilt_control.ino через Serial.")
        f = QFormLayout(g)
        row = QHBoxLayout()
        self.cb_port = compact_combo(QComboBox())
        self.cb_port.setEditable(True)
        self.cb_port.setToolTip("Послідовний порт Arduino (COM3 тощо). Можна ввести вручну. "
                                "Закрийте Serial Monitor в Arduino IDE — інакше порт зайнятий.")
        self.bt_ports = QToolButton()
        self.bt_ports.setText("⟳")
        self.bt_ports.setToolTip("Оновити список портів")
        self.bt_ports.clicked.connect(self._refresh_ports)
        row.addWidget(self.cb_port)
        row.addWidget(self.bt_ports)
        f.addRow("COM-порт", row)
        self.ch_calibrate = QCheckBox("Калібрувати потенціометри при старті")
        self.ch_calibrate.setToolTip("Серво по черзі повільно проходять свої межі (~10–20 с), калібрування "
                                     "зберігається в EEPROM. Потрібне один раз і після зміни меж "
                                     "або перевстановлення кронштейна.\nСерія «🧪 Тест…» завжди калібрує на старті, "
                                     "незалежно від цього прапорця.")
        f.addRow(self.ch_calibrate)
        self.ch_log = QCheckBox("Записувати тест у runs/")
        self.ch_log.setChecked(True)
        self.ch_log.setToolTip("Запис тесту в runs/<дата>_<сценарій>_<режим>/: frames/servo/truth/"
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
                                    "Серво повертає до ~150 °/с (обмеження регулятора), тож на великих "
                                    "швидкостях ціль вилітатиме з кадру.\n"
                                    "Сценарій C1 її не використовує: там кутова швидкість зростає "
                                    "ступенями 10, 20, … 90 °/с.")
        f.addRow("Швидкість об'єкта", self.sp_speed)
        self.sp_speed_var = QSpinBox()
        self.sp_speed_var.setRange(0, int(round(MAX_SPEED_VAR * 100)))
        self.sp_speed_var.setSingleStep(10)
        self.sp_speed_var.setSuffix(" %")
        self.sp_speed_var.setValue(0)
        self.sp_speed_var.setToolTip(SPEED_VAR_TIP)
        f.addRow("Зміна швидкості ±", self.sp_speed_var)
        self.sp_distance = self._dspin(3.0, 40.0, settings.DEFAULT_DISTANCE_M, 0.5, " м",
                                       "Середня відстань від установки до цілі. Ближче — та сама швидкість "
                                       "дає більшу кутову швидкість, а ціль у кадрі більша.")
        f.addRow("Відстань до цілі", self.sp_distance)
        # Not below 2.5 m: trajectories oscillate in height by ±1.2 m, and the camera (at 1.2 m)
        # does not go below the horizon (tilt 180° -- the horizon, this is the TILT_MAX limit).
        self.sp_height = self._dspin(2.5, 10.0, settings.DEFAULT_HEIGHT_M, 0.5, " м",
                                     "Висота центру траєкторії над землею (камера на висоті 1.2 м і не "
                                     "дивиться нижче горизонту, тож не менше 2.5 м).\n"
                                     "Сценарії complex, complex_front, sweep, overhead, dome, random її не використовують: "
                                     "висоту там задає кут tilt.")
        f.addRow("Висота траєкторії", self.sp_height)
        self.sp_hfov = self._dspin(20.0, 100.0, settings.DEFAULT_HFOV_DEG, 1.0, "°",
                                   "Горизонтальний кут огляду віртуальної камери; вертикальний рахується з "
                                   "пропорцій кадру.\nДля порівняння з реальною камерою задайте її кут огляду "
                                   "(CAMERA_HFOV_DEG у config.py).")
        f.addRow("Кут огляду HFOV", self.sp_hfov)
        self.lb_vfov = QLabel()
        self.lb_vfov.setObjectName("status")
        self.lb_vfov.setToolTip("Вертикальний кут огляду камери-обскури з тією самою фокусною відстанню")
        f.addRow(self.lb_vfov)
        self.sp_size = self._dspin(0.2, 3.0, settings.DEFAULT_TARGET_SIZE_M, 0.1, " м",
                                   "Розмах цілі-дрона (від пропелера до пропелера). Замала на відстані — "
                                   "детектор її не побачить (MIN_CONTOUR_AREA).")
        f.addRow("Розмір цілі", self.sp_size)
        self.sp_latency = QSpinBox()
        self.sp_latency.setRange(0, 500)
        self.sp_latency.setSingleStep(10)
        self.sp_latency.setSuffix(" мс")
        self.sp_latency.setValue(int(round(settings.DEFAULT_LATENCY_S * 1000)))
        self.sp_latency.setToolTip("Імітована затримка камери: кадр показує сцену такою, якою вона "
                                   "була стільки мілісекунд тому.\nРегулятор вважає її рівною CAMERA_DELAY_S "
                                   "(50 мс); інше значення перевіряє вплив похибки цієї оцінки.")
        f.addRow("Латентність камери", self.sp_latency)
        for w in (self.cb_res, self.cb_scenario):
            w.currentIndexChanged.connect(self._on_options_changed)
        for w in (self.sp_speed, self.sp_speed_var, self.sp_distance, self.sp_height, self.sp_hfov,
                  self.sp_size):
            w.valueChanged.connect(self._on_options_changed)
        v.addWidget(g)
        v.addWidget(self._build_video_group())

        row = QHBoxLayout()
        self.bt_start = QPushButton("▶  Старт")
        self.bt_start.setObjectName("start")
        self.bt_start.clicked.connect(self.start)
        self.bt_start.setToolTip("Відкрити порт Arduino, відкалібрувати (за потреби), перевести камеру "
                                 "в домашню позицію і почати супровід")
        self.bt_stop = QPushButton("■  Стоп")
        self.bt_stop.setObjectName("stop")
        self.bt_stop.clicked.connect(self.stop)
        self.bt_stop.setToolTip("Зупинити супровід, повільно повернути камеру додому, закрити запис тесту")
        self.bt_stop.setEnabled(False)
        row.addWidget(self.bt_start)
        row.addWidget(self.bt_stop)
        v.addLayout(row)
        self.bt_test = QPushButton("🧪  Тест…")
        self.bt_test.clicked.connect(self.open_test)
        self.bt_test.setToolTip("Режим тесту: серія тестів на штучних сценах — кілька сценаріїв, "
                                "предикторів, швидкостей, змін швидкості й параметрів траєкторії.\n"
                                "Параметри — у вікні, що відкриється; результати — зведення метрик після серії.")
        v.addWidget(self.bt_test)
        self.lb_status = QLabel("Готово до старту")
        self.lb_status.setObjectName("status")
        self.lb_status.setWordWrap(True)
        # The run path is one long "word": without Ignored it would widen the panel.
        self.lb_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lb_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.lb_status)
        v.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(PANEL_WIDTH)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # The scroll bar is always in place: otherwise the content width jumps when it appears.
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        # The panel never scrolls horizontally. Otherwise, if the content is even slightly
        # wider, QScrollArea shifts the content sideways toward it on a focus change (Start -> Stop),
        # and the panel "drifts".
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
        """The left panel width -- not less than the minimum width of the content.

        The content minimum depends on the system font and scaling (styles are applied
        when shown), so it is computed in showEvent, not at creation.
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
    def _registry_combo(registry, default, exclude=(), **where):
        """A component list from a registry: text -- meta title, data -- the name, tooltip -- meta tip.
        exclude -- names not to show."""
        cb = QComboBox()
        for name in registry.names(**where):
            if name in exclude:
                continue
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
        """Detector, motion prediction and horizon -- from the registries (new ones appear by themselves)."""
        g = QGroupBox("Конвеєр")
        g.setToolTip("Компоненти обробки кадру. Списки заповнюються з реєстрів (tracker/registry.py): "
                     "новий детектор чи предиктор з'являється тут без змін у GUI.\n"
                     "Ціль серед кількох детекцій — найбільша / найвпевненіша (селектор primary).")
        self.pipe_group = g
        f = QFormLayout(g)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.cb_detector = self._registry_combo(DETECTORS, "red_blob", exclude=HIDDEN_DETECTORS)
        f.addRow("Детектор", self.cb_detector)
        self.cb_predictor = self._registry_combo(PREDICTORS, "ema", exclude=HIDDEN_PREDICTORS)
        f.addRow("Прогноз руху", self.cb_predictor)
        self.sp_horizon = QSpinBox()
        self.sp_horizon.setRange(0, 1000)
        self.sp_horizon.setSingleStep(10)
        self.sp_horizon.setSuffix(" мс")
        self.sp_horizon.setValue(250)
        self.sp_horizon.setToolTip("Горизонт прогнозу: на скільки вперед предиктор зсуває ціль, щоб "
                                   "компенсувати затримку контуру (≈ τ_Σ з analyze.py latency).\n"
                                   "Не використовується в режимі без прогнозу.")
        f.addRow("Горизонт", self.sp_horizon)

        self.ch_imm = QCheckBox("IMM: модель маневру (TA-IMM-FF)")
        self.ch_imm.setChecked(bool(config.TAIMM_IMM))
        self.ch_imm.setToolTip(
            "TA-IMM-FF з двома моделями руху (стала швидкість + маневр Зінгера). Без нього — лише стала "
            "швидкість (imm=false):\nкамера рухається спокійніше, але повільніше реагує на розвороти. "
            "Лише для TA-IMM-FF.")
        f.addRow(self.ch_imm)
        self.ch_imm.toggled.connect(self._on_options_changed)

        self.ch_search = QCheckBox("Шукати ціль після втрати (радар)")
        self.ch_search.setChecked(bool(config.SEARCH_ENABLED))
        self.ch_search.setToolTip(
            f"Якщо ціль не видно довше {config.SEARCH_DELAY_S:g} с, камера оглядає передню півсферу змійкою: "
            f"pan {config.SEARCH_PAN_MIN:g}–{config.SEARCH_PAN_MAX:g}° на кількох поясах tilt\n"
            f"від горизонту до {180 - config.SEARCH_TILT_MIN:g}° над ним, {config.SEARCH_SPEED_DEG_S:g} °/с, "
            "поки ціль знову не з'явиться в кадрі. Без прапорця камера стоїть.\n"
            "Діє і в серії «🧪 Тест…».")
        f.addRow(self.ch_search)

        self.lb_pipe_warn = QLabel()
        self.lb_pipe_warn.setObjectName("status")
        self.lb_pipe_warn.setWordWrap(True)
        f.addRow(self.lb_pipe_warn)
        for w in (self.cb_detector, self.cb_predictor):
            w.currentIndexChanged.connect(self._on_options_changed)
        return g

    def pipeline_warning(self):
        """Warning about an incompatible choice (a real-camera-only detector in simulation)."""
        meta = DETECTORS.meta(self.cb_detector.currentData())
        if not self.rb_sim.isChecked() and self.sp_cam_delay.value() < 100:
            return (f"⚠ Затримка камери {self.sp_cam_delay.value()} мс замала: справжня — 120–220 мс "
                    f"(analyze.py camdelay). З меншою камера розгойдується і губить ціль; "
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
        compact_combo(self.cb_port)  # popup list width -- for the new items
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
        self.ch_imm.setEnabled(not running and "imm" in self._predictor_accepts())
        self.bt_start.setEnabled(not running)
        self.bt_test.setEnabled(not running)
        self.bt_stop.setEnabled(running)
        w, h = self.cb_res.currentData()
        self.lb_vfov.setText(f"VFOV = {settings.vfov_from_hfov(self.sp_hfov.value(), w, h):.1f}° "
                             f"— з пропорцій кадру {w}×{h}")
        self.sp_speed_var.setEnabled(self.cb_scenario.currentData() != "C1")

    def sim_params(self):
        w, h = self.cb_res.currentData()
        return SimParams(width=w, height=h, hfov_deg=self.sp_hfov.value(), distance_m=self.sp_distance.value(),
                         speed_m_s=self.sp_speed.value(), height_m=self.sp_height.value(),
                         target_size_m=self.sp_size.value(), latency_s=self.sp_latency.value() / 1000.0,
                         speed_var=self.sp_speed_var.value() / 100.0,
                         video_path=self.video_path(), video_target=self.cb_video_target.currentData(),
                         video_yaw_deg=self.sp_video_yaw.value(), video_pitch_deg=self.sp_video_pitch.value(),
                         video_roll_deg=self.sp_video_roll.value(), video_start_s=self.sp_video_start.value(),
                         video_loop=self.cb_video_loop.currentData(),
                         video_max_width=self.cb_video_width.currentData(),
                         video_truth=(self.ed_video_truth.text().strip() or None) if self.video_is_target()
                         else None)

    def mode_text(self):
        if self.worker is not None and getattr(self.worker, "current_text", None):
            return self.worker.current_text  # test mode: the current run of the series
        if self.rb_sim.isChecked():
            if self.video_is_target():
                src = f"360-відео {os.path.basename(self.video_path())} · ціль у відео"
            else:
                src = f"Симуляція · {SCENARIO_NAMES[self.cb_scenario.currentData()]}"
                if self.sp_speed_var.value() and self.cb_scenario.currentData() != "C1":
                    src += f" · швидкість ±{self.sp_speed_var.value()} %"
                if self.video_path():
                    src += f" · фон 360 {os.path.basename(self.video_path())}"
        else:
            src = f"Реальна камера #{self.sp_camera.value()}"
        return (f"{src} · {self.cb_detector.currentText()} · "
                f"{self.cb_predictor.currentText()} · серво {self.cb_port.currentText().strip() or '—'}")

    # ---- start / stop ----
    def _predictor_accepts(self):
        """Constructor parameter names of the chosen predictor."""
        try:
            return set(inspect.signature(PREDICTORS.factory(self.cb_predictor.currentData())).parameters)
        except (TypeError, ValueError, KeyError):
            return set()

    def predictor_params(self):
        """Predictor parameters from the panel (as --predictor-param), only those it accepts."""
        params = {"imm": self.ch_imm.isChecked()}
        accepted = self._predictor_accepts()
        return {k: v for k, v in params.items() if k in accepted}

    def options(self):
        """PipelineOptions from the panel -- the same ones main.py builds from the arguments."""
        sim = self.rb_sim.isChecked()
        return PipelineOptions(source="sim" if sim else "camera", driver="serial",
                               port=self.cb_port.currentText().strip() or None,
                               camera_index=self.sp_camera.value(),
                               calibrate=self.ch_calibrate.isChecked(),
                               scenario=self.cb_scenario.currentData(), sim_params=self.sim_params(),
                               detector=self.cb_detector.currentData(),
                               selector="primary",
                               predictor=self.cb_predictor.currentData(),
                               predictor_params=self.predictor_params(),
                               horizon_s=self.sp_horizon.value() / 1000.0,
                               # As --camera-delay: for simulation None -- CAMERA_DELAY_S from config.py.
                               camera_delay_s=None if sim else self.sp_cam_delay.value() / 1000.0,
                               search=self.ch_search.isChecked())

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
            text += f". Тест: {saved} (python analyze.py run {saved} --plot)"
        if series is not None:
            text = (f"{'Помилка: ' + error + '. ' if error else ''}Тест: виконано {len(series.done_runs)} з "
                    f"{series.total} тестів · {series.series_dir}")
        self.lb_status.setText(text)
        self._update_enabled()
        self._mark_dirty()
        if self._series_dir:
            path, self._series_dir = self._series_dir, None
            ResultsDialog(self, path).exec()

    # ---- test mode ----
    def open_test(self):
        """Modal series plan window; "Run" -- the series in a background thread."""
        if self.worker is not None:
            return
        port = self.cb_port.currentText().strip()
        dlg = TestDialog(self, self._test_plan, SCENARIO_NAMES, port, hidden_predictors=HIDDEN_PREDICTORS)
        if dlg.exec() != TestDialog.DialogCode.Accepted or dlg.result_plan() is None:
            return
        if dlg.resume_dir():
            # Resuming an interrupted series: the plan comes from its plan.json, the current window plan does not change.
            self.start_series(dlg.result_plan(), resume_dir=dlg.resume_dir())
            return
        self._test_plan = dlg.result_plan()
        self.start_series(self._test_plan)

    def start_series(self, plan, resume_dir=None):
        """Start a test series by the plan (port, resolution, field of view, delay, target size -- from the panel)."""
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
        self.worker = SeriesWorker(base, plan, resume_dir=resume_dir)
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

    # ---- scene update ----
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
        """State for the overview scene: from the last pipeline frame or the preview."""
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
            state.update(target_pos=scene["target_pos"], visible=scene["visible"], trail=scene["trail"])
            t = scene["t_scen"]
            seg = scene["segment"]
            if isinstance(seg, (int, float)):
                extra = f"ω = {seg} °/с"
            else:
                plain = ("harmonic", "sweep", "overhead", "dome")
                speed = scene.get("speed_m_s")  # None -- the target is an object inside the 360 video
                extra = "" if speed is None else f"v = {speed:.1f} м/с"
                if seg not in plain:
                    extra += (" · " if extra else "") + f"фаза: {segment_label(seg)}"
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
        """Before start: the rig in the home position and (for simulation) the target at t = 0."""
        self.view.time_text = "t = 0.0 с"
        self.view.extra_text = "Натисніть «Старт»"
        w, h = self.cb_res.currentData()
        state = {"cmd": settings.SIM_HOME, "meas": settings.SIM_HOME, "hfov": self.sp_hfov.value(),
                 "aspect": h / w}
        if self.rb_sim.isChecked() and not self.video_is_target():
            p = self.sim_params()
            key = (self.cb_scenario.currentData(), p.distance_m, p.speed_m_s, p.height_m, p.speed_var)
            if self._preview_key != key:
                # The trajectory is built with a length estimate (complex -- 12k points): only when the parameters changed.
                traj = make_trajectory(*key)
                self._preview_key = key
                self._preview_path = (np.array(traj.sample(0.0, 0).pos),
                                      np.array([traj.sample(t, 0).pos for t in np.arange(0.0, 4.0, 0.05)]))
            state["target_pos"], state["trail"] = self._preview_path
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
