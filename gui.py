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
import sys
import threading
import traceback

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow, QPushButton,
                               QRadioButton, QScrollArea, QSizePolicy, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)

from tracker import clock, config
from tracker.detection import DETECTORS
from tracker.pipeline import PipelineOptions, build_pipeline, draw_overlay
from tracker.prediction import PREDICTORS
from tracker.runlog import finish_run_logging, run_config, start_run_logging
from tracker.sim import Renderer, Scene, SimParams, make_trajectory, settings
from tracker.sim.trajectory import MAX_SPEED_VAR
from tracker.sim.overview import (COLOR_AXIS, COLOR_CMD, COLOR_EST, COLOR_TRUE, OrbitCamera,
                                  OverviewRenderer, estimate_direction)

TITLE = "Virtual scene: target tracking by a pan-tilt camera"

SCENARIO_NAMES = {
    "complex": "Complex 3D trajectory over the whole sphere",
    "complex_front": "Complex trajectory in the front hemisphere",
    "C1": "C1 — arc, ω in steps",
    "C2": "C2 — harmonic motion",
    "C3": "C3 — abrupt direction change",
    "C4": "C4 — motion with stops",
    "C5": "C5 — target disappearance",
    "sweep": "Horizontal pass (pan 5–175°)",
    "overhead": "Pass over the zenith (tilt 20–178°)",
    "dome": "Flight over the whole dome",
    "random": "Random points over the whole field",
}
# Scenario tooltips (shown in the list and on the list itself).
SCENARIO_TIPS = {
    "complex": "A complex non-periodic 3D trajectory over the whole sphere the camera sees: in front from the horizon "
               "to the zenith, over the zenith behind the rig, from edge to edge in pan;\nswings of different duration, "
               "maneuver loops, the target now closer, now farther. The longer the run and the higher the speed, the more "
               "of the sphere is covered (2 m/s: ~45 % in 1 min, ~90 % in 4 min).",
    "complex_front": "The same complex non-periodic trajectory as \"over the whole sphere\", but only in front of the rig: "
                     "pan 5–175° (±85° from the forward direction), elevation from 2° to 70° above the horizon —\nno zenith "
                     "and no segment behind, the camera never turns upside down. The mean linear speed is the same "
                     "as set.",
    "C1": "Motion along an arc with the angular velocity growing in steps 10, 20, … 90 °/s, 6 s each — for ω_max. "
          "Does not use the object speed.",
    "C2": "Harmonic oscillations horizontally and vertically with different periods.",
    "C3": "Motion along a polyline at constant speed: abrupt direction change at the vertices.",
    "C4": "A 3D \"figure eight\" in front of the rig: 3 s of motion, 2 s stop — overshoot and settling time.",
    "C5": "A 3D \"figure eight\", the target periodically disappears for 3–10 frames — reacquisition.",
    "sweep": "A pass from the left to the right edge (pan 5–175°) low above the horizon.",
    "overhead": "A pass from the front over the zenith to the back and forward again (tilt 178° → 90° → 20°): "
                "the camera goes over the zenith and looks backward upside down.",
    "dome": "Lissajous in pan and tilt: within a few cycles the target passes all allowed angles — "
            "in front, above and behind.",
    "random": "Random points over the whole angle range, straight-line motion between them: "
              "abrupt direction changes in any part of the field.",
}
MAX_SPEED_M_S = 30.0  # maximum target speed in the interface, m/s
# Not shown in the interface (remain in main.py: --detector, --mode/--filter, --selector):
# everything related to people and faces.
HIDDEN_DETECTORS = ("yolo_person", "yolox_person", "hog_person", "yunet_face")
HIDDEN_PREDICTORS = ("box",)
SPEED_VAR_TIP = (
    "Target speed change during the motion: every 1.5–4 s the target smoothly accelerates or decelerates to a new "
    "speed from the range \"speed × (1 ± N %)\".\nThe path shape is the same, the pace along it changes; "
    "the mean speed ≈ the set one. The schedule is the same in all runs (comparison of predictors on the same motion).\n"
    "0 % — constant pace; 100 % — from a stop to double speed. C1 does not use it.")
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
    names = {"visible": "target visible", "hidden": "target hidden", "move": "moving", "stop": "stop",
             "front": "in front", "zenith": "near zenith", "back": "behind"}
    if isinstance(seg, str) and seg.startswith("leg"):
        return f"segment {int(seg[3:]) + 1}"
    if isinstance(seg, str) and seg.startswith("wp"):
        return f"to point {int(seg[2:]) + 2}"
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
            self.status.emit("Starting…")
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
                self.status.emit("The camera is moving to the home position…")
                self.pipeline.home(details="start")
                delay = (f" · camera delay {config.CAMERA_DELAY_S * 1000:.0f} ms"
                         if self.opts.source == "camera" else "")
                self.status.emit("Running" + delay + (f" · recording: {self.logger.path}" if self.logger else ""))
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
        self.setToolTip("Click — enlarge / shrink")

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
            p.drawText(frame_rect, Qt.AlignmentFlag.AlignCenter, "No frame")
        p.setPen(QPen(QColor("#3b82f6"), 3))
        p.drawPath(path)
        # Caption tab above the border.
        font = QFont(self.font())
        font.setPointSizeF(9.5)
        font.setBold(True)
        p.setFont(font)
        text = "Camera frame" + ("  (click — shrink)" if self.enlarged else "")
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

    LEGEND = [(COLOR_TRUE, "Direction to target"), (COLOR_AXIS, "Camera axis (measured angle)"),
              (COLOR_CMD, "Setpoint on MCU (command)"), (COLOR_EST, "Filter estimate")]
    MARGIN = 12
    PLAQUE_MIN_W = 220  # the "t = …" plaque keeps at least this much to the left of the inset
    INSET_MIN_H = 70  # a smaller inset is not shown

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.orbit = OrbitCamera("back")
        self._image = None
        self.time_text = "t = 0.0 s"
        self.mode_text = "Waiting"
        self.extra_text = ""
        self._drag = None
        self._legend_rect = QRectF()
        self._plaque_max_w = 0
        self.inset = InsetView(self)
        self.inset.clicked.connect(self._toggle_inset)
        self._buttons = []
        for text, slot in (("Back", lambda: self._preset("back")), ("Top", lambda: self._preset("top")),
                           ("Side", lambda: self._preset("side")), ("+", lambda: self._zoom(1 / 1.25)),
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
        caption = QLabel("Marks: red — direction to the target (scene truth); blue — camera axis by the "
                         "measured servo angle; violet — setpoint sent to the MCU; green — filter "
                         "estimate (predictor Target in angles); blue wireframe — tracker camera field of view; "
                         "pink curve — target trail. Mouse: LMB — orbit, wheel — zoom, RMB — pan.")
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

        g = QGroupBox("Video source")
        f = QFormLayout(g)
        self.rb_camera = QRadioButton("Real camera")
        self.rb_camera.setToolTip("Frames from the USB camera on the rig. Simulation parameters are inactive.")
        self.rb_sim = QRadioButton("Simulation (virtual camera)")
        self.rb_sim.setToolTip("Frames are rendered in a virtual 3D scene from the angles measured by "
                               "the potentiometers of the real servos (HIL mode). The target flies by the chosen scenario.")
        self.rb_sim.setChecked(True)
        self.source_group = QButtonGroup(self)
        for rb in (self.rb_camera, self.rb_sim):
            self.source_group.addButton(rb)
            f.addRow(rb)
            rb.toggled.connect(self._on_options_changed)
        self.sp_camera = QSpinBox()
        self.sp_camera.setRange(0, 9)
        self.sp_camera.setToolTip("USB camera number in the system (0 — the first). If it does not open, try 1.")
        f.addRow("Camera index", self.sp_camera)
        self.sp_cam_delay = QSpinBox()
        self.sp_cam_delay.setRange(0, 500)
        self.sp_cam_delay.setSingleStep(10)
        self.sp_cam_delay.setSuffix(" ms")
        self.sp_cam_delay.setValue(int(round(config.REAL_CAMERA_DELAY_S * 1000)))
        self.sp_cam_delay.setToolTip(
            "How much earlier the real camera frame was captured than received (CAMERA_DELAY_S, as --camera-delay).\n"
            f"Default {config.REAL_CAMERA_DELAY_S * 1000:.0f} ms — an estimate from live runs. A too small "
            "value makes the camera oscillate around a standing target;\na too large one only slightly slows the aiming. "
            "Check with your own runs: python analyze.py camdelay runs/<runs> (docs/REAL_CAMERA.md).\n"
            "Has no effect in simulation — there it is \"Camera latency\".")
        f.addRow("Camera delay", self.sp_cam_delay)
        self.sp_cam_delay.valueChanged.connect(self._on_options_changed)
        v.addWidget(g)

        g = QGroupBox("Servos (Arduino)")
        g.setToolTip("Always real servos: Arduino with pan_tilt_control.ino over Serial.")
        f = QFormLayout(g)
        row = QHBoxLayout()
        self.cb_port = compact_combo(QComboBox())
        self.cb_port.setEditable(True)
        self.cb_port.setToolTip("Arduino serial port (COM3 etc.). Can be typed manually. "
                                "Close the Serial Monitor in the Arduino IDE — otherwise the port is busy.")
        self.bt_ports = QToolButton()
        self.bt_ports.setText("⟳")
        self.bt_ports.setToolTip("Refresh the port list")
        self.bt_ports.clicked.connect(self._refresh_ports)
        row.addWidget(self.cb_port)
        row.addWidget(self.bt_ports)
        f.addRow("COM port", row)
        self.ch_calibrate = QCheckBox("Calibrate potentiometers at start")
        self.ch_calibrate.setToolTip("The servos slowly go through their limits one by one (~10–20 s), the calibration "
                                     "is saved in EEPROM. Needed once and after changing the limits "
                                     "or remounting the bracket.\nThe \"🧪 Test…\" series always calibrates at start, "
                                     "regardless of this checkbox.")
        f.addRow(self.ch_calibrate)
        self.ch_log = QCheckBox("Record the run in runs/")
        self.ch_log.setChecked(True)
        self.ch_log.setToolTip("Record the run in runs/<date>_<scenario>_<mode>/: frames/servo/truth/"
                               "events/cmds.csv and config.json (description — docs/METRICS.md).\n"
                               "Metrics: python analyze.py run <folder> --plot")
        f.addRow(self.ch_log)
        v.addWidget(g)

        v.addWidget(self._build_pipeline_group())

        g = QGroupBox("Simulation parameters")
        self.sim_group = g
        f = QFormLayout(g)
        f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.cb_res = QComboBox()
        for w, h in RESOLUTIONS:
            self.cb_res.addItem(f"{w}×{h}", (w, h))
        self.cb_res.setToolTip("Virtual camera frame resolution. Larger — more accurate, but slower rendering.")
        f.addRow("Resolution", self.cb_res)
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
        f.addRow("Scenario", self.cb_scenario)
        self.sp_speed = self._dspin(0.2, MAX_SPEED_M_S, settings.DEFAULT_SPEED_M_S, 0.5, " m/s",
                                    f"Mean linear target speed along the trajectory, 0.2–{MAX_SPEED_M_S:.0f} m/s.\n"
                                    "Angular velocity ≈ linear / distance: 8 m/s at 8 m ≈ 57 °/s. "
                                    "The servo turns up to ~150 °/s (controller limit), so at high "
                                    "speeds the target will leave the frame.\n"
                                    "Scenario C1 does not use it: there the angular velocity grows "
                                    "in steps 10, 20, … 90 °/s.")
        f.addRow("Object speed", self.sp_speed)
        self.sp_speed_var = QSpinBox()
        self.sp_speed_var.setRange(0, int(round(MAX_SPEED_VAR * 100)))
        self.sp_speed_var.setSingleStep(10)
        self.sp_speed_var.setSuffix(" %")
        self.sp_speed_var.setValue(0)
        self.sp_speed_var.setToolTip(SPEED_VAR_TIP)
        f.addRow("Speed change ±", self.sp_speed_var)
        self.sp_distance = self._dspin(3.0, 40.0, settings.DEFAULT_DISTANCE_M, 0.5, " m",
                                       "Mean distance from the rig to the target. Closer — the same speed "
                                       "gives a higher angular velocity, and the target in the frame is larger.")
        f.addRow("Distance to target", self.sp_distance)
        # Not below 2.5 m: trajectories oscillate in height by ±1.2 m, and the camera (at 1.2 m)
        # does not go below the horizon (tilt 180° -- the horizon, this is the TILT_MAX limit).
        self.sp_height = self._dspin(2.5, 10.0, settings.DEFAULT_HEIGHT_M, 0.5, " m",
                                     "Height of the trajectory center above the ground (the camera is at 1.2 m and does not "
                                     "look below the horizon, so not less than 2.5 m).\n"
                                     "Scenarios complex, complex_front, sweep, overhead, dome, random do not use it: "
                                     "the height there is set by the tilt angle.")
        f.addRow("Trajectory height", self.sp_height)
        self.sp_hfov = self._dspin(20.0, 100.0, settings.DEFAULT_HFOV_DEG, 1.0, "°",
                                   "Horizontal field of view of the virtual camera; the vertical one is computed from "
                                   "the frame aspect ratio.\nFor comparison with the real camera set its field of view "
                                   "(CAMERA_HFOV_DEG in config.py).")
        f.addRow("Field of view HFOV", self.sp_hfov)
        self.lb_vfov = QLabel()
        self.lb_vfov.setObjectName("status")
        self.lb_vfov.setToolTip("Vertical field of view of a pinhole camera with the same focal length")
        f.addRow(self.lb_vfov)
        self.sp_size = self._dspin(0.2, 3.0, settings.DEFAULT_TARGET_SIZE_M, 0.1, " m",
                                   "Span of the drone target (from propeller to propeller). Too small at a distance — "
                                   "the detector will not see it (MIN_CONTOUR_AREA).")
        f.addRow("Target size", self.sp_size)
        self.sp_latency = QSpinBox()
        self.sp_latency.setRange(0, 500)
        self.sp_latency.setSingleStep(10)
        self.sp_latency.setSuffix(" ms")
        self.sp_latency.setValue(int(round(settings.DEFAULT_LATENCY_S * 1000)))
        self.sp_latency.setToolTip("Simulated camera delay: the frame shows the scene as it "
                                   "was that many milliseconds ago.\nThe controller assumes it equal to CAMERA_DELAY_S "
                                   "(50 ms); another value tests the effect of an error in this estimate.")
        f.addRow("Camera latency", self.sp_latency)
        for w in (self.cb_res, self.cb_scenario):
            w.currentIndexChanged.connect(self._on_options_changed)
        for w in (self.sp_speed, self.sp_speed_var, self.sp_distance, self.sp_height, self.sp_hfov,
                  self.sp_size):
            w.valueChanged.connect(self._on_options_changed)
        v.addWidget(g)

        row = QHBoxLayout()
        self.bt_start = QPushButton("▶  Start")
        self.bt_start.setObjectName("start")
        self.bt_start.clicked.connect(self.start)
        self.bt_start.setToolTip("Open the Arduino port, calibrate (if needed), move the camera "
                                 "to the home position and start tracking")
        self.bt_stop = QPushButton("■  Stop")
        self.bt_stop.setObjectName("stop")
        self.bt_stop.clicked.connect(self.stop)
        self.bt_stop.setToolTip("Stop tracking, slowly return the camera home, close the run recording")
        self.bt_stop.setEnabled(False)
        row.addWidget(self.bt_start)
        row.addWidget(self.bt_stop)
        v.addLayout(row)
        self.bt_test = QPushButton("🧪  Test…")
        self.bt_test.clicked.connect(self.open_test)
        self.bt_test.setToolTip("Test mode: a series of runs on synthetic scenes -- several scenarios, "
                                "predictors, speeds, speed changes and trajectory parameters.\n"
                                "Parameters -- in the window that opens; results -- a metric summary after the series.")
        v.addWidget(self.bt_test)
        self.lb_status = QLabel("Ready to start")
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
        g = QGroupBox("Pipeline")
        g.setToolTip("Frame processing components. The lists are filled from the registries (tracker/registry.py): "
                     "a new detector or predictor appears here without changes in the GUI.\n"
                     "The target among several detections -- the largest/most confident (primary selector).")
        self.pipe_group = g
        f = QFormLayout(g)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.cb_detector = self._registry_combo(DETECTORS, "red_blob", exclude=HIDDEN_DETECTORS)
        f.addRow("Detector", self.cb_detector)
        self.cb_predictor = self._registry_combo(PREDICTORS, "ema", exclude=HIDDEN_PREDICTORS)
        f.addRow("Motion prediction", self.cb_predictor)
        self.sp_horizon = QSpinBox()
        self.sp_horizon.setRange(0, 1000)
        self.sp_horizon.setSingleStep(10)
        self.sp_horizon.setSuffix(" ms")
        self.sp_horizon.setValue(250)
        self.sp_horizon.setToolTip("Prediction horizon: how far ahead the predictor shifts the target to "
                                   "compensate the loop delay (≈ τ_Σ from analyze.py latency).\n"
                                   "Not used for the mode without prediction.")
        f.addRow("Horizon", self.sp_horizon)

        self.ch_imm = QCheckBox("IMM: maneuver model (TA-IMM-FF)")
        self.ch_imm.setChecked(bool(config.TAIMM_IMM))
        self.ch_imm.setToolTip(
            "TA-IMM-FF with two motion models (constant velocity + Singer maneuver). Without it -- only constant "
            "velocity (imm=false):\nthe camera moves more calmly but reacts more slowly to reversals. "
            "Only for TA-IMM-FF.")
        f.addRow(self.ch_imm)
        self.ch_imm.toggled.connect(self._on_options_changed)

        self.ch_search = QCheckBox("Search for the target after a loss (radar)")
        self.ch_search.setChecked(bool(config.SEARCH_ENABLED))
        self.ch_search.setToolTip(
            f"If the target is not visible for longer than {config.SEARCH_DELAY_S:g} s, the camera scans the front hemisphere in a zigzag: "
            f"pan {config.SEARCH_PAN_MIN:g}–{config.SEARCH_PAN_MAX:g}° on several tilt bands\n"
            f"from the horizon up to {180 - config.SEARCH_TILT_MIN:g}° above it, {config.SEARCH_SPEED_DEG_S:g} °/s, "
            "until the target appears in the frame again. Without the checkbox the camera stands still.\n"
            "Also applies in the \"🧪 Test…\" series.")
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
            return (f"⚠ Camera delay {self.sp_cam_delay.value()} ms is too small: the real one is 120–220 ms "
                    f"(analyze.py camdelay). With a smaller one the camera oscillates and loses the target; "
                    f"recommended {config.REAL_CAMERA_DELAY_S * 1000:.0f} ms.")
        if self.rb_sim.isChecked() and not meta.get("sim_ok", True):
            return (f"⚠ \"{meta['title']}\" works only with a real camera: there are no such objects "
                    "in the virtual scene, the camera will stand still.")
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
                             f"— from the frame aspect ratio {w}×{h}")
        self.sp_speed_var.setEnabled(self.cb_scenario.currentData() != "C1")

    def sim_params(self):
        w, h = self.cb_res.currentData()
        return SimParams(width=w, height=h, hfov_deg=self.sp_hfov.value(), distance_m=self.sp_distance.value(),
                         speed_m_s=self.sp_speed.value(), height_m=self.sp_height.value(),
                         target_size_m=self.sp_size.value(), latency_s=self.sp_latency.value() / 1000.0,
                         speed_var=self.sp_speed_var.value() / 100.0)

    def mode_text(self):
        if self.worker is not None and getattr(self.worker, "current_text", None):
            return self.worker.current_text  # test mode: the current run of the series
        if self.rb_sim.isChecked():
            src = f"Simulation · {SCENARIO_NAMES[self.cb_scenario.currentData()]}"
            if self.sp_speed_var.value() and self.cb_scenario.currentData() != "C1":
                src += f" · speed ±{self.sp_speed_var.value()} %"
        else:
            src = f"Real camera #{self.sp_camera.value()}"
        return (f"{src} · {self.cb_detector.currentText()} · "
                f"{self.cb_predictor.currentText()} · servo {self.cb_port.currentText().strip() or '—'}")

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
            self.lb_status.setText("Specify the Arduino COM port.")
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
            self.lb_status.setText("Stopping…")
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
        text = f"Error: {error}" if error else "Stopped"
        if saved:
            text += f". Run: {saved} (python analyze.py run {saved} --plot)"
        if series is not None:
            text = (f"{'Error: ' + error + '. ' if error else ''}Test: completed {len(series.done_runs)} of "
                    f"{series.total} runs · {series.series_dir}")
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
            self.lb_status.setText("Specify the Arduino COM port.")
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
                extra = f"ω = {seg} °/s"
            else:
                plain = ("harmonic", "sweep", "overhead", "dome")
                extra = f"v = {scene.get('speed_m_s', 0.0):.1f} m/s"
                if seg not in plain:
                    extra += f" · phase: {segment_label(seg)}"
        else:
            if self._run_t0 is None:
                self._run_t0 = payload["t_cap"]
            t = payload["t_cap"] - self._run_t0
            extra = ""
        det = "target found" if payload["detection"] is not None else "target not found"
        self.view.time_text = f"t = {t:.1f} s"
        self.view.extra_text = f"{extra}{' · ' if extra else ''}{det} · {payload['fps']:.0f} fps"
        return state, payload

    def _preview_state(self):
        """Before start: the rig in the home position and (for simulation) the target at t = 0."""
        self.view.time_text = "t = 0.0 s"
        self.view.extra_text = "Press \"Start\""
        w, h = self.cb_res.currentData()
        state = {"cmd": settings.SIM_HOME, "meas": settings.SIM_HOME, "hfov": self.sp_hfov.value(),
                 "aspect": h / w}
        if self.rb_sim.isChecked():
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
