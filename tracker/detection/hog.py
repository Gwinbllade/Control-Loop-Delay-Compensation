"""Детектор людей HOG + лінійний SVM (Dalal, Triggs, 2005) з OpenCV -- без моделей і нейромереж.

Запасний варіант, коли немає ні ultralytics, ні ONNX-файлів: вбудований у
OpenCV класифікатор пішоходів (вікно 64×128, навчений на INRIA Person).
Знаходить людей на повний зріст, що стоять вертикально, вищих за ~128 px
у кадрі (менших -- лише з upscale); на сидячих, частково видимих і людях
зблизька працює погано. Набагато повільніший і менш точний за YOLO.

У OpenCV 5.0 HOGDescriptor перенесено з основного пакета (opencv-python) у
модуль xobjdetect з opencv_contrib, тому детектор працює з OpenCV 4.x або з
opencv-contrib-python 5.x. Без нього детектор лишається в списку з позначкою
«недоступний» і на старті дає зрозумілу помилку.
"""

import math

import cv2
import numpy as np

from .base import DETECTORS
from ._nn import NNDetector, nms


def _hog_api():
    """(клас HOGDescriptor, функція getDefaultPeopleDetector) або None, якщо їх немає."""
    holders = [cv2, getattr(cv2, "xobjdetect", None)]
    for mod in holders:
        if mod is None:
            continue
        cls = getattr(mod, "HOGDescriptor", None)
        if cls is None:
            continue
        default = (getattr(cls, "getDefaultPeopleDetector", None)
                   or getattr(mod, "HOGDescriptor_getDefaultPeopleDetector", None))
        if default is not None:
            return cls, default
    return None


HOG_AVAILABLE = _hog_api() is not None


@DETECTORS.register(
    "hog_person",
    title="HOG+SVM: люди" + ("" if HOG_AVAILABLE else " (недоступний у цьому OpenCV)"),
    tip="Класичний детектор пішоходів OpenCV (HOG + лінійний SVM, вікно 64×128), без моделей "
        "і нейромереж. Лише люди на повний зріст, вищі за ~128 px; повільніший і гірший за YOLO. "
        "Потрібен OpenCV 4.x або opencv-contrib-python 5.x (у OpenCV 5.0 HOG -- у contrib). "
        "Лише для реальної камери.",
    sim_ok=False)
class HogPersonDetector(NNDetector):
    """HOG + SVM з OpenCV. Повертає Detection(label="person").

    Параметри:
        conf       -- мінімальна відстань до розділяючої площини SVM (0.3); confidence
                      у Detection -- її сигмоїда, тобто (0, 1), але це не ймовірність;
        iou        -- поріг NMS між рамками різних масштабів (0.4);
        win_stride -- крок вікна, px (8; 4 -- точніше і вдвічі-вчетверо повільніше);
        scale      -- крок піраміди масштабів (1.05);
        upscale    -- у скільки разів збільшити кадр перед пошуком (1.0; 2.0 --
                      люди від ~64 px, але в ~4 рази повільніше);
        max_det, aim, upper_frac -- як у NNDetector.
    """

    def __init__(self, conf=0.3, iou=0.4, win_stride=8, scale=1.05, upscale=1.0, max_det=20,
                 aim="center", upper_frac=0.4):
        api = _hog_api()
        if api is None:
            raise RuntimeError(
                f"у OpenCV {cv2.__version__} немає HOGDescriptor (з OpenCV 5.0 він у opencv_contrib). "
                "Встановіть opencv-contrib-python замість opencv-python або оберіть yolo_person / "
                "yolox_person.")
        super().__init__(conf, iou, None, max_det, aim, upper_frac)
        cls, default = api
        self._hog = cls()
        self._hog.setSVMDetector(default())
        self.win_stride = (int(win_stride), int(win_stride))
        self.scale = float(scale)
        self.upscale = float(upscale)
        self.backend = "opencv-hog"

    def _infer(self, frame):
        img = frame
        if self.upscale != 1.0:
            img = cv2.resize(frame, None, fx=self.upscale, fy=self.upscale)
        rects, weights = self._hog.detectMultiScale(img, hitThreshold=0.0, winStride=self.win_stride,
                                                    padding=(8, 8), scale=self.scale)
        empty = np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32)
        if len(rects) == 0:
            return empty
        rects = np.asarray(rects, dtype=np.float32).reshape(-1, 4) / self.upscale
        margin = np.asarray(weights, dtype=np.float32).reshape(-1)
        keep = margin >= self.conf
        rects, margin = rects[keep], margin[keep]
        if len(margin) == 0:
            return empty
        xyxy = np.column_stack([rects[:, 0], rects[:, 1], rects[:, 0] + rects[:, 2], rects[:, 1] + rects[:, 3]])
        cls = np.zeros(len(margin), np.int32)
        idx = nms(xyxy, margin, cls, self.conf, self.iou, agnostic=True)
        idx = idx[np.argsort(-margin[idx])][: self.max_det]
        score = np.array([1 / (1 + math.exp(-float(m))) for m in margin[idx]], np.float32)
        return xyxy[idx], score, cls[idx]
