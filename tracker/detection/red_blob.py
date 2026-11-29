import cv2
import numpy as np

from .. import config
from ..models import Detection
from .base import DETECTORS, Detector


@DETECTORS.register("red_blob", title="Червона пляма (HSV)",
                    tip="Об'єкти червоного кольору за порогами HSV (RED_HSV_RANGES), без ML. "
                        "Ціль симуляції — червоний дрон.", sim_ok=True)
class RedBlobDetector(Detector):
    """Детекція червоних плям по кольору в HSV (тест без ML).

    Повертає всі плями з площею >= min_area, від найбільшої до найменшої.
    З селектором primary поведінка та сама, що й раніше (береться найбільша).
    """

    def __init__(self, hsv_ranges=config.RED_HSV_RANGES, min_area=config.MIN_CONTOUR_AREA):
        self._ranges = [(np.array(lo), np.array(hi)) for lo, hi in hsv_ranges]
        self._min_area = min_area

    def detect(self, frame, timestamp):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask = None
        for lo, hi in self._ranges:
            part = cv2.inRange(hsv, lo, hi)
            mask = part if mask is None else mask | part

        mask = cv2.erode(mask, None, iterations=1)
        mask = cv2.dilate(mask, None, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs = [(cv2.contourArea(c), c) for c in contours]
        blobs = sorted((b for b in blobs if b[0] >= self._min_area), key=lambda b: -b[0])
        out = []
        for _, contour in blobs:
            x, y, w, h = cv2.boundingRect(contour)
            out.append(Detection(x, y, w, h, timestamp))
        return out
