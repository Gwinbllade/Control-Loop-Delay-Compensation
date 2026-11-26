import cv2
import numpy as np

from .. import config
from ..models import Detection
from .base import Detector


class RedBlobDetector(Detector):
    """Детекція червоної плями по кольору в HSV (тест без ML).

    Повертає не більше одного об'єкта -- найбільшу пляму.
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
        if not contours:
            return []

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < self._min_area:
            return []

        x, y, w, h = cv2.boundingRect(largest)
        return [Detection(x, y, w, h, timestamp)]
