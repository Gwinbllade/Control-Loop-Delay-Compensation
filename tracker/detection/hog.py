"""HOG + linear SVM person detector (Dalal, Triggs, 2005) from OpenCV -- no models or neural networks.

A fallback when there are neither ultralytics nor ONNX files: the pedestrian classifier built into
OpenCV (64×128 window, trained on INRIA Person).
Finds full-height people standing upright, taller than ~128 px
in the frame (smaller ones -- only with upscale); works poorly on sitting, partially visible and
close-up people. Much slower and less accurate than YOLO.

In OpenCV 5.0 HOGDescriptor was moved from the main package (opencv-python) to
the xobjdetect module of opencv_contrib, so the detector works with OpenCV 4.x or with
opencv-contrib-python 5.x. Without it the detector stays in the list marked
"unavailable" and gives a clear error on start.
"""

import math

import cv2
import numpy as np

from .base import DETECTORS
from ._nn import NNDetector, nms


def _hog_api():
    """(HOGDescriptor class, getDefaultPeopleDetector function) or None if they are missing."""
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
    title="HOG+SVM: people" + ("" if HOG_AVAILABLE else " (unavailable in this OpenCV)"),
    tip="Classic OpenCV pedestrian detector (HOG + linear SVM, 64×128 window), no models "
        "or neural networks. Only full-height people taller than ~128 px; slower and worse than YOLO. "
        "Requires OpenCV 4.x or opencv-contrib-python 5.x (in OpenCV 5.0 HOG is in contrib). "
        "Real camera only.",
    sim_ok=False)
class HogPersonDetector(NNDetector):
    """HOG + SVM from OpenCV. Returns Detection(label="person").

    Parameters:
        conf       -- minimum distance to the SVM separating hyperplane (0.3); confidence
                      in Detection is its sigmoid, i.e. (0, 1), but it is not a probability;
        iou        -- NMS threshold between boxes of different scales (0.4);
        win_stride -- window stride, px (8; 4 -- more accurate and 2–4 times slower);
        scale      -- scale pyramid step (1.05);
        upscale    -- how many times to enlarge the frame before the search (1.0; 2.0 --
                      people from ~64 px, but ~4 times slower);
        max_det, aim, upper_frac -- as in NNDetector.
    """

    def __init__(self, conf=0.3, iou=0.4, win_stride=8, scale=1.05, upscale=1.0, max_det=20,
                 aim="center", upper_frac=0.4):
        api = _hog_api()
        if api is None:
            raise RuntimeError(
                f"OpenCV {cv2.__version__} has no HOGDescriptor (since OpenCV 5.0 it is in opencv_contrib). "
                "Install opencv-contrib-python instead of opencv-python or choose yolo_person / "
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
