"""Детектор людей YOLOX (Megvii, Apache-2.0) через cv2.dnn -- без torch і без AGPL.

Готові ONNX-ваги COCO публікує сам Megvii (реліз 0.1.1rc0): yolox_nano.onnx
(вхід 416), yolox_tiny.onnx (416), yolox_s.onnx (640) -- python tools/get_models.py yolox_tiny.
Модель експортовано без decode_in_inference, тому сітку декодує decode_yolox.
Підготовка кадру як у Megvii demo: letterbox з рамкою праворуч/знизу (114),
BGR, 0..255 без нормування.
"""

from pathlib import Path

import cv2

from .base import DETECTORS
from ._nn import (NNDetector, decode_yolox, filter_and_nms, letterbox, onnx_net, resolve_model,
                  unletterbox)

DEFAULT_MODEL = "yolox_tiny.onnx"


@DETECTORS.register(
    "yolox_person", title="YOLOX: люди (Apache-2.0)",
    tip="Люди (клас person COCO) на готовій моделі Megvii YOLOX через cv2.dnn, без torch. "
        "Ліцензія Apache-2.0 (на відміну від AGPL-3.0 у Ultralytics). Моделі: yolox_nano / "
        "yolox_tiny (за замовч.) / yolox_s -- python tools/get_models.py. Лише для реальної камери.",
    sim_ok=False)
class YoloxPersonDetector(NNDetector):
    """YOLOX у форматі ONNX (cv2.dnn), лише люди за замовчуванням.

    Параметри: model (yolox_tiny.onnx), conf (0.4), iou (0.5), imgsz (None -- 416 для
    nano/tiny, 640 для решти), classes ((0,) -- person), device ("auto"; у pip-збірці
    OpenCV лише CPU), max_det, aim, upper_frac, warmup, conf_low (слабкі рамки), normalize.
    """

    def __init__(self, model=DEFAULT_MODEL, conf=0.4, iou=0.5, imgsz=None, classes=(0,),
                 device="auto", max_det=100, aim="center", upper_frac=0.4, warmup=True,
                 conf_low=None, normalize=None):
        super().__init__(conf, iou, classes, max_det, aim, upper_frac, conf_low, normalize)
        path = resolve_model(model)
        if imgsz is None:
            stem = Path(path).stem.lower()
            imgsz = 416 if ("nano" in stem or "tiny" in stem) else 640
        self.imgsz = int(imgsz)
        self.net, self.backend = onnx_net(path, device)
        self.device = "cuda" if self.backend.endswith("cuda") else "cpu"
        self.model_path = str(path)
        if warmup:
            self.warmup()

    def _infer(self, frame):
        img, scale, pad = letterbox(frame, self.imgsz, center=False)
        self.net.setInput(cv2.dnn.blobFromImage(img, 1.0, swapRB=False))
        xyxy, score, cls = decode_yolox(self.net.forward(), self.imgsz)
        xyxy, score, cls = filter_and_nms(xyxy, score, cls, self.infer_conf, self.iou, self.classes,
                                          self.max_det)
        return unletterbox(xyxy, scale, pad, frame.shape[1], frame.shape[0]), score, cls

    def describe(self):
        return f"{type(self).__name__}: {Path(self.model_path).name}, бекенд {self.backend}"
