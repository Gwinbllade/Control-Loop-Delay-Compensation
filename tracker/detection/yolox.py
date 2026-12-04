"""YOLOX person detector (Megvii, Apache-2.0) via cv2.dnn -- no torch and no AGPL.

Ready COCO ONNX weights are published by Megvii itself (release 0.1.1rc0): yolox_nano.onnx
(input 416), yolox_tiny.onnx (416), yolox_s.onnx (640) -- python tools/get_models.py yolox_tiny.
The model is exported without decode_in_inference, so the grid is decoded by decode_yolox.
Frame preparation as in the Megvii demo: letterbox with padding on the right/bottom (114),
BGR, 0..255 without normalization.
"""

from pathlib import Path

import cv2

from .base import DETECTORS
from ._nn import (NNDetector, decode_yolox, filter_and_nms, letterbox, onnx_net, resolve_model,
                  unletterbox)

DEFAULT_MODEL = "yolox_tiny.onnx"


@DETECTORS.register(
    "yolox_person", title="YOLOX: people (Apache-2.0)",
    tip="People (COCO class person) with the ready Megvii YOLOX model via cv2.dnn, no torch. "
        "Apache-2.0 license (unlike AGPL-3.0 of Ultralytics). Models: yolox_nano / "
        "yolox_tiny (default) / yolox_s -- python tools/get_models.py. Real camera only.",
    sim_ok=False)
class YoloxPersonDetector(NNDetector):
    """YOLOX in ONNX format (cv2.dnn), people only by default.

    Parameters: model (yolox_tiny.onnx), conf (0.4), iou (0.5), imgsz (None -- 416 for
    nano/tiny, 640 for the rest), classes ((0,) -- person), device ("auto"; the pip build
    of OpenCV is CPU only), max_det, aim, upper_frac, warmup, conf_low (weak boxes), normalize.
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
        return f"{type(self).__name__}: {Path(self.model_path).name}, backend {self.backend}"
