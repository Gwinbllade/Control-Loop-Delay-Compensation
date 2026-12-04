"""YOLO detectors (Ultralytics YOLOv5u / v8 / 11 / 26) on ready COCO weights, without fine-tuning.

Two backends:
    ultralytics -- the ultralytics package + torch (GPU via CUDA if torch has CUDA);
                   a .pt model (ultralytics itself downloads known weights into models/);
    onnx        -- cv2.dnn.readNetFromONNX, no torch; an .onnx model obtained
                   by export (python tools/get_models.py); on the pip build of OpenCV -- CPU only.
backend="auto": .onnx -> onnx; .pt and ultralytics installed -> ultralytics;
.pt without ultralytics -> models/<same name>.onnx, if present.

License of the Ultralytics weights and code -- AGPL-3.0 (see docs/DETECTION.md).
Heavy imports -- only in the constructor: without ultralytics/torch the module is imported
and the detectors stay in the registry (the ONNX backend works).
"""

from pathlib import Path

import cv2
import numpy as np

from .base import DETECTORS
from ._nn import (COCO_CLASSES, MODELS_DIR, NNDetector, decode_yolo, filter_and_nms, has_module,
                  letterbox, onnx_net, resolve_model, torch_device, unletterbox)

DEFAULT_MODEL = "yolo11n.pt"


class _UltralyticsBackend:
    """Wrapper of ultralytics.YOLO: BGR frame -> (xyxy, score, cls) in frame pixels."""

    def __init__(self, path, device, imgsz, half):
        from ultralytics import YOLO  # noqa: PLC0415 -- lazy import (torch ≈ 2 s)

        path = Path(path)
        # Known weights (yolo11n.pt, yolov8n.pt, yolo26n.pt ...) are downloaded by ultralytics
        # itself -- to the given path, i.e. into models/, not into the current folder.
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(str(path), task="detect")
        self.device = torch_device(device)
        self.half = bool(half) and self.device != "cpu"
        self.imgsz = int(imgsz)
        self._extra = {}
        if self.half:
            # In new ultralytics half is replaced by quantize=16 (half only warns).
            from ultralytics.cfg import DEFAULT_CFG_DICT  # noqa: PLC0415

            self._extra = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
        self.speed = {}  # last ultralytics r.speed: preprocess / inference / postprocess, ms
        names = self.model.names
        self.names = tuple(names[i] for i in sorted(names)) if isinstance(names, dict) else tuple(names)
        self.name = "ultralytics"

    def __call__(self, frame, conf, iou, classes, max_det):
        r = self.model.predict(frame, imgsz=self.imgsz, conf=conf, iou=iou, max_det=max_det,
                               classes=None if classes is None else list(classes),
                               device=self.device, verbose=False, **self._extra)[0]
        self.speed = r.speed
        b = r.boxes
        if b is None or len(b) == 0:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32)
        return (b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                b.cls.cpu().numpy().astype(np.int32))


class _OnnxYoloBackend:
    """YOLO in ONNX via cv2.dnn: letterbox -> network -> decode_yolo -> NMS -> frame."""

    def __init__(self, path, device, imgsz):
        self.net, self.name = onnx_net(path, device)
        self.device = "cuda" if self.name.endswith("cuda") else "cpu"
        self.imgsz = int(imgsz)
        self.names = COCO_CLASSES

    def __call__(self, frame, conf, iou, classes, max_det):
        img, scale, pad = letterbox(frame, self.imgsz)
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)  # BGR -> RGB, 0..1, NCHW
        self.net.setInput(blob)
        xyxy, score, cls, end2end = decode_yolo(self.net.forward())
        xyxy, score, cls = filter_and_nms(xyxy, score, cls, conf, None if end2end else iou,
                                          classes, max_det)
        return unletterbox(xyxy, scale, pad, frame.shape[1], frame.shape[0]), score, cls


def _pick_backend(model, backend):
    path = resolve_model(model)
    ext = path.suffix.lower()
    if backend == "auto":
        if ext == ".onnx":
            backend = "onnx"
        elif has_module("ultralytics"):
            backend = "ultralytics"
        else:
            alt = resolve_model(Path(path.name).with_suffix(".onnx").name)
            if not alt.is_file():
                raise RuntimeError(
                    f"{path.name} requires the ultralytics package (pip install ultralytics) or "
                    f"the ONNX model {alt} (python tools/get_models.py {path.stem} --onnx on a machine with "
                    "ultralytics).")
            path, backend = alt, "onnx"
    if backend == "onnx" and ext == ".pt":
        path = resolve_model(Path(path.name).with_suffix(".onnx").name)
    if backend not in ("ultralytics", "onnx"):
        raise ValueError(f"backend must be auto | ultralytics | onnx, not '{backend}'")
    return path, backend


@DETECTORS.register(
    "yolo_coco", title="YOLO: COCO classes",
    tip="Any of the 80 COCO classes (parameter classes: numbers or names, e.g. classes=person,car; "
        "without it -- all). Default model yolo11n.pt, backend ultralytics (GPU) or ONNX "
        "(cv2.dnn). Ultralytics weights -- AGPL-3.0. Real camera only.",
    sim_ok=False)
class YoloDetector(NNDetector):
    """YOLO detector on ready COCO weights (without fine-tuning).

    Parameters (all can be passed via --detector-param key=value):
        model   -- path or name of the weights: yolo11n.pt (default), yolo26n.pt, yolov8n.pt,
                   models/yolo11n.onnx ...; a name without a folder is looked up in models/;
        backend -- "auto" | "ultralytics" | "onnx";
        conf    -- confidence threshold (0.4); iou -- NMS threshold (0.5);
        imgsz   -- network input size (640; for ONNX -- the one it was exported with);
        classes -- class numbers/names (None -- all);
        device  -- "auto" (cuda:0 if torch sees a GPU) | "cpu" | "cuda:0";
        half    -- FP16 on GPU (False); max_det -- maximum number of boxes (100);
        aim, upper_frac -- aim point (NNDetector); warmup -- warm-up in the constructor;
        conf_low -- threshold of weak boxes (DET_CONF_LOW); normalize -- auto | clahe | off (DET_NORMALIZE).
    """

    def __init__(self, model=DEFAULT_MODEL, backend="auto", conf=0.4, iou=0.5, imgsz=640,
                 classes=None, device="auto", half=False, max_det=100, aim="center",
                 upper_frac=0.4, warmup=True, conf_low=None, normalize=None):
        path, backend = _pick_backend(model, backend)
        if backend == "ultralytics":
            self._net = _UltralyticsBackend(path, device, imgsz, half)
        else:
            self._net = _OnnxYoloBackend(path, device, imgsz)
        self.names = self._net.names
        super().__init__(conf, iou, classes, max_det, aim, upper_frac, conf_low, normalize)
        self.model_path = str(path)
        self.backend = self._net.name
        self.device = self._net.device
        if warmup:
            self.warmup()

    def _infer(self, frame):
        return self._net(frame, self.infer_conf, self.iou, self.classes, self.max_det)

    def describe(self):
        return f"{type(self).__name__}: {Path(self.model_path).name}, backend {self.backend}, device {self.device}"


@DETECTORS.register(
    "yolo_person", title="YOLO: people",
    tip="People (COCO class person) with a ready YOLO model without fine-tuning: yolo11n.pt via "
        "ultralytics (GPU if CUDA is available) or ONNX via cv2.dnn. Parameters: model, conf, iou, imgsz, "
        "device, aim=upper -- aim at the head/shoulders. Real camera only: there are no people "
        "in the simulation. Ultralytics weights -- AGPL-3.0.",
    sim_ok=False)
class YoloPersonDetector(YoloDetector):
    """YOLO that returns only people (COCO class 0), label="person"."""

    def __init__(self, model=DEFAULT_MODEL, classes=(0,), **params):
        super().__init__(model=model, classes=classes, **params)


__all__ = ["YoloDetector", "YoloPersonDetector", "DEFAULT_MODEL", "MODELS_DIR"]
