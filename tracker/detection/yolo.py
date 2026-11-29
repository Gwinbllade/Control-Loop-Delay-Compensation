"""Детектори YOLO (Ultralytics YOLOv5u / v8 / 11 / 26) на готових вагах COCO, без донавчання.

Два бекенди:
    ultralytics -- пакет ultralytics + torch (GPU через CUDA, якщо torch з CUDA);
                   модель .pt (ultralytics сам завантажує відомі ваги в models/);
    onnx        -- cv2.dnn.readNetFromONNX, без torch; модель .onnx, отримана
                   експортом (python tools/get_models.py); на pip-збірці OpenCV -- лише CPU.
backend="auto": .onnx -> onnx; .pt і ultralytics встановлено -> ultralytics;
.pt без ultralytics -> models/<та сама назва>.onnx, якщо є.

Ліцензія ваг і коду Ultralytics -- AGPL-3.0 (див. docs/DETECTION.md).
Важкі імпорти -- лише в конструкторі: без ultralytics/torch модуль імпортується
і детектори лишаються в реєстрі (працює ONNX-бекенд).
"""

from pathlib import Path

import cv2
import numpy as np

from .base import DETECTORS
from ._nn import (COCO_CLASSES, MODELS_DIR, NNDetector, decode_yolo, filter_and_nms, has_module,
                  letterbox, onnx_net, resolve_model, torch_device, unletterbox)

DEFAULT_MODEL = "yolo11n.pt"


class _UltralyticsBackend:
    """Обгортка ultralytics.YOLO: кадр BGR -> (xyxy, score, cls) у пікселях кадру."""

    def __init__(self, path, device, imgsz, half):
        from ultralytics import YOLO  # noqa: PLC0415 -- лінивий імпорт (torch ≈ 2 с)

        path = Path(path)
        # Відомі ваги (yolo11n.pt, yolov8n.pt, yolo26n.pt ...) ultralytics завантажує
        # сам -- за вказаним шляхом, тобто в models/, а не в поточну теку.
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(str(path), task="detect")
        self.device = torch_device(device)
        self.half = bool(half) and self.device != "cpu"
        self.imgsz = int(imgsz)
        self._extra = {}
        if self.half:
            # У нових ultralytics half замінено на quantize=16 (half лише попереджає).
            from ultralytics.cfg import DEFAULT_CFG_DICT  # noqa: PLC0415

            self._extra = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
        self.speed = {}  # останні ultralytics r.speed: preprocess / inference / postprocess, мс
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
    """YOLO в ONNX через cv2.dnn: letterbox -> мережа -> decode_yolo -> NMS -> кадр."""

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
                    f"для {path.name} потрібен пакет ultralytics (pip install ultralytics) або "
                    f"ONNX-модель {alt} (python tools/get_models.py {path.stem} --onnx на машині з "
                    "ultralytics).")
            path, backend = alt, "onnx"
    if backend == "onnx" and ext == ".pt":
        path = resolve_model(Path(path.name).with_suffix(".onnx").name)
    if backend not in ("ultralytics", "onnx"):
        raise ValueError(f"backend має бути auto | ultralytics | onnx, а не '{backend}'")
    return path, backend


@DETECTORS.register(
    "yolo_coco", title="YOLO: класи COCO",
    tip="Будь-які з 80 класів COCO (параметр classes: номери або назви, напр. classes=person,car; "
        "без нього -- усі). Модель за замовчуванням yolo11n.pt, бекенд ultralytics (GPU) або ONNX "
        "(cv2.dnn). Ваги Ultralytics -- AGPL-3.0. Лише для реальної камери.",
    sim_ok=False)
class YoloDetector(NNDetector):
    """Детектор YOLO на готових вагах COCO (без донавчання).

    Параметри (усі можна передати --detector-param ключ=значення):
        model   -- шлях або ім'я ваг: yolo11n.pt (за замовч.), yolo26n.pt, yolov8n.pt,
                   models/yolo11n.onnx ...; ім'я без теки шукається в models/;
        backend -- "auto" | "ultralytics" | "onnx";
        conf    -- поріг впевненості (0.4); iou -- поріг NMS (0.5);
        imgsz   -- розмір входу мережі (640; для ONNX -- той, з яким експортовано);
        classes -- номери/назви класів (None -- усі);
        device  -- "auto" (cuda:0, якщо torch бачить GPU) | "cpu" | "cuda:0";
        half    -- FP16 на GPU (False); max_det -- найбільше рамок (100);
        aim, upper_frac -- точка наведення (NNDetector); warmup -- прогрів у конструкторі;
        conf_low -- поріг слабких рамок (DET_CONF_LOW); normalize -- auto | clahe | off (DET_NORMALIZE).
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
        return f"{type(self).__name__}: {Path(self.model_path).name}, бекенд {self.backend}, пристрій {self.device}"


@DETECTORS.register(
    "yolo_person", title="YOLO: люди",
    tip="Люди (клас person COCO) на готовій моделі YOLO без донавчання: yolo11n.pt через "
        "ultralytics (GPU, якщо є CUDA) або ONNX через cv2.dnn. Параметри: model, conf, iou, imgsz, "
        "device, aim=upper -- наводити на голову/плечі. Лише для реальної камери: у симуляції "
        "людей немає. Ваги Ultralytics -- AGPL-3.0.",
    sim_ok=False)
class YoloPersonDetector(YoloDetector):
    """YOLO, що повертає лише людей (клас 0 COCO), label="person"."""

    def __init__(self, model=DEFAULT_MODEL, classes=(0,), **params):
        super().__init__(model=model, classes=classes, **params)


__all__ = ["YoloDetector", "YoloPersonDetector", "DEFAULT_MODEL", "MODELS_DIR"]
