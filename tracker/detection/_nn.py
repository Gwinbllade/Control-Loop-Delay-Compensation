"""Common code for neural network detectors (YOLO, YOLOX and future ones).

The module name starts with "_", so DETECTORS.discover does not import it as
a plugin: there are no registered detectors here, only building blocks.
Heavy dependencies (torch, ultralytics) are NOT imported at module level here --
only inside functions, when they are really called.

What is here:
    MODELS_DIR            -- the models/ folder in the repository root (in .gitignore);
    COCO_CLASSES          -- 80 COCO class names (index = YOLO class number);
    class_ids(...)        -- classes from a parameter (numbers, names, string "0,2") -> tuple of numbers;
    resolve_model(...)    -- model name/path -> Path (also looks in models/);
    letterbox(...)        -- scaling preserving the aspect ratio + padding;
    decode_yolo(...)      -- ONNX output of YOLOv5 / v8 / 11 / 26 -> boxes, scores, classes, end2end;
    decode_yolox(...)     -- ONNX output of YOLOX (without decode_in_inference) -> the same;
    nms(...)              -- non-maximum suppression (cv2.dnn.NMSBoxesBatched);
    torch_device(...)     -- "auto" -> "cuda:0" if torch sees a GPU, otherwise "cpu";
    onnx_net(...)         -- cv2.dnn.readNetFromONNX with a choice of backend;
    NNDetector            -- base class: threshold, classes, aim point, warm-up,
                             conversion of boxes to Detection.

A new neural network detector = a subclass of NNDetector with the method _infer(frame)
that returns boxes in pixels of the source frame (see yolo.py, yolox.py).
"""

import importlib.util
from pathlib import Path

import cv2
import numpy as np

from .. import clock, config
from ..models import Detection
from .base import Detector

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)

AIMS = ("center", "upper")
NORMALIZE_MODES = ("auto", "clahe", "off")


def exposure_fix(frame, mode="auto", dark=None, bright=None, target=None):
    """Exposure correction only for the network input -> (frame, gamma or None).

    "auto": if the mean frame brightness is outside [dark, bright] (DET_LUMA_DARK/BRIGHT) --
    gamma correction that brings it to target (DET_LUMA_TARGET); otherwise the frame as is.
    "clahe": the same + CLAHE (contrast equalization) on the brightness in LAB.
    "off": no changes. ≈ 0.5 ms (auto) and ≈ 3 ms (clahe) at 640×480.
    On photos with people (ultralytics assets) with exposure ×0.03…×8 YOLO11n with auto finds
    6/6 people in the darkest frames vs 5/6 without correction; YOLOX is robust even without it.
    """
    if mode == "off":
        return frame, None
    dark = config.DET_LUMA_DARK if dark is None else dark
    bright = config.DET_LUMA_BRIGHT if bright is None else bright
    target = config.DET_LUMA_TARGET if target is None else target
    small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
    m = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
    gamma = None
    if not dark <= m <= bright:
        gamma = float(np.clip(np.log(target / 255.0) / np.log(min(max(m, 3.0), 250.0) / 255.0), 0.25, 3.0))
        lut = (np.clip((np.arange(256) / 255.0) ** gamma, 0.0, 1.0) * 255).astype(np.uint8)
        frame = cv2.LUT(frame, lut)
    if mode == "clahe":
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = _clahe().apply(lab[:, :, 0])
        frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return frame, gamma


_CLAHE = None


def _clahe():
    global _CLAHE
    if _CLAHE is None:
        _CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return _CLAHE


def has_module(name):
    """Whether the package is installed (without importing -- importing torch takes seconds)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def class_ids(classes, names=COCO_CLASSES):
    """Classes from a parameter -> tuple of numbers or None (all classes).

    Accepts None/"all", a number, a name ("person"), a list of numbers/names or a string
    from the command line "0,2" / "person,car" (--detector-param classes=0,2).
    """
    if classes is None or (isinstance(classes, str) and classes.strip().lower() in ("", "all", "*")):
        return None
    if isinstance(classes, (int, np.integer)):
        items = [int(classes)]
    elif isinstance(classes, str):
        items = [c.strip() for c in classes.replace(";", ",").split(",") if c.strip()]
    else:
        items = list(classes)
    out = []
    lookup = {n.lower(): i for i, n in enumerate(names)}
    for c in items:
        if isinstance(c, str) and not c.lstrip("-").isdigit():
            if c.lower() not in lookup:
                raise ValueError(f"unknown class '{c}'; examples: {', '.join(names[:8])}, ...")
            out.append(lookup[c.lower()])
        else:
            out.append(int(c))
    return tuple(out)


def resolve_model(model):
    """Model name or path -> Path.

    Order: the path as is (absolute or relative to the current folder), then models/<name>.
    If the file is nowhere, returns models/<name> (it may be downloaded by
    ultralytics or tools/get_models.py).
    """
    p = Path(model)
    if p.is_file():
        return p
    q = MODELS_DIR / p.name
    if q.is_file():
        return q
    return p if p.parent != Path(".") else q


def letterbox(img, size, color=(114, 114, 114), center=True):
    """Scales the frame into a size×size square without distorting the aspect ratio.

    Returns (image, scale, (dx, dy)): a source frame pixel (x, y)
    maps to (x·scale + dx, y·scale + dy). center=False -- padding only
    on the right and bottom (this is how YOLOX prepares frames).
    """
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    dx = (size - nw) // 2 if center else 0
    dy = (size - nh) // 2 if center else 0
    out = np.full((size, size, 3), color, dtype=np.uint8)
    out[dy:dy + nh, dx:dx + nw] = resized
    return out, scale, (dx, dy)


def unletterbox(xyxy, scale, pad, frame_w, frame_h):
    """Boxes from network input coordinates -> into source frame pixels (with clipping)."""
    if len(xyxy) == 0:
        return xyxy.reshape(0, 4)
    out = xyxy.astype(np.float32).copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - pad[0]) / scale
    out[:, [1, 3]] = (out[:, [1, 3]] - pad[1]) / scale
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, frame_w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, frame_h)
    return out


def _cxcywh_to_xyxy(b):
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                     b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], axis=1)


def decode_yolo(output):
    """ONNX YOLO model output -> (xyxy [N,4], score [N], cls [N], end2end) in input coordinates.

    end2end=True -- the model has already suppressed duplicates, NMS is not needed.

    Recognizes the format by the number of columns (after transposing, if needed):
        6       -- end-to-end without NMS (YOLO26, YOLOv10): x1, y1, x2, y2, score, class;
        4 + nc  -- YOLOv8 / YOLO11 / YOLO26 one-to-many, output 1×(4+nc)×8400: cx, cy, w, h, class scores;
        5 + nc  -- YOLOv5, output 1×25200×85: cx, cy, w, h, objectness, class scores.
    4 + nc can be told from 5 + nc only by nc: for COCO (80 classes) these are 84 and 85.
    """
    out = np.asarray(output, dtype=np.float32)
    out = out.reshape(out.shape[-2], out.shape[-1]) if out.ndim >= 2 else out.reshape(1, -1)
    if out.shape[0] < out.shape[1] and out.shape[0] != 6:  # 84×8400 -> 8400×84
        out = out.T
    cols = out.shape[1]
    if cols == 6:
        return out[:, :4], out[:, 4], out[:, 5].astype(np.int32), True
    if cols == 5 + len(COCO_CLASSES):  # YOLOv5: objectness × class score
        cls_scores = out[:, 5:] * out[:, 4:5]
    else:
        cls_scores = out[:, 4:]
    cls = cls_scores.argmax(axis=1).astype(np.int32)
    score = cls_scores[np.arange(len(out)), cls]
    return _cxcywh_to_xyxy(out[:, :4]), score, cls, False


def decode_yolox(output, size, strides=(8, 16, 32)):
    """ONNX YOLOX output (1×N×(5+nc), export without decode_in_inference) -> (xyxy, score, cls).

    The network outputs offsets relative to the grid cells and logarithms of the sizes; here
    they are converted to input pixels (like demo_postprocess in Megvii YOLOX).
    """
    out = np.asarray(output, dtype=np.float32).reshape(-1, np.asarray(output).shape[-1]).copy()
    grids, expanded = [], []
    for s in strides:
        n = size // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        expanded.append(np.full((n * n, 1), s))
    grids = np.concatenate(grids).astype(np.float32)
    expanded = np.concatenate(expanded).astype(np.float32)
    if len(grids) != len(out):
        raise ValueError(f"the YOLOX output has {len(out)} cells, while for input {size} "
                         f"{len(grids)} are expected: check imgsz (nano/tiny -- 416, s and larger -- 640)")
    out[:, :2] = (out[:, :2] + grids) * expanded
    out[:, 2:4] = np.exp(out[:, 2:4]) * expanded
    cls_scores = out[:, 5:] * out[:, 4:5]
    cls = cls_scores.argmax(axis=1).astype(np.int32)
    score = cls_scores[np.arange(len(out)), cls]
    return _cxcywh_to_xyxy(out[:, :4]), score, cls


def filter_and_nms(xyxy, score, cls, conf, iou, classes=None, max_det=100, agnostic=False):
    """Confidence threshold, class selection and NMS separately for each class.

    Returns the same arrays sorted by decreasing score. iou=None -- without NMS
    (for end-to-end models that have already suppressed duplicates).
    """
    keep = score >= conf
    if classes is not None:
        keep &= np.isin(cls, classes)
    xyxy, score, cls = xyxy[keep], score[keep], cls[keep]
    if len(score) == 0:
        return xyxy.reshape(0, 4), score, cls
    if iou is not None:
        idx = nms(xyxy, score, cls, conf, iou, agnostic)
        xyxy, score, cls = xyxy[idx], score[idx], cls[idx]
    order = np.argsort(-score)[:max_det]
    return xyxy[order], score[order], cls[order]


def nms(xyxy, score, cls, conf, iou, agnostic=False):
    """Box indices after NMS (cv2.dnn.NMSBoxesBatched -- separately in each class)."""
    boxes = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy]
    scores = [float(s) for s in score]
    if agnostic:
        idx = cv2.dnn.NMSBoxes(boxes, scores, conf, iou)
    else:
        idx = cv2.dnn.NMSBoxesBatched(boxes, scores, [int(c) for c in cls], conf, iou)
    return np.asarray(idx, dtype=np.int64).reshape(-1)


def torch_device(device="auto"):
    """"auto" -> "cuda:0" if torch sees a GPU with CUDA, otherwise "cpu"; the rest -- as is.

    Imports torch (≈ 1–3 s), so call it only from the detector constructor.
    """
    import torch  # noqa: PLC0415 -- lazy import of a heavy dependency

    dev = str(device).lower()
    if dev in ("auto", ""):
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev.startswith("cuda") or dev.isdigit():
        if not torch.cuda.is_available():
            print(f"Warning: device {device} is unavailable (torch without CUDA or no GPU) -- running on the CPU.")
            return "cpu"
        return f"cuda:{dev}" if dev.isdigit() else dev
    return dev


def onnx_net(path, device="auto"):
    """cv2.dnn.Net from an ONNX file and a description of the backend ("opencv-cpu" / "opencv-cuda").

    CUDA in cv2.dnn exists only in OpenCV built with CUDA (the pip package opencv-python
    is built without it), so "auto" almost always gives the CPU.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no model file {path}; download it: python tools/get_models.py")
    # The file is read by Python, not OpenCV: cv2 on Windows does not open paths with Cyrillic.
    buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    want_cuda = str(device).lower() in ("auto", "cuda", "gpu") or str(device).lower().startswith("cuda")
    has_cuda = hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0
    if want_cuda and has_cuda:
        # The new OpenCV 5 engine supports only the CPU, so for CUDA -- the classic one.
        net = cv2.dnn.readNetFromONNX(buf, cv2.dnn.ENGINE_CLASSIC)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        return net, "opencv-cuda"
    if str(device).lower().startswith("cuda"):
        print("Warning: OpenCV without CUDA -- the ONNX model runs on the CPU.")
    return cv2.dnn.readNetFromONNX(buf), "opencv-cpu"


def warmup_frame(shape=(480, 640, 3)):
    """A warm-up frame: a photo with people from the ultralytics package (bus.jpg), if present, otherwise noise."""
    h, w = shape[:2]
    try:
        spec = importlib.util.find_spec("ultralytics")
        if spec is not None and spec.origin:
            path = Path(spec.origin).parent / "assets" / "bus.jpg"
            # imdecode from bytes: cv2.imread on Windows does not open paths with Cyrillic.
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return cv2.resize(img, (w, h))
    except (OSError, ImportError, ValueError):
        pass
    return np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)


class NNDetector(Detector):
    """Base class of a neural network detector.

    A subclass defines _infer(frame) -> (xyxy, score, cls) in pixels of the source
    frame (already after the threshold, class selection and NMS) and, if needed, names --
    the class names. The rest is done by this class:
        * Detection(x, y, w, h, timestamp, confidence, label) for each box,
          from the most confident (one target is chosen by the selector, not the detector);
        * aim -- which part of the box to consider the target: "center" -- the whole box
          (center -- the middle of the box), "upper" -- the upper upper_frac of the height
          (for a person -- the head and shoulders; see docs/DETECTION.md);
        * conf_low -- boxes with conf_low ≤ confidence < conf are returned as weak
          (Detection.weak): the selector takes them only as a continuation of an existing target
          (config.DET_CONF_LOW; 0 or ≥ conf -- disabled). A subclass compares the scores
          with self.infer_conf (the lower of the two thresholds), not with self.conf;
        * normalize -- exposure correction of the network input (exposure_fix, DET_NORMALIZE);
        * warmup() -- several runs on a frame with people (warmup_frame), so that the first
          real frame does not give a τ_det jump (CUDA, memory allocation).
    The backend and device attributes -- for the log and messages.
    """

    names = COCO_CLASSES

    def __init__(self, conf=0.4, iou=0.5, classes=None, max_det=100, aim="center", upper_frac=0.4,
                 conf_low=None, normalize=None):
        if aim not in AIMS:
            raise ValueError(f"aim must be one of {AIMS}, not '{aim}'")
        normalize = config.DET_NORMALIZE if normalize is None else str(normalize).lower()
        if normalize not in NORMALIZE_MODES:
            raise ValueError(f"normalize must be one of {NORMALIZE_MODES}, not '{normalize}'")
        self.normalize = normalize
        self.last_gamma = None  # gamma of the last frame (None -- without correction)
        self.conf = float(conf)
        conf_low = config.DET_CONF_LOW if conf_low is None else float(conf_low)
        self.conf_low = conf_low if 0 < conf_low < self.conf else None
        self.iou = None if iou is None else float(iou)
        self.classes = class_ids(classes, self.names)
        self.max_det = int(max_det)
        self.aim = aim
        self.upper_frac = float(upper_frac)
        self.backend = "?"
        self.device = "cpu"
        self.last_infer_s = 0.0  # duration of the last _infer, s (for diagnostics)

    @property
    def infer_conf(self):
        """Threshold for _infer: the lower of conf and conf_low (weak boxes are needed too)."""
        return self.conf if self.conf_low is None else self.conf_low

    def _infer(self, frame):
        raise NotImplementedError

    def label_of(self, cls):
        cls = int(cls)
        return self.names[cls] if 0 <= cls < len(self.names) else str(cls)

    def detect(self, frame, timestamp):
        t0 = clock.now()
        net_in, self.last_gamma = exposure_fix(frame, self.normalize)
        xyxy, score, cls = self._infer(net_in)
        self.last_infer_s = clock.now() - t0
        out = []
        for (x1, y1, x2, y2), s, c in zip(xyxy, score, cls):
            if s < self.conf and (self.conf_low is None or s < self.conf_low):
                continue  # a subclass that does not know about infer_conf might have returned everything
            x, y = int(round(x1)), int(round(y1))
            w, h = int(round(x2 - x1)), int(round(y2 - y1))
            if w <= 0 or h <= 0:
                continue
            if self.aim == "upper":
                h = max(1, int(round(h * self.upper_frac)))
            out.append(Detection(x, y, w, h, timestamp, confidence=float(s), label=self.label_of(c),
                                 weak=bool(s < self.conf)))
        out.sort(key=lambda d: -d.confidence)
        return out

    def warmup(self, frame=None, shape=(480, 640, 3), runs=3):
        """Several runs before the first real frame.

        Best -- a frame with objects (warmup_frame): on an empty frame
        NMS and box post-processing are not called, and the first frame with people is still
        longer (~0.1 s on GPU).
        """
        if frame is None:
            frame = warmup_frame(shape)
        for _ in range(runs):
            self._infer(frame)

    def describe(self):
        return f"{type(self).__name__}: backend {self.backend}, device {self.device}"
