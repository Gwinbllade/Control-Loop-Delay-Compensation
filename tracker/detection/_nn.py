"""Спільне для детекторів на нейромережах (YOLO, YOLOX та майбутніх).

Модуль починається з «_», тому DETECTORS.discover його не імпортує як
плагін: тут немає зареєстрованих детекторів, лише будівельні блоки.
Важкі залежності (torch, ultralytics) тут НЕ імпортуються на рівні модуля --
лише всередині функцій, коли їх справді викликають.

Що є:
    MODELS_DIR            -- тека models/ у корені репозиторію (у .gitignore);
    COCO_CLASSES          -- 80 назв класів COCO (індекс = номер класу YOLO);
    class_ids(...)        -- класи з параметра (номери, назви, рядок "0,2") -> кортеж номерів;
    resolve_model(...)    -- ім'я/шлях моделі -> Path (шукає також у models/);
    letterbox(...)        -- масштабування зі збереженням пропорцій + рамка;
    decode_yolo(...)      -- вихід ONNX YOLOv5 / v8 / 11 / 26 -> рамки, бали, класи, end2end;
    decode_yolox(...)     -- вихід ONNX YOLOX (без decode_in_inference) -> те саме;
    nms(...)              -- придушення немаксимумів (cv2.dnn.NMSBoxesBatched);
    torch_device(...)     -- "auto" -> "cuda:0", якщо torch бачить GPU, інакше "cpu";
    onnx_net(...)         -- cv2.dnn.readNetFromONNX з вибором бекенда;
    NNDetector            -- базовий клас: поріг, класи, точка наведення, прогрів,
                             перетворення рамок у Detection.

Новий детектор на нейромережі = нащадок NNDetector з методом _infer(frame),
що повертає рамки в пікселях вихідного кадру (див. yolo.py, yolox.py).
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
    """Корекція експозиції лише для входу мережі -> (кадр, гамма або None).

    "auto": якщо середня яскравість кадру поза [dark, bright] (DET_LUMA_DARK/BRIGHT) --
    гамма-корекція, що зводить її до target (DET_LUMA_TARGET); інакше кадр як є.
    "clahe": те саме + CLAHE (вирівнювання контрасту) по яскравості в LAB.
    "off": без змін. ≈ 0.5 мс (auto) і ≈ 3 мс (clahe) на 640×480.
    На фото з людьми (ultralytics assets) з експозицією ×0.03…×8 YOLO11n з auto знаходить
    у найтемніших кадрах 6/6 людей проти 5/6 без корекції; YOLOX стійкий і без неї.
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
    """Чи встановлено пакет (без імпорту -- імпорт torch займає секунди)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def class_ids(classes, names=COCO_CLASSES):
    """Класи з параметра -> кортеж номерів або None (усі класи).

    Приймає None/"all", число, назву ("person"), список чисел/назв або рядок
    з командного рядка "0,2" / "person,car" (--detector-param classes=0,2).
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
                raise ValueError(f"невідомий клас '{c}'; приклади: {', '.join(names[:8])}, ...")
            out.append(lookup[c.lower()])
        else:
            out.append(int(c))
    return tuple(out)


def resolve_model(model):
    """Ім'я або шлях моделі -> Path.

    Порядок: шлях як є (абсолютний або від поточної теки), потім models/<ім'я>.
    Якщо файлу ніде немає, повертає models/<ім'я> (його може завантажити
    ultralytics або tools/get_models.py).
    """
    p = Path(model)
    if p.is_file():
        return p
    q = MODELS_DIR / p.name
    if q.is_file():
        return q
    return p if p.parent != Path(".") else q


def letterbox(img, size, color=(114, 114, 114), center=True):
    """Масштабує кадр у квадрат size×size без спотворення пропорцій.

    Повертає (зображення, scale, (dx, dy)): піксель вихідного кадру (x, y)
    переходить у (x·scale + dx, y·scale + dy). center=False -- рамка лише
    праворуч і знизу (так готує кадри YOLOX).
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
    """Рамки з координат входу мережі -> у пікселі вихідного кадру (з обрізанням)."""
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
    """Вихід ONNX-моделі YOLO -> (xyxy [N,4], score [N], cls [N], end2end) у координатах входу.

    end2end=True -- модель уже придушила дублікати, NMS не потрібен.

    Розпізнає формат за кількістю стовпців (після транспонування, якщо треба):
        6       -- end-to-end без NMS (YOLO26, YOLOv10): x1, y1, x2, y2, бал, клас;
        4 + nc  -- YOLOv8 / YOLO11 / YOLO26 one-to-many, вихід 1×(4+nc)×8400: cx, cy, w, h, бали класів;
        5 + nc  -- YOLOv5, вихід 1×25200×85: cx, cy, w, h, objectness, бали класів.
    Відрізнити 4 + nc від 5 + nc можна лише за nc: для COCO (80 класів) це 84 і 85.
    """
    out = np.asarray(output, dtype=np.float32)
    out = out.reshape(out.shape[-2], out.shape[-1]) if out.ndim >= 2 else out.reshape(1, -1)
    if out.shape[0] < out.shape[1] and out.shape[0] != 6:  # 84×8400 -> 8400×84
        out = out.T
    cols = out.shape[1]
    if cols == 6:
        return out[:, :4], out[:, 4], out[:, 5].astype(np.int32), True
    if cols == 5 + len(COCO_CLASSES):  # YOLOv5: objectness × бал класу
        cls_scores = out[:, 5:] * out[:, 4:5]
    else:
        cls_scores = out[:, 4:]
    cls = cls_scores.argmax(axis=1).astype(np.int32)
    score = cls_scores[np.arange(len(out)), cls]
    return _cxcywh_to_xyxy(out[:, :4]), score, cls, False


def decode_yolox(output, size, strides=(8, 16, 32)):
    """Вихід ONNX YOLOX (1×N×(5+nc), експорт без decode_in_inference) -> (xyxy, score, cls).

    Мережа видає зсуви відносно комірок сітки і логарифми розмірів; тут
    вони переводяться в пікселі входу (як demo_postprocess у Megvii YOLOX).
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
        raise ValueError(f"вихід YOLOX має {len(out)} комірок, а для входу {size} очікується "
                         f"{len(grids)}: перевірте imgsz (nano/tiny -- 416, s і більші -- 640)")
    out[:, :2] = (out[:, :2] + grids) * expanded
    out[:, 2:4] = np.exp(out[:, 2:4]) * expanded
    cls_scores = out[:, 5:] * out[:, 4:5]
    cls = cls_scores.argmax(axis=1).astype(np.int32)
    score = cls_scores[np.arange(len(out)), cls]
    return _cxcywh_to_xyxy(out[:, :4]), score, cls


def filter_and_nms(xyxy, score, cls, conf, iou, classes=None, max_det=100, agnostic=False):
    """Поріг впевненості, відбір класів і NMS окремо для кожного класу.

    Повертає ті самі масиви, впорядковані за спаданням бала. iou=None -- без NMS
    (для end-to-end моделей, що вже придушили дублікати).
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
    """Індекси рамок після NMS (cv2.dnn.NMSBoxesBatched -- окремо в кожному класі)."""
    boxes = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy]
    scores = [float(s) for s in score]
    if agnostic:
        idx = cv2.dnn.NMSBoxes(boxes, scores, conf, iou)
    else:
        idx = cv2.dnn.NMSBoxesBatched(boxes, scores, [int(c) for c in cls], conf, iou)
    return np.asarray(idx, dtype=np.int64).reshape(-1)


def torch_device(device="auto"):
    """"auto" -> "cuda:0", якщо torch бачить GPU з CUDA, інакше "cpu"; решта -- як є.

    Імпортує torch (≈ 1–3 с), тому викликайте лише з конструктора детектора.
    """
    import torch  # noqa: PLC0415 -- лінивий імпорт важкої залежності

    dev = str(device).lower()
    if dev in ("auto", ""):
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev.startswith("cuda") or dev.isdigit():
        if not torch.cuda.is_available():
            print(f"Увага: пристрій {device} недоступний (torch без CUDA або немає GPU) -- працюю на CPU.")
            return "cpu"
        return f"cuda:{dev}" if dev.isdigit() else dev
    return dev


def onnx_net(path, device="auto"):
    """cv2.dnn.Net з файлу ONNX і опис бекенда ("opencv-cpu" / "opencv-cuda").

    CUDA у cv2.dnn є лише в OpenCV, зібраному з CUDA (pip-пакет opencv-python
    -- без неї), тому "auto" майже завжди дає CPU.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"немає файлу моделі {path}; завантажте: python tools/get_models.py")
    # Файл читає Python, а не OpenCV: cv2 у Windows не відкриває шляхи з кирилицею.
    buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    want_cuda = str(device).lower() in ("auto", "cuda", "gpu") or str(device).lower().startswith("cuda")
    has_cuda = hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0
    if want_cuda and has_cuda:
        # Новий рушій OpenCV 5 підтримує лише CPU, тому для CUDA -- класичний.
        net = cv2.dnn.readNetFromONNX(buf, cv2.dnn.ENGINE_CLASSIC)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        return net, "opencv-cuda"
    if str(device).lower().startswith("cuda"):
        print("Увага: OpenCV без CUDA -- ONNX-модель працює на CPU.")
    return cv2.dnn.readNetFromONNX(buf), "opencv-cpu"


def warmup_frame(shape=(480, 640, 3)):
    """Кадр для прогріву: фото з людьми з пакета ultralytics (bus.jpg), якщо він є, інакше шум."""
    h, w = shape[:2]
    try:
        spec = importlib.util.find_spec("ultralytics")
        if spec is not None and spec.origin:
            path = Path(spec.origin).parent / "assets" / "bus.jpg"
            # imdecode з байтів: cv2.imread у Windows не відкриває шляхи з кирилицею.
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return cv2.resize(img, (w, h))
    except (OSError, ImportError, ValueError):
        pass
    return np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)


class NNDetector(Detector):
    """Базовий клас детектора на нейромережі.

    Нащадок задає _infer(frame) -> (xyxy, score, cls) у пікселях вихідного
    кадру (вже після порогу, відбору класів і NMS) і, за потреби, names --
    назви класів. Решту робить цей клас:
        * Detection(x, y, w, h, timestamp, confidence, label) для кожної рамки,
          від найвпевненішої (обирає одну ціль селектор, а не детектор);
        * aim -- яку частину рамки вважати ціллю: "center" -- усю рамку
          (центр -- середина рамки), "upper" -- верхні upper_frac висоти
          (для людини -- голова і плечі; див. docs/DETECTION.md);
        * conf_low -- рамки з conf_low ≤ впевненість < conf повертаються як слабкі
          (Detection.weak): селектор бере їх лише як продовження наявної цілі
          (config.DET_CONF_LOW; 0 або ≥ conf -- вимкнено). Нащадок порівнює бали
          з self.infer_conf (нижчий із двох порогів), а не з self.conf;
        * normalize -- корекція експозиції входу мережі (exposure_fix, DET_NORMALIZE);
        * warmup() -- кілька прогонів на кадрі з людьми (warmup_frame), щоб перший
          справжній кадр не давав стрибка τ_det (CUDA, розподіл пам'яті).
    Атрибути backend і device -- для журналу й повідомлень.
    """

    names = COCO_CLASSES

    def __init__(self, conf=0.4, iou=0.5, classes=None, max_det=100, aim="center", upper_frac=0.4,
                 conf_low=None, normalize=None):
        if aim not in AIMS:
            raise ValueError(f"aim має бути одним з {AIMS}, а не '{aim}'")
        normalize = config.DET_NORMALIZE if normalize is None else str(normalize).lower()
        if normalize not in NORMALIZE_MODES:
            raise ValueError(f"normalize має бути одним з {NORMALIZE_MODES}, а не '{normalize}'")
        self.normalize = normalize
        self.last_gamma = None  # гамма останнього кадру (None -- без корекції)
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
        self.last_infer_s = 0.0  # тривалість останнього _infer, с (для діагностики)

    @property
    def infer_conf(self):
        """Поріг для _infer: нижчий з conf і conf_low (слабкі рамки теж потрібні)."""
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
                continue  # нащадок, що не знає про infer_conf, міг повернути все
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
        """Кілька прогонів до першого справжнього кадру.

        Найкраще -- кадр з об'єктами (warmup_frame): на порожньому кадрі не
        викликаються NMS і постобробка рамок, і перший кадр з людьми все одно
        довший (~0.1 с на GPU).
        """
        if frame is None:
            frame = warmup_frame(shape)
        for _ in range(runs):
            self._infer(frame)

    def describe(self):
        return f"{type(self).__name__}: бекенд {self.backend}, пристрій {self.device}"
