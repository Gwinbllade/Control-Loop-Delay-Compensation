"""Детектор облич YuNet (OpenCV Zoo, MIT) через cv2.FaceDetectorYN -- для роботи з близької відстані.

Чому обличчя, а не вся людина. Установка працює з людиною за 0.5–3 м: з такої відстані
людина (1.7 м) займає 30–90° по вертикалі при куті огляду ~47°, і рамку детектора людей
майже завжди обрізає край кадру (у живих прогонах верх обрізано в 50–100 % кадрів, низ --
у 30–100 %, docs/BOX_PREDICTOR.md). Обличчя (~0.16 × 0.22 м) за 0.8 м -- це ~11 × 16°,
тобто цілком у кадрі, рамка тісна й стабільна, а точка наведення -- саме те, що треба
показувати. Детектори людей (yolo_person, yolox_person, hog_person) лишаються в реєстрі
для експериментів.

YuNet: ~75 тис. параметрів, вихід -- рамка, 5 точок обличчя (очі, ніс, кути рота) і бал.
Модель -- models/face_detection_yunet_2023mar.onnx (python tools/get_models.py yunet).
Вхід мережі зменшується до input_width (320) зі збереженням пропорцій: на цьому CPU
5–7 мс замість 17–26 мс на 640×480, бали ті самі, а обличчя на 25–85 % висоти кадру
(крупний план) знаходяться впевнено (бал 0.8–0.9). Мережа читається з байтів: cv2 у
Windows не відкриває шляхи з кирилицею.

Решту (поріг, слабкі детекції conf_low, корекція експозиції normalize, label="face",
точка наведення aim) робить NNDetector.
"""

from pathlib import Path

import cv2
import numpy as np

from ._nn import NNDetector, resolve_model
from .base import DETECTORS

DEFAULT_MODEL = "face_detection_yunet_2023mar.onnx"


@DETECTORS.register(
    "yunet_face", title="YuNet: обличчя (MIT)",
    tip="Обличчя людини (OpenCV Zoo YuNet, ~0.2 МБ, CPU 5–7 мс): з близької відстані обличчя цілком у "
        "кадрі, коли тіло обрізане краями. Модель: python tools/get_models.py yunet. Параметри: conf (0.6), "
        "conf_low (0.3), nms (0.3), input_width (320), pad (розширити рамку, частка), max_det. "
        "Лише для реальної камери: у симуляції облич немає.",
    sim_ok=False)
class YuNetFaceDetector(NNDetector):
    """Обличчя (label="face") детектором YuNet.

    model       -- файл ONNX (ім'я без теки шукається в models/);
    conf        -- поріг бала (0.6; справжні обличчя на фото -- 0.6–0.93, хибні -- 0.33–0.46);
    conf_low    -- поріг слабких рамок (0.3): лише продовження вже знайденого обличчя;
    nms         -- поріг IoU придушення немаксимумів;
    input_width -- ширина входу мережі, px (кадр зменшується зі збереженням пропорцій;
                   None або ≥ ширини кадру -- без зменшення);
    top_k       -- скільки рамок до NMS;
    pad         -- розширити рамку на цю частку з кожного боку (0 -- рамка обличчя як є;
                   0.3 -- голова з волоссям);
    max_det, aim, upper_frac, normalize, warmup -- як у NNDetector / інших детекторах.
    Після detect(): last_landmarks -- [N, 10] точки обличчя (x, y × 5) у пікселях кадру
    для рамок останнього кадру (у порядку виходу мережі).
    """

    names = ("face",)

    def __init__(self, model=DEFAULT_MODEL, conf=0.6, nms=0.3, input_width=320, top_k=50, max_det=20,
                 pad=0.0, aim="center", upper_frac=0.4, conf_low=0.3, normalize=None, warmup=True):
        super().__init__(conf, nms, None, max_det, aim, upper_frac, conf_low, normalize)
        path = Path(resolve_model(model))
        if not path.is_file():
            raise FileNotFoundError(f"немає моделі {path}; завантажте: python tools/get_models.py yunet")
        self.model_path = str(path)
        self.input_width = None if input_width in (None, 0, "none") else int(input_width)
        self.top_k = int(top_k)
        self.pad = float(pad)
        buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        self._det = cv2.FaceDetectorYN.create("onnx", buf, np.array([], np.uint8), (320, 240),
                                              self.infer_conf, float(nms), self.top_k)
        self._size = (320, 240)
        self.backend, self.device = "opencv-yunet", "cpu"
        self.last_landmarks = np.zeros((0, 10), np.float32)
        if warmup:
            self.warmup()

    def _infer(self, frame):
        H, W = frame.shape[:2]
        w = W if not self.input_width or self.input_width >= W else self.input_width
        h = int(round(H * w / W))
        img = frame if w == W else cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        if (w, h) != self._size:
            self._det.setInputSize((w, h))
            self._size = (w, h)
        self._det.setScoreThreshold(self.infer_conf)
        _, faces = self._det.detect(img)
        if faces is None or len(faces) == 0:
            self.last_landmarks = np.zeros((0, 10), np.float32)
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
        faces = faces[np.argsort(-faces[:, 14])][: self.max_det]
        s = W / w
        x, y, bw, bh = (faces[:, i] * s for i in range(4))
        px, py = bw * self.pad, bh * self.pad
        xyxy = np.stack([x - px, y - py, x + bw + px, y + bh + py], axis=1)
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, W)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, H)
        self.last_landmarks = (faces[:, 4:14] * s).astype(np.float32)
        return xyxy.astype(np.float32), faces[:, 14].astype(np.float32), np.zeros(len(faces), np.int64)

    def describe(self):
        return f"{type(self).__name__}: {Path(self.model_path).name}, вхід {self.input_width or 'як кадр'} px, CPU"


__all__ = ["YuNetFaceDetector", "DEFAULT_MODEL"]
