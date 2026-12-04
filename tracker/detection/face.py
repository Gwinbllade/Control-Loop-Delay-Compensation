"""YuNet face detector (OpenCV Zoo, MIT) via cv2.FaceDetectorYN -- for working at close range.

Why a face and not the whole person. The rig works with a person at 0.5–3 m: at such a distance
a person (1.7 m) spans 30–90° vertically with a field of view of ~47°, and the person detector box
is almost always clipped by the frame edge (in live runs the top was clipped in 50–100 % of frames, the bottom --
in 30–100 %, docs/BOX_PREDICTOR.md). A face (~0.16 × 0.22 m) at 0.8 m is ~11 × 16°,
i.e. fully in the frame, the box is tight and stable, and the aim point is exactly what should
be shown. The person detectors (yolo_person, yolox_person, hog_person) remain in the registry
for experiments.

YuNet: ~75 k parameters, output -- a box, 5 face landmarks (eyes, nose, mouth corners) and a score.
Model -- models/face_detection_yunet_2023mar.onnx (python tools/get_models.py yunet).
The network input is downscaled to input_width (320) preserving the aspect ratio: on this CPU
5–7 ms instead of 17–26 ms at 640×480, the scores are the same, and faces at 25–85 % of the frame height
(close-up) are found confidently (score 0.8–0.9). The network is read from bytes: cv2 on
Windows does not open paths with Cyrillic.

The rest (threshold, weak detections conf_low, exposure correction normalize, label="face",
aim point aim) is done by NNDetector.
"""

from pathlib import Path

import cv2
import numpy as np

from ._nn import NNDetector, resolve_model
from .base import DETECTORS

DEFAULT_MODEL = "face_detection_yunet_2023mar.onnx"


@DETECTORS.register(
    "yunet_face", title="YuNet: faces (MIT)",
    tip="A person's face (OpenCV Zoo YuNet, ~0.2 MB, CPU 5–7 ms): at close range the face is fully in "
        "the frame when the body is clipped by the edges. Model: python tools/get_models.py yunet. Parameters: conf (0.6), "
        "conf_low (0.3), nms (0.3), input_width (320), pad (enlarge the box, fraction), max_det. "
        "Real camera only: there are no faces in the simulation.",
    sim_ok=False)
class YuNetFaceDetector(NNDetector):
    """Faces (label="face") with the YuNet detector.

    model       -- ONNX file (a name without a folder is looked up in models/);
    conf        -- score threshold (0.6; real faces in photos -- 0.6–0.93, false ones -- 0.33–0.46);
    conf_low    -- threshold of weak boxes (0.3): only a continuation of an already found face;
    nms         -- IoU threshold of non-maximum suppression;
    input_width -- network input width, px (the frame is downscaled preserving the aspect ratio;
                   None or ≥ frame width -- no downscaling);
    top_k       -- how many boxes before NMS;
    pad         -- enlarge the box by this fraction on each side (0 -- the face box as is;
                   0.3 -- the head with hair);
    max_det, aim, upper_frac, normalize, warmup -- as in NNDetector / other detectors.
    After detect(): last_landmarks -- [N, 10] face landmarks (x, y × 5) in frame pixels
    for the boxes of the last frame (in the network output order).
    """

    names = ("face",)

    def __init__(self, model=DEFAULT_MODEL, conf=0.6, nms=0.3, input_width=320, top_k=50, max_det=20,
                 pad=0.0, aim="center", upper_frac=0.4, conf_low=0.3, normalize=None, warmup=True):
        super().__init__(conf, nms, None, max_det, aim, upper_frac, conf_low, normalize)
        path = Path(resolve_model(model))
        if not path.is_file():
            raise FileNotFoundError(f"no model {path}; download it: python tools/get_models.py yunet")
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
        return f"{type(self).__name__}: {Path(self.model_path).name}, input {self.input_width or 'as frame'} px, CPU"


__all__ = ["YuNetFaceDetector", "DEFAULT_MODEL"]
