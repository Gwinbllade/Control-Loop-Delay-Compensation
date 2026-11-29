"""Джерело кадрів."""

import cv2
import numpy as np

from . import clock, config


class FrameDeduper:
    """Відкидає повтори того самого кадру, які віддає cap.read().

    Що відбувається (живі прогони 29.11.2026, детектор облич YuNet 7 мс і YOLO на GPU):
    веб-камера в кімнаті реально дає ~8 нових кадрів/с (довга експозиція), а
    cap.read() повертає той самий кадр 3–4 рази поспіль -- 50–74 % «кадрів» були
    повторами, і за слабкого, і за яскравого світла. Конвеєр вважав кожен повтор
    новим кадром з новим часом t_cap, тож для 2–4-ї копії кадр насправді старший на
    30–100 мс, ніж CAMERA_DELAY_S: рух самої камери потрапляв у положення людини
    (φ стрибав на 10–20°), а фільтр брав ту саму рамку за кілька незалежних вимірювань.
    Камера смикалась і губила людину.

    Повтор -- кадр, що відрізняється від попереднього нового кадру в середньому менше
    ніж на max_diff рівня яскравості (0–255) на проріджених у step разів пікселях
    (≈ 20 мкс). Справжній новий кадр навіть нерухомої сцени відрізняється шумом сенсора;
    якщо ж нового кадру немає довше max_wait_s, повертається і повтор (нерухома
    сцена без шуму не «завішує» конвеєр).
    """

    def __init__(self, max_diff=None, max_wait_s=None, step=8):
        self.max_diff = config.CAMERA_DUP_DIFF if max_diff is None else max_diff
        self.max_wait_s = config.CAMERA_DUP_MAX_WAIT_S if max_wait_s is None else max_wait_s
        self.step = step
        self._sig = None
        self._t_new = None
        self.duplicates = 0  # скільки повторів відкинуто (runtime.json)
        self.frames = 0  # скільки нових кадрів повернуто

    def is_duplicate(self, frame, t):
        """True -- кадр повторює попередній новий (його треба пропустити)."""
        sig = frame[::self.step, ::self.step].astype(np.int16)
        if (self._sig is not None and sig.shape == self._sig.shape and t - self._t_new < self.max_wait_s
                and float(np.abs(sig - self._sig).mean()) <= self.max_diff):
            self.duplicates += 1
            return True
        self._sig, self._t_new = sig, t
        self.frames += 1
        return False


class Camera:
    """USB-камера через OpenCV. read() повертає (кадр, час отримання).

    Повтори того самого кадру (FrameDeduper, config.CAMERA_DEDUP) пропускаються:
    read() чекає справді нового кадру, і його час -- момент, коли він прийшов уперше.
    """

    def __init__(self, index=0, width=config.FRAME_WIDTH, height=config.FRAME_HEIGHT, dedup=None):
        self._cap = cv2.VideoCapture(index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Не накопичувати старі кадри -- інакше бачимо об'єкт із запізненням.
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self._cap.isOpened():
            raise RuntimeError("Не вдалося відкрити камеру.")
        dedup = config.CAMERA_DEDUP if dedup is None else dedup
        self.dedup = FrameDeduper() if dedup else None

    @property
    def duplicates(self):
        return 0 if self.dedup is None else self.dedup.duplicates

    def read(self):
        """Повертає (frame, timestamp) або (None, timestamp), якщо кадр не прочитано."""
        while True:
            ok, frame = self._cap.read()
            timestamp = clock.now()
            if not ok:
                return None, timestamp
            if self.dedup is None or not self.dedup.is_duplicate(frame, timestamp):
                return frame, timestamp

    def close(self):
        self._cap.release()
