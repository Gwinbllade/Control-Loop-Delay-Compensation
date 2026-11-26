"""Джерело кадрів."""

from . import clock

import cv2

from . import config


class Camera:
    """USB-камера через OpenCV. read() повертає (кадр, час захоплення)."""

    def __init__(self, index=0, width=config.FRAME_WIDTH, height=config.FRAME_HEIGHT):
        self._cap = cv2.VideoCapture(index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Не накопичувати старі кадри -- інакше бачимо об'єкт із запізненням.
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self._cap.isOpened():
            raise RuntimeError("Не вдалося відкрити камеру.")

    def read(self):
        """Повертає (frame, timestamp) або (None, timestamp), якщо кадр не прочитано."""
        ok, frame = self._cap.read()
        timestamp = clock.now()
        return (frame if ok else None), timestamp

    def close(self):
        self._cap.release()
