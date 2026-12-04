"""Frame source."""

import cv2
import numpy as np

from . import clock, config


class FrameDeduper:
    """Discards repeats of the same frame returned by cap.read().

    What happens (live runs 29.11.2026, YuNet face detector 7 ms and YOLO on GPU):
    a webcam in a room really gives ~8 new frames/s (long exposure), and
    cap.read() returns the same frame 3–4 times in a row -- 50–74 % of the "frames" were
    repeats, both in dim and bright light. The pipeline treated each repeat as
    a new frame with a new time t_cap, so for the 2nd–4th copy the frame is actually older by
    30–100 ms than CAMERA_DELAY_S: the camera's own motion got into the person's position
    (φ jumped by 10–20°), and the filter took the same box as several independent measurements.
    The camera jerked and lost the person.

    A repeat is a frame that differs from the previous new frame on average by less
    than max_diff brightness levels (0–255) on pixels subsampled by step
    (≈ 20 µs). A real new frame even of a still scene differs by sensor noise;
    if there is no new frame for longer than max_wait_s, a repeat is returned too (a still
    noiseless scene does not "hang" the pipeline).
    """

    def __init__(self, max_diff=None, max_wait_s=None, step=8):
        self.max_diff = config.CAMERA_DUP_DIFF if max_diff is None else max_diff
        self.max_wait_s = config.CAMERA_DUP_MAX_WAIT_S if max_wait_s is None else max_wait_s
        self.step = step
        self._sig = None
        self._t_new = None
        self.duplicates = 0  # how many repeats were discarded (runtime.json)
        self.frames = 0  # how many new frames were returned

    def is_duplicate(self, frame, t):
        """True -- the frame repeats the previous new one (it must be skipped)."""
        sig = frame[::self.step, ::self.step].astype(np.int16)
        if (self._sig is not None and sig.shape == self._sig.shape and t - self._t_new < self.max_wait_s
                and float(np.abs(sig - self._sig).mean()) <= self.max_diff):
            self.duplicates += 1
            return True
        self._sig, self._t_new = sig, t
        self.frames += 1
        return False


class Camera:
    """USB camera via OpenCV. read() returns (frame, time of receipt).

    Repeats of the same frame (FrameDeduper, config.CAMERA_DEDUP) are skipped:
    read() waits for a really new frame, and its time is the moment it first arrived.
    """

    def __init__(self, index=0, width=config.FRAME_WIDTH, height=config.FRAME_HEIGHT, dedup=None):
        self._cap = cv2.VideoCapture(index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Do not accumulate old frames -- otherwise we see the object with a delay.
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self._cap.isOpened():
            raise RuntimeError("Failed to open the camera.")
        dedup = config.CAMERA_DEDUP if dedup is None else dedup
        self.dedup = FrameDeduper() if dedup else None

    @property
    def duplicates(self):
        return 0 if self.dedup is None else self.dedup.duplicates

    def read(self):
        """Returns (frame, timestamp) or (None, timestamp) if the frame was not read."""
        while True:
            ok, frame = self._cap.read()
            timestamp = clock.now()
            if not ok:
                return None, timestamp
            if self.dedup is None or not self.dedup.is_duplicate(frame, timestamp):
                return frame, timestamp

    def close(self):
        self._cap.release()
