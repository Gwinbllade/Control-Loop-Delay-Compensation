"""Яскравість кадру і різка зміна освітлення.

Що відбувається з веб-камерою при різкій зміні світла (увімкнули лампу, відчинили
штору, камера повернулась до вікна): автоекспозиція підлаштовується 0.5–2 с, і кілька
кадрів майже чорні або пересвічені; у темряві експозиція довша -- рух камери дає
розмиття. Детектор у цей час пропускає людину або дає низьку впевненість, а колір
(гістограма вигляду в селекторі memory) змінюється. Сама людина при цьому нікуди не
ділась, тож компоненти мають не «губити» її, а перечекати.

LightMonitor (одна на конвеєр, TrackingPipeline.context) веде повільне середнє
яскравості (стала LIGHT_SLOW_TAU_S) і вважає «зміною світла» кадр, яскравість якого
відходить від нього більше ніж на max(LIGHT_ABS, LIGHT_REL·середнє). FrameContext.light_t --
момент останнього такого кадру; компоненти перевіряють ctx.light_recent(t, вікно).
"""

import math

import cv2

from . import config


def frame_luma(frame):
    """Середня яскравість кадру 0–255 (сірий, зменшений до 80×60 -- ≈ 0.1 мс)."""
    small = cv2.resize(frame, (80, 60), interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(small.mean())


class LightMonitor:
    """Повільне середнє яскравості і момент останньої різкої зміни."""

    def __init__(self, tau_s=None, abs_thr=None, rel_thr=None):
        self.tau_s = config.LIGHT_SLOW_TAU_S if tau_s is None else tau_s
        self.abs_thr = config.LIGHT_ABS if abs_thr is None else abs_thr
        self.rel_thr = config.LIGHT_REL if rel_thr is None else rel_thr
        self.slow = None
        self._t = None
        self.light_t = None  # момент останнього кадру зі зміною світла
        self.changed = False  # цей кадр почав нову зміну (для події light_change)
        self.last_delta = 0.0
        self._above = False  # попередній кадр теж відходив від середнього

    def update(self, luma, t):
        """Новий кадр. Повертає light_t (None -- різких змін ще не було)."""
        self.changed = False
        if self.slow is None:
            self.slow, self._t = luma, t
            return self.light_t
        delta = luma - self.slow
        self.last_delta = delta
        above = abs(delta) > max(self.abs_thr, self.rel_thr * self.slow)
        if above:
            # Нова зміна -- перший кадр після спокою (не частіше LIGHT_EVENT_GAP_S: захист від
            # мерехтіння біля порогу); поки яскравість відходить від середнього, вікно подовжується.
            self.changed = not self._above and (self.light_t is None
                                                or t - self.light_t > config.LIGHT_EVENT_GAP_S)
            self.light_t = t
        self._above = above
        a = 1.0 - math.exp(-max(t - self._t, 0.0) / self.tau_s)
        self.slow += a * delta
        self._t = t
        return self.light_t
