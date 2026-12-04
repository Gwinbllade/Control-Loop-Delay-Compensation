"""Frame brightness and abrupt lighting changes.

What happens to a webcam on an abrupt lighting change (a lamp switched on, a curtain
opened, the camera turned towards a window): auto exposure adapts for 0.5–2 s, and several
frames are almost black or overexposed; in the dark the exposure is longer -- camera motion gives
blur. The detector meanwhile misses the person or gives low confidence, and the color
(the appearance histogram in the memory selector) changes. The person meanwhile has not gone
anywhere, so the components should not "lose" them but wait it out.

LightMonitor (one per pipeline, TrackingPipeline.context) keeps a slow mean of the
brightness (time constant LIGHT_SLOW_TAU_S) and considers a frame a "lighting change" if its brightness
deviates from it by more than max(LIGHT_ABS, LIGHT_REL·mean). FrameContext.light_t --
the moment of the last such frame; components check ctx.light_recent(t, window).
"""

import math

import cv2

from . import config


def frame_luma(frame):
    """Mean frame brightness 0–255 (gray, downscaled to 80×60 -- ≈ 0.1 ms)."""
    small = cv2.resize(frame, (80, 60), interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(small.mean())


class LightMonitor:
    """Slow mean of the brightness and the moment of the last abrupt change."""

    def __init__(self, tau_s=None, abs_thr=None, rel_thr=None):
        self.tau_s = config.LIGHT_SLOW_TAU_S if tau_s is None else tau_s
        self.abs_thr = config.LIGHT_ABS if abs_thr is None else abs_thr
        self.rel_thr = config.LIGHT_REL if rel_thr is None else rel_thr
        self.slow = None
        self._t = None
        self.light_t = None  # moment of the last frame with a lighting change
        self.changed = False  # this frame started a new change (for the light_change event)
        self.last_delta = 0.0
        self._above = False  # the previous frame also deviated from the mean

    def update(self, luma, t):
        """New frame. Returns light_t (None -- no abrupt changes yet)."""
        self.changed = False
        if self.slow is None:
            self.slow, self._t = luma, t
            return self.light_t
        delta = luma - self.slow
        self.last_delta = delta
        above = abs(delta) > max(self.abs_thr, self.rel_thr * self.slow)
        if above:
            # A new change -- the first frame after calm (not more often than LIGHT_EVENT_GAP_S: protection against
            # flicker near the threshold); while the brightness deviates from the mean, the window is extended.
            self.changed = not self._above and (self.light_t is None
                                                or t - self.light_t > config.LIGHT_EVENT_GAP_S)
            self.light_t = t
        self._above = above
        a = 1.0 - math.exp(-max(t - self._t, 0.0) / self.tau_s)
        self.slow += a * delta
        self._t = t
        return self.light_t
