from abc import ABC, abstractmethod
from typing import List, Optional

from .. import config
from ..models import Detection, FrameContext
from ..registry import Registry

# Target selector registry: a new selection method -- a new file in tracker/selection/
# with the decorator @SELECTORS.register("name", title=..., tip=...).
SELECTORS = Registry("target selector")


class TargetSelector(ABC):
    """Target selection interface: all detections of a frame -> one, which the camera follows.

    Sits in the pipeline between the detector and the predictor. Receives the frame (to
    remember the object's appearance) and FrameContext (camera angle at the moment
    of capture -- for the object position in absolute angles).
    Returns a Detection (may set track_id via dataclasses.replace)
    or None -- no target on this frame.

    The event_listener(type, details) attribute is set by run logging
    (start_run_logging); None -- events are not written anywhere. Call it
    via self._event(...).
    """

    event_listener = None
    _weak_ref = None  # (last chosen detection, time of the last STRONG one) -- for _filter_weak

    @abstractmethod
    def select(self, detections: List[Detection], frame, timestamp: float,
               ctx: Optional[FrameContext] = None) -> Optional[Detection]:
        ...

    def reset(self) -> None:
        """Forget the state (e.g. after returning home)."""

    # ---- weak detections (Detection.weak, config.DET_CONF_LOW) ----
    def _filter_weak(self, detections, timestamp):
        """Keeps strong detections and at most one weak one -- a continuation of the last target.

        A weak one passes if: the target was chosen no longer than DET_WEAK_KEEP_S ago (counted from
        the last strong one -- a chain of weak ones does not last long), no strong one overlaps
        the last target, and the weak one does (IoU ≥ DET_WEAK_IOU or the center within half of its
        size). This way low confidence (lighting change, blur) does not lose the person, but
        a weak box never becomes a new target.
        """
        if not any(d.weak for d in detections):
            return detections
        strong = [d for d in detections if not d.weak]
        ref = self._weak_ref
        if ref is None or timestamp - ref[1] > config.DET_WEAK_KEEP_S:
            return strong
        last = ref[0]
        if any(_near(d, last) for d in strong):
            return strong
        weak = [d for d in detections if d.weak and _near(d, last)]
        if not weak:
            return strong
        return strong + [max(weak, key=lambda d: (_iou(d, last), d.confidence))]

    def _remember(self, chosen, timestamp):
        """Remember the chosen detection for _filter_weak (call at the end of select)."""
        if chosen is None:
            return
        if not chosen.weak or self._weak_ref is None:
            self._weak_ref = (chosen, timestamp)
        else:
            self._weak_ref = (chosen, self._weak_ref[1])

    def _event(self, type_, details=""):
        if self.event_listener is not None:
            try:
                self.event_listener(type_, details)
            except Exception as exc:  # noqa: BLE001 -- logging must not break the pipeline
                print(f"Error writing event {type_}: {exc}")


def _iou(a, b):
    ix = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def _near(d, last):
    """Box d -- the same place as last: IoU ≥ DET_WEAK_IOU or the center within half of last's size."""
    if _iou(d, last) >= config.DET_WEAK_IOU:
        return True
    (cx, cy), (lx, ly) = d.center, last.center
    return abs(cx - lx) <= 0.5 * max(last.w, 1) and abs(cy - ly) <= 0.5 * max(last.h, 1)
