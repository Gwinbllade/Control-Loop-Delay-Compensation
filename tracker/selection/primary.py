from ..detection.base import pick_primary
from .base import SELECTORS, TargetSelector


@SELECTORS.register("primary", title="Largest / most confident",
                    tip="On each frame separately: the object with the highest confidence, on a tie — "
                        "the largest. No memory: with several objects the camera may jump between them.")
class PrimarySelector(TargetSelector):
    """No memory: pick_primary on each frame (behavior before selectors appeared).

    A weak detection (Detection.weak) -- only if there are no strong ones and it is at the place
    of the last target (TargetSelector._filter_weak).
    """

    def select(self, detections, frame, timestamp, ctx=None):
        detections = self._filter_weak(detections, timestamp)
        chosen = pick_primary([d for d in detections if not d.weak]) or pick_primary(detections)
        self._remember(chosen, timestamp)
        return chosen

    def reset(self):
        self._weak_ref = None
