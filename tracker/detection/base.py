from abc import ABC, abstractmethod
from typing import List, Optional

from ..models import Detection
from ..registry import Registry

# Detector registry: a new detector -- a new file in tracker/detection/ with
# the decorator @DETECTORS.register("name", title=..., tip=..., sim_ok=...).
DETECTORS = Registry("detector")


class Detector(ABC):
    """Detector interface: frame -> list of ALL found objects.

    One object is chosen by the target selector (tracker.selection), so the detector
    does not discard "extra" objects. Import heavy dependencies (torch etc.)
    in the constructor, not at module level: otherwise nothing will start
    without them (the registry only warns, but the detector will not be in the list).
    """

    @abstractmethod
    def detect(self, frame, timestamp: float) -> List[Detection]:
        ...


def pick_primary(detections: List[Detection]) -> Optional[Detection]:
    """Chooses one target to track: the most confident, on a tie -- the largest."""
    if not detections:
        return None
    return max(detections, key=lambda d: (d.confidence, d.area))
