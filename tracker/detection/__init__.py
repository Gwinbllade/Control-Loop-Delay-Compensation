"""Detectors: frame -> List[Detection]. The DETECTORS registry is filled automatically
from all modules of the package (tracker.registry)."""

from .base import DETECTORS, Detector, pick_primary

DETECTORS.discover(__name__, __path__)

from .red_blob import RedBlobDetector  # noqa: E402

__all__ = ["DETECTORS", "Detector", "pick_primary", "RedBlobDetector"]
