"""Детектори: кадр -> List[Detection]. Реєстр DETECTORS заповнюється автоматично
з усіх модулів пакета (tracker.registry)."""

from .base import DETECTORS, Detector, pick_primary

DETECTORS.discover(__name__, __path__)

from .red_blob import RedBlobDetector  # noqa: E402

__all__ = ["DETECTORS", "Detector", "pick_primary", "RedBlobDetector"]
