"""Target selectors: List[Detection] -> Detection. The SELECTORS registry is filled
automatically from all modules of the package (tracker.registry)."""

from .base import SELECTORS, TargetSelector

SELECTORS.discover(__name__, __path__)

from .primary import PrimarySelector  # noqa: E402

__all__ = ["SELECTORS", "TargetSelector", "PrimarySelector"]
