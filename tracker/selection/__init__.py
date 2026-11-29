"""Селектори цілі: List[Detection] -> Detection. Реєстр SELECTORS заповнюється
автоматично з усіх модулів пакета (tracker.registry)."""

from .base import SELECTORS, TargetSelector

SELECTORS.discover(__name__, __path__)

from .primary import PrimarySelector  # noqa: E402

__all__ = ["SELECTORS", "TargetSelector", "PrimarySelector"]
