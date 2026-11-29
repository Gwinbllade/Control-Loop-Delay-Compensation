"""Фільтри стану для режимів прогнозу (pred_img, pred_ang). Реєстр FILTERS
заповнюється автоматично з усіх модулів пакета (tracker.registry)."""

from .base import FILTERS, StateFilter

FILTERS.discover(__name__, __path__)

from .ab import AlphaBetaFilter  # noqa: E402
from .ema import EmaFilter  # noqa: E402
from .kalman import KalmanCVFilter  # noqa: E402

__all__ = ["FILTERS", "StateFilter", "EmaFilter", "AlphaBetaFilter", "KalmanCVFilter"]
