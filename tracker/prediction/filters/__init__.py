"""State filters for the prediction modes (pred_img, pred_ang). The FILTERS registry
is filled automatically from all modules of the package (tracker.registry)."""

from .base import FILTERS, StateFilter

FILTERS.discover(__name__, __path__)

from .ab import AlphaBetaFilter  # noqa: E402
from .ema import EmaFilter  # noqa: E402
from .kalman import KalmanCVFilter  # noqa: E402

__all__ = ["FILTERS", "StateFilter", "EmaFilter", "AlphaBetaFilter", "KalmanCVFilter"]
