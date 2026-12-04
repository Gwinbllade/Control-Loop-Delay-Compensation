"""Predictors: Detection -> Target. The PREDICTORS registry is filled automatically
from all modules of the package (tracker.registry)."""

from .base import PREDICTORS, Predictor

PREDICTORS.discover(__name__, __path__)

from .ema import EmaPredictor  # noqa: E402
from .filters import FILTERS, StateFilter  # noqa: E402
from .modes import FilteredPredictor, PredAngPredictor, PredImgPredictor, register_mode  # noqa: E402


def predictor_for(mode, filter_name):
    """Name of the registered predictor for the pair (mode, filter) or None."""
    names = PREDICTORS.names(mode=mode, filter=filter_name)
    return names[0] if names else None


def implemented_modes():
    """Modes that have at least one predictor (in registration order)."""
    return list(dict.fromkeys(PREDICTORS.meta(n).get("mode") for n in PREDICTORS.names()))


def implemented_filters(mode=None):
    """Filters implemented for the mode (or for any mode)."""
    names = PREDICTORS.names(mode=mode) if mode else PREDICTORS.names()
    return list(dict.fromkeys(PREDICTORS.meta(n).get("filter") for n in names))


__all__ = ["PREDICTORS", "Predictor", "EmaPredictor", "predictor_for", "implemented_modes",
           "implemented_filters", "FILTERS", "StateFilter", "FilteredPredictor", "PredAngPredictor",
           "PredImgPredictor", "register_mode"]
