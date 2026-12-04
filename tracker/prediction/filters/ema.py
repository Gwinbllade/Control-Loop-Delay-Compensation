"""Exponential smoothing of the position (EMA), without a velocity estimate."""

from ... import config
from .base import FILTERS, StateFilter


@FILTERS.register("ema", order=0, title="EMA (no velocity)",
                  tip="Exponential smoothing of the position; does not estimate velocity, "
                      "so the prediction equals the current estimate.")
class EmaFilter(StateFilter):
    """x_k = x_{k−1} + α·(z_k − x_{k−1}); the prediction for any moment is x_k.

    α -- the share of the new measurement on each frame (α = 1 -- no
    smoothing). As in EmaPredictor (reactive), α does not depend on dt:
    this way the pred_ang mode with EMA differs from the baseline only in the space
    in which the position is smoothed.
    """

    def __init__(self, alpha=config.PRED_EMA_ALPHA):
        super().__init__()
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._x = None

    def update(self, z, t, r_scale=None):
        if self._x is None:
            self._x = [float(z[0]), float(z[1])]
        else:
            for i in (0, 1):
                if z[i] is not None:  # None -- no measurement along this axis
                    self._x[i] += self.alpha * (z[i] - self._x[i])
        self.t = t

    def coast(self, t):
        if self._x is not None:
            self.t = t

    @property
    def position(self):
        return tuple(self._x)

    @property
    def velocity(self):
        return 0.0, 0.0

    def reset(self):
        self._x = None
        self.t = None
