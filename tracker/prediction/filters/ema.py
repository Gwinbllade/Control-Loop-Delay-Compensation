"""Експоненційне згладжування положення (EMA), без оцінки швидкості."""

from ... import config
from .base import FILTERS, StateFilter


@FILTERS.register("ema", order=0, title="EMA (без швидкості)",
                  tip="Експоненційне згладжування положення; швидкості не оцінює, "
                      "тому прогноз дорівнює поточній оцінці.")
class EmaFilter(StateFilter):
    """x_k = x_{k−1} + α·(z_k − x_{k−1}); прогноз на будь-який момент -- x_k.

    α -- частка нового вимірювання на кожному кадрі (α = 1 -- без
    згладжування). Як і в EmaPredictor (reactive), α не залежить від dt:
    так режим pred_ang з EMA відрізняється від базової лінії лише простором,
    у якому згладжується положення.
    """

    def __init__(self, alpha=config.PRED_EMA_ALPHA):
        super().__init__()
        if not 0 < alpha <= 1:
            raise ValueError("alpha має бути в (0, 1]")
        self.alpha = alpha
        self._x = None

    def update(self, z, t, r_scale=None):
        if self._x is None:
            self._x = [float(z[0]), float(z[1])]
        else:
            for i in (0, 1):
                if z[i] is not None:  # None -- по осі вимірювання немає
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
