"""α-β (g-h) фільтр: положення і швидкість зі сталими коефіцієнтами корекції."""

import math

from ... import config
from .base import FILTERS, StateFilter

_MIN_DT = 1e-4  # с; вимірювання майже в той самий момент -- лише корекція положення


def kalata_gains(q, r, dt):
    """Сталі коефіцієнти α, β усталеного фільтра Калмана для моделі CV з
    дискретним білим шумом прискорення (Kalata, 1984).

    Індекс маневреності λ = σ_a·dt² / σ_z, де σ_a² = q -- дисперсія
    прискорення, σ_z² = r -- дисперсія шуму вимірювання:
        α = −(λ² + 8λ − (λ + 4)·√(λ² + 8λ)) / 8,
        β = (λ² + 4λ − λ·√(λ² + 8λ)) / 4.
    """
    lam = math.sqrt(q) * dt * dt / math.sqrt(r)
    s = math.sqrt(lam * lam + 8 * lam)
    alpha = -(lam * lam + 8 * lam - (lam + 4) * s) / 8
    beta = (lam * lam + 4 * lam - lam * s) / 4
    return alpha, beta


def benedict_bordner_beta(alpha):
    """β = α² / (2 − α): компроміс між придушенням шуму і запізненням на маневрі."""
    return alpha * alpha / (2 - alpha)


@FILTERS.register("ab", order=1, title="α-β (g-h)",
                  tip="Положення і швидкість зі сталими коефіцієнтами α, β "
                      "(за замовчуванням β за Бенедиктом–Борднером).")
class AlphaBetaFilter(StateFilter):
    """α-β фільтр зі змінним кроком dt, незалежно по двох осях.

        прогноз:   x⁻ = x + v·dt
        нев'язка:  e  = z − x⁻
        корекція:  x  = x⁻ + α·e,   v = v + (β / dt)·e

    Коефіцієнти: alpha, beta (beta=None -- Бенедикт–Борднер). Якщо задано
    q або r (як у фільтра Калмана; бракуючий -- PRED_KALMAN_Q / PRED_KALMAN_R),
    α і β рахуються на кожному кроці з
    фактичного dt за Калатою -- це усталений фільтр Калмана тієї самої моделі.
    Ініціалізація за двома точками: перше вимірювання -- положення,
    друге -- швидкість як різниця.
    """

    def __init__(self, alpha=config.PRED_AB_ALPHA, beta=config.PRED_AB_BETA, q=None, r=None):
        super().__init__()
        if q is not None or r is not None:  # бракуючий -- як у фільтра Калмана
            q = config.PRED_KALMAN_Q if q is None else q
            r = config.PRED_KALMAN_R if r is None else r
            if q <= 0 or r <= 0:
                raise ValueError("потрібно q > 0, r > 0")
        self.q, self.r = q, r
        if q is None:
            if not 0 < alpha <= 1:
                raise ValueError("alpha має бути в (0, 1]")
            beta = benedict_bordner_beta(alpha) if beta is None else beta
            if not 0 <= beta < 4 - 2 * alpha:  # межа стійкості α-β фільтра
                raise ValueError("beta поза областю стійкості 0 ≤ β < 4 − 2α")
        self.alpha, self.beta = alpha, beta
        self._x = None
        self._v = [0.0, 0.0]
        self._n = 0  # скільки вимірювань прийнято після reset

    def _gains(self, dt, axis, r_scale):
        if self.q is None:
            return self.alpha, self.beta
        r = self.r * (r_scale[axis] if r_scale else 1.0)
        return kalata_gains(self.q, r, dt)

    def update(self, z, t, r_scale=None):
        if self._x is None:
            self._x = [float(z[0]), float(z[1])]
            self._v = [0.0, 0.0]
            self._n, self.t = 1, t
            return
        dt = t - self.t
        for i in (0, 1):
            if z[i] is None:  # по осі вимірювання немає -- лише перенос за швидкістю
                if dt >= _MIN_DT:
                    self._x[i] += self._v[i] * dt
                continue
            if dt < _MIN_DT:
                self._x[i] += (self.alpha if self.q is None else 0.5) * (z[i] - self._x[i])
                continue
            if self._n == 1:  # друга точка: швидкість за різницею
                self._v[i] = (z[i] - self._x[i]) / dt
                self._x[i] = float(z[i])
                continue
            a, b = self._gains(dt, i, r_scale)
            pred = self._x[i] + self._v[i] * dt
            err = z[i] - pred
            self._x[i] = pred + a * err
            self._v[i] += b / dt * err
        if dt >= _MIN_DT:
            self._n += 1
            self.t = t

    def coast(self, t):
        if self._x is None:
            return
        dt = t - self.t
        for i in (0, 1):
            self._x[i] += self._v[i] * dt
        self.t = t

    @property
    def position(self):
        return tuple(self._x)

    @property
    def velocity(self):
        return tuple(self._v)

    def reset(self):
        self._x = None
        self._v = [0.0, 0.0]
        self._n = 0
        self.t = None
