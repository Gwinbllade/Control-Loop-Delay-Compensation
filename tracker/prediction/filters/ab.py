"""α-β (g-h) filter: position and velocity with constant correction coefficients."""

import math

from ... import config
from .base import FILTERS, StateFilter

_MIN_DT = 1e-4  # s; a measurement at almost the same moment -- position correction only


def kalata_gains(q, r, dt):
    """Constant coefficients α, β of the steady-state Kalman filter for the CV model with
    discrete white noise acceleration (Kalata, 1984).

    Maneuvering index λ = σ_a·dt² / σ_z, where σ_a² = q -- acceleration
    variance, σ_z² = r -- measurement noise variance:
        α = −(λ² + 8λ − (λ + 4)·√(λ² + 8λ)) / 8,
        β = (λ² + 4λ − λ·√(λ² + 8λ)) / 4.
    """
    lam = math.sqrt(q) * dt * dt / math.sqrt(r)
    s = math.sqrt(lam * lam + 8 * lam)
    alpha = -(lam * lam + 8 * lam - (lam + 4) * s) / 8
    beta = (lam * lam + 4 * lam - lam * s) / 4
    return alpha, beta


def benedict_bordner_beta(alpha):
    """β = α² / (2 − α): a compromise between noise suppression and lag on a maneuver."""
    return alpha * alpha / (2 - alpha)


@FILTERS.register("ab", order=1, title="α-β (g-h)",
                  tip="Положення і швидкість зі сталими коефіцієнтами α, β "
                      "(за замовчуванням β за Бенедиктом–Борднером).")
class AlphaBetaFilter(StateFilter):
    """α-β filter with variable step dt, independent over the two axes.

        prediction: x⁻ = x + v·dt
        innovation: e  = z − x⁻
        correction: x  = x⁻ + α·e,   v = v + (β / dt)·e

    Coefficients: alpha, beta (beta=None -- Benedict–Bordner). If
    q or r is given (as for the Kalman filter; the missing one -- PRED_KALMAN_Q / PRED_KALMAN_R),
    α and β are computed on every step from
    the actual dt by Kalata -- this is the steady-state Kalman filter of the same model.
    Initialization from two points: the first measurement -- position,
    the second -- velocity as a difference.
    """

    def __init__(self, alpha=config.PRED_AB_ALPHA, beta=config.PRED_AB_BETA, q=None, r=None):
        super().__init__()
        if q is not None or r is not None:  # the missing one -- as for the Kalman filter
            q = config.PRED_KALMAN_Q if q is None else q
            r = config.PRED_KALMAN_R if r is None else r
            if q <= 0 or r <= 0:
                raise ValueError("q > 0, r > 0 are required")
        self.q, self.r = q, r
        if q is None:
            if not 0 < alpha <= 1:
                raise ValueError("alpha must be in (0, 1]")
            beta = benedict_bordner_beta(alpha) if beta is None else beta
            if not 0 <= beta < 4 - 2 * alpha:  # stability limit of the α-β filter
                raise ValueError("beta outside the stability region 0 ≤ β < 4 − 2α")
        self.alpha, self.beta = alpha, beta
        self._x = None
        self._v = [0.0, 0.0]
        self._n = 0  # how many measurements were accepted after reset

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
            if z[i] is None:  # no measurement along the axis -- only propagation by velocity
                if dt >= _MIN_DT:
                    self._x[i] += self._v[i] * dt
                continue
            if dt < _MIN_DT:
                self._x[i] += (self.alpha if self.q is None else 0.5) * (z[i] - self._x[i])
                continue
            if self._n == 1:  # second point: velocity from the difference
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
