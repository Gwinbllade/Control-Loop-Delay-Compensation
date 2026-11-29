"""Фільтр Калмана з моделлю сталої швидкості (CV) і дискретним білим шумом прискорення."""

from ... import config
from .base import FILTERS, StateFilter


class _AxisKF:
    """Одна вісь: стан (x, v), коваріація P = [[p11, p12], [p12, p22]].

    Модель на кроці dt (дискретний білий шум прискорення, DWNA):
        x_k = F·x_{k−1} + G·a,  F = [[1, dt], [0, 1]],  G = [dt²/2, dt]ᵀ,  a ~ N(0, q)
        Q = G·Gᵀ·q = q·[[dt⁴/4, dt³/2], [dt³/2, dt²]]
        z_k = H·x_k + w,        H = [1, 0],             w ~ N(0, r)
    Формули записано для 2×2 у явному вигляді (без numpy): на кадр -- десятки операцій.
    """

    __slots__ = ("x", "v", "p11", "p12", "p22")

    def __init__(self, z, r, v0):
        self.x, self.v = float(z), 0.0
        self.p11, self.p12, self.p22 = r, 0.0, v0 * v0

    def predict(self, dt, q):
        """Апріорний крок: x = F·x, P = F·P·Fᵀ + Q."""
        self.x += self.v * dt
        dt2 = dt * dt
        self.p11 += 2 * dt * self.p12 + dt2 * self.p22 + q * dt2 * dt2 / 4
        self.p12 += dt * self.p22 + q * dt2 * dt / 2
        self.p22 += q * dt2

    def correct(self, z, r):
        """Апостеріорний крок: K = P·Hᵀ/S, S = H·P·Hᵀ + R, x += K·e, P = (I − K·H)·P."""
        s = self.p11 + r
        k1, k2 = self.p11 / s, self.p12 / s
        e = z - self.x
        self.x += k1 * e
        self.v += k2 * e
        p11, p12 = self.p11, self.p12
        self.p11 = (1 - k1) * p11
        self.p12 = (1 - k1) * p12
        self.p22 -= k2 * p12


@FILTERS.register("kalman", order=2, title="Калман (CV)",
                  tip="Фільтр Калмана, модель сталої швидкості з білим шумом прискорення; "
                      "q -- дисперсія прискорення, (°/с²)², r -- шуму вимірювання, °².")
class KalmanCVFilter(StateFilter):
    """Фільтр Калмана CV зі змінним dt, незалежно по осях.

    Модель обох осей однакова, Q і R діагональні за осями, H вибирає лише
    положення -- тому 4×4 фільтр зі станом (z1, v1, z2, v2) розпадається на
    два незалежні 2×2 блоки, якщо початкова коваріація блочно-діагональна.
    Окремі 2×2 фільтри дають той самий результат дешевше і дозволяють мати
    різну дисперсію шуму вимірювання по осях (r_scale).

    q  -- дисперсія прискорення цілі σ_a², (од./с²)²;
    r  -- дисперсія шуму вимірювання σ_z², од.²;
    v0 -- СКВ невідомої початкової швидкості, од./с (P₀ = diag(r, v0²)).
    """

    def __init__(self, q=config.PRED_KALMAN_Q, r=config.PRED_KALMAN_R, v0=config.PRED_KALMAN_V0):
        super().__init__()
        if q < 0 or r <= 0:
            raise ValueError("потрібно q ≥ 0, r > 0")
        self.q, self.r, self.v0 = q, r, v0
        self._axes = None

    def update(self, z, t, r_scale=None):
        rs = r_scale or (1.0, 1.0)
        if self._axes is None:
            self._axes = [_AxisKF(z[i], self.r * rs[i], self.v0) for i in (0, 1)]
            self.t = t
            return
        dt = max(0.0, t - self.t)
        for i, ax in enumerate(self._axes):
            if dt > 0:
                ax.predict(dt, self.q)
            if z[i] is not None:  # None -- по осі вимірювання немає, лише прогноз
                ax.correct(z[i], self.r * rs[i])
        self.t = max(self.t, t)

    def coast(self, t):
        if self._axes is None:
            return
        dt = t - self.t
        if dt > 0:
            for ax in self._axes:
                ax.predict(dt, self.q)
            self.t = t

    @property
    def position(self):
        return self._axes[0].x, self._axes[1].x

    @property
    def velocity(self):
        return self._axes[0].v, self._axes[1].v

    @property
    def position_std(self):
        """СКВ оцінки положення по осях (√p11)."""
        return tuple(ax.p11 ** 0.5 for ax in self._axes)

    def reset(self):
        self._axes = None
        self.t = None
