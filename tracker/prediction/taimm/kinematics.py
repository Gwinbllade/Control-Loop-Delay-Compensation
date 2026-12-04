"""Target motion models for one angle (state x = [φ, ω, a]: angle, °; velocity, °/s; acceleration, °/s²).

Both models are defined in continuous time  dx = A·x·dt + G·dw,  E[dw²] = q·dt,
and are discretized for an arbitrary step T by the Van Loan method (Van Loan, 1978):

    M = [[-A, G·q·Gᵀ], [0, Aᵀ]]·T,   E = exp(M),   F = E₂₂ᵀ,   Q = F·E₁₂.

So the steps between frames may be uneven, and the prediction is made for
any horizon with the same formula.

* CV (Constant Velocity, "nearly constant velocity"): white noise acceleration with
  intensity q_cv, °²/s³. The component a in this model decays quickly
  (time constant A_DECAY_S), so that after mixing in the IMM the acceleration from
  the maneuver model is not dragged into straight-line motion.
* Singer (Singer, 1970): acceleration is an Ornstein--Uhlenbeck process with
  maneuver time constant τ_m and std σ_m: ȧ = −a/τ_m + w,  q = 2·σ_m²/τ_m.
  The acceleration prediction decays, so the extrapolation does not "fly apart" over
  a long horizon, as in the constant acceleration model.

numpy without scipy: matrix exponential -- scaling and squaring
with a Taylor series (6×6 matrix, norm after scaling < 0.5).
"""

import math

import numpy as np

A_DECAY_S = 0.02  # acceleration decay time constant in the CV model, s


def expm(m):
    """exp(m) for a small square matrix: scaling-and-squaring + Taylor series."""
    norm = np.abs(m).sum(axis=1).max()
    s = max(0, int(math.ceil(math.log2(norm / 0.5)))) if norm > 0.5 else 0
    a = m / (2.0 ** s)
    out = np.eye(m.shape[0])
    term = np.eye(m.shape[0])
    for k in range(1, 14):
        term = term @ a / k
        out = out + term
    for _ in range(s):
        out = out @ out
    return out


class MotionModel:
    """Linear motion model  A = [[0, 1, 0], [0, 0, c], [0, 0, −β]],  noise on component g.

    F(T) -- analytically (needed on every prediction with an arbitrary horizon):
        F = [[1, T, c·(βT − 1 + e^{−βT})/β²], [0, 1, c·(1 − e^{−βT})/β], [0, 0, e^{−βT}]];
    Q(T) -- by the Van Loan method, cached by step (1 ms precision).
    """

    def __init__(self, name, c, beta, g_index, q):
        self.name = name
        self.c, self.beta = float(c), float(beta)
        self.A = np.array([[0, 1, 0], [0, 0, c], [0, 0, -beta]], float)
        self.G = np.zeros((3, 1))
        self.G[g_index, 0] = 1.0
        self.q = float(q)
        self._qcache = {}

    def transition(self, dt):
        b, c = self.beta, self.c
        e = math.exp(-b * dt)
        return np.array([[1.0, dt, c * (b * dt - 1.0 + e) / (b * b)],
                         [0.0, 1.0, c * (1.0 - e) / b],
                         [0.0, 0.0, e]])

    def noise(self, dt):
        key = round(dt * 1000)
        hit = self._qcache.get(key)
        if hit is not None:
            return hit
        dt_q = key / 1000.0
        n = 3
        m = np.zeros((2 * n, 2 * n))
        m[:n, :n] = -self.A
        m[:n, n:] = self.G @ self.G.T * self.q
        m[n:, n:] = self.A.T
        e = expm(m * dt_q)
        qd = e[n:, n:].T @ e[:n, n:]
        qd = 0.5 * (qd + qd.T)
        if len(self._qcache) > 2048:
            self._qcache.clear()
        self._qcache[key] = qd
        return qd

    def discretize(self, dt):
        """(F, Q) for a step dt, s."""
        return self.transition(dt), self.noise(dt)


def cv_model(q_cv):
    """Nearly constant velocity: φ̇ = ω, ω̇ = w (intensity q_cv, °²/s³), a ≈ 0."""
    return MotionModel("CV", 0.0, 1.0 / A_DECAY_S, 1, q_cv)


def singer_model(sigma_m, tau_m):
    """Singer model: ȧ = −a/τ_m + w, q = 2σ_m²/τ_m (σ_m, °/s²; τ_m, s)."""
    return MotionModel("Singer", 1.0, 1.0 / tau_m, 2, 2.0 * sigma_m ** 2 / tau_m)
