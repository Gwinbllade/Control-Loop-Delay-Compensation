"""Моделі руху цілі для одного кута (стан x = [φ, ω, a]: кут, °; швидкість, °/с; прискорення, °/с²).

Обидві моделі задано в неперервному часі  dx = A·x·dt + G·dw,  E[dw²] = q·dt,
і дискретизуються на довільний крок T методом Ван Лоана (Van Loan, 1978):

    M = [[-A, G·q·Gᵀ], [0, Aᵀ]]·T,   E = exp(M),   F = E₂₂ᵀ,   Q = F·E₁₂.

Тому кроки між кадрами можуть бути нерівними, а прогноз робиться на
будь-який горизонт тією самою формулою.

* CV (Constant Velocity, «майже стала швидкість»): білий шум прискорення з
  інтенсивністю q_cv, °²/с³. Компонента a в цій моделі швидко згасає
  (стала часу A_DECAY_S), щоб після змішування в IMM прискорення з
  маневрової моделі не тягнулося в прямолінійний рух.
* Singer (Singer, 1970): прискорення -- процес Орнштейна--Уленбека зі
  сталою часу маневру τ_m і СКВ σ_m: ȧ = −a/τ_m + w,  q = 2·σ_m²/τ_m.
  Прогноз прискорення згасає, тому екстраполяція не «розлітається» на
  довгому горизонті, як у моделі сталого прискорення.

numpy без scipy: matrix exponential -- масштабування й піднесення до
квадрата з рядом Тейлора (матриця 6×6, норма після масштабування < 0.5).
"""

import math

import numpy as np

A_DECAY_S = 0.02  # стала згасання прискорення в моделі CV, с


def expm(m):
    """exp(m) для невеликої квадратної матриці: scaling-and-squaring + ряд Тейлора."""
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
    """Лінійна модель руху  A = [[0, 1, 0], [0, 0, c], [0, 0, −β]],  шум на компоненту g.

    F(T) -- аналітично (потрібна на кожному прогнозі з довільним горизонтом):
        F = [[1, T, c·(βT − 1 + e^{−βT})/β²], [0, 1, c·(1 − e^{−βT})/β], [0, 0, e^{−βT}]];
    Q(T) -- методом Ван Лоана, з кешем за кроком (точність 1 мс).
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
        """(F, Q) на крок dt, с."""
        return self.transition(dt), self.noise(dt)


def cv_model(q_cv):
    """Майже стала швидкість: φ̇ = ω, ω̇ = w (інтенсивність q_cv, °²/с³), a ≈ 0."""
    return MotionModel("CV", 0.0, 1.0 / A_DECAY_S, 1, q_cv)


def singer_model(sigma_m, tau_m):
    """Модель Зінгера: ȧ = −a/τ_m + w, q = 2σ_m²/τ_m (σ_m, °/с²; τ_m, с)."""
    return MotionModel("Singer", 1.0, 1.0 / tau_m, 2, 2.0 * sigma_m ** 2 / tau_m)
