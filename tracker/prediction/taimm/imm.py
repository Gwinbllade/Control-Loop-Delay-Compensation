"""IMM-фільтр (Interacting Multiple Model; Blom, Bar-Shalom, 1988) для одного кута.

Усі моделі мають спільний стан x = [φ, ω, a] (kinematics.py), тому змішування
-- звичайне зважування станів і коваріацій. Вимірюється лише кут: z = φ + v,
v ~ N(0, R).

Цикл одного кроку (кадру) з інтервалом T:
  1. ймовірності переходу π_ij(T) = Pr{модель j після кроку | модель i}
     з інтенсивностей переходів (1/с) -- не залежать від частоти кадрів;
  2. змішування: c_j = Σ_i π_ij μ_i,  μ_i|j = π_ij μ_i / c_j,
     x0_j = Σ_i μ_i|j x_i,  P0_j = Σ_i μ_i|j [P_i + (x_i − x0_j)(x_i − x0_j)ᵀ];
  3. прогноз кожної моделі на T і оновлення за вимірюванням;
  4. μ_j ∝ c_j · N(ν_j; 0, S_j)  (правдоподібність нев'язки).
Без вимірювання (пропуск детекції) -- лише кроки 1–3 без оновлення, μ_j = c_j.

Комбінований прогноз на горизонт H (без нових вимірювань):
  x̂(t+H) = Σ_j μ_j F_j(H) x_j  -- кожна модель екстраполює по-своєму
  (CV -- лінійно, Singer -- зі згасанням прискорення).
"""

import math

import numpy as np

H_ROW = np.array([[1.0, 0.0, 0.0]])


class AxisImm:
    """IMM з кількох MotionModel для однієї осі (pan або tilt).

    models -- список MotionModel; switch_rates[i][j] -- інтенсивність
    переходу i -> j, 1/с (діагональ ігнорується); mu0 -- початкові ймовірності.
    """

    def __init__(self, models, switch_rates, r, mu0=None, p0=(1.0, 40.0 ** 2, 200.0 ** 2)):
        self.models = list(models)
        self.n = len(self.models)
        self.rates = np.asarray(switch_rates, float)
        self.r = float(r)
        self.mu0 = np.asarray(mu0 if mu0 is not None else [1.0 / self.n] * self.n, float)
        self.p0 = np.diag(p0)
        self.x = None  # список станів моделей
        self.P = None
        self.mu = self.mu0.copy()
        self.last_nis = 0.0  # нормована нев'язка останнього оновлення (комбінована)

    @property
    def ready(self):
        return self.x is not None

    def init(self, z, r=None, v=0.0):
        """Новий трек у куті z (°) зі швидкістю v (°/с; 0 -- невідома, дисперсія p0 та сама)."""
        p0 = self.p0.copy()
        p0[0, 0] = self.r if r is None else r
        self.x = [np.array([z, float(v), 0.0]) for _ in range(self.n)]
        self.P = [p0.copy() for _ in range(self.n)]
        self.mu = self.mu0.copy()

    def _pi(self, dt):
        """Матриця ймовірностей переходу на крок dt (перше наближення неперервного ланцюга Маркова)."""
        pi = np.zeros((self.n, self.n))
        for i in range(self.n):
            for j in range(self.n):
                if i != j:
                    pi[i, j] = 1.0 - math.exp(-self.rates[i, j] * dt)
            pi[i, i] = max(0.0, 1.0 - pi[i].sum())
        return pi

    def step(self, dt, z=None, r=None):
        """Крок на dt ≥ 0 с; z -- виміряний кут (None -- лише прогноз). Повертає комбінований x."""
        r = self.r if r is None else r
        dt = max(0.0, dt)
        pi = self._pi(dt)
        c = pi.T @ self.mu  # c_j = Σ_i π_ij μ_i
        c = np.maximum(c, 1e-12)
        w = (pi * self.mu[:, None]) / c[None, :]  # w[i, j] = μ_i|j
        xs, ps = [], []
        for j, model in enumerate(self.models):
            x0 = sum(w[i, j] * self.x[i] for i in range(self.n))
            p0 = sum(w[i, j] * (self.P[i] + np.outer(self.x[i] - x0, self.x[i] - x0)) for i in range(self.n))
            f, q = model.discretize(dt)
            xs.append(f @ x0)
            ps.append(f @ p0 @ f.T + q)
        if z is None:
            self.x, self.P, self.mu = xs, ps, c / c.sum()
            return self.estimate()
        lik = np.zeros(self.n)
        nis = 0.0
        for j in range(self.n):
            nu = z - xs[j][0]
            s = ps[j][0, 0] + r
            k = ps[j][:, 0] / s
            xs[j] = xs[j] + k * nu
            ps[j] = ps[j] - np.outer(k, ps[j][0, :])
            ps[j] = 0.5 * (ps[j] + ps[j].T)
            lik[j] = math.exp(-0.5 * min(nu * nu / s, 200.0)) / math.sqrt(2 * math.pi * s)
            nis += c[j] * nu * nu / s
        mu = c * lik
        tot = mu.sum()
        self.mu = mu / tot if tot > 1e-300 else c / c.sum()
        self.x, self.P = xs, ps
        self.last_nis = nis / c.sum()
        return self.estimate()

    def innovation(self, dt, z, r=None):
        """z − прогноз і відповідна СКВ на кроці dt -- для стробування (без зміни стану)."""
        r = self.r if r is None else r
        pi = self._pi(max(0.0, dt))
        c = pi.T @ self.mu
        x_pred = 0.0
        var = 0.0
        for j, model in enumerate(self.models):
            f, q = model.discretize(max(0.0, dt))
            xj = f @ self.x[j]
            x_pred += c[j] * xj[0]
            var += c[j] * ((f @ self.P[j] @ f.T + q)[0, 0])
        return z - x_pred, math.sqrt(var + r)

    def estimate(self):
        """Комбінований стан Σ μ_j x_j."""
        return sum(m * x for m, x in zip(self.mu, self.x))

    def predict(self, horizon):
        """Комбінований прогноз [φ, ω, a] на horizon секунд уперед (стан не змінюється)."""
        h = max(0.0, horizon)
        return sum(m * (model.transition(h) @ x) for m, model, x in zip(self.mu, self.models, self.x))

    def std(self):
        """СКВ кута комбінованої оцінки, °."""
        est = self.estimate()
        var = sum(m * (p[0, 0] + (x[0] - est[0]) ** 2) for m, p, x in zip(self.mu, self.P, self.x))
        return math.sqrt(max(var, 0.0))
