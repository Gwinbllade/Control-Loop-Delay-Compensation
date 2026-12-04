"""IMM filter (Interacting Multiple Model; Blom, Bar-Shalom, 1988) for one angle.

All models share the state x = [φ, ω, a] (kinematics.py), so mixing
is ordinary weighting of states and covariances. Only the angle is measured: z = φ + v,
v ~ N(0, R).

Cycle of one step (frame) with interval T:
  1. transition probabilities π_ij(T) = Pr{model j after the step | model i}
     from the transition rates (1/s) -- independent of the frame rate;
  2. mixing: c_j = Σ_i π_ij μ_i,  μ_i|j = π_ij μ_i / c_j,
     x0_j = Σ_i μ_i|j x_i,  P0_j = Σ_i μ_i|j [P_i + (x_i − x0_j)(x_i − x0_j)ᵀ];
  3. prediction of each model over T and update with the measurement;
  4. μ_j ∝ c_j · N(ν_j; 0, S_j)  (likelihood of the innovation).
Without a measurement (missed detection) -- only steps 1–3 without the update, μ_j = c_j.

Combined prediction over horizon H (without new measurements):
  x̂(t+H) = Σ_j μ_j F_j(H) x_j  -- each model extrapolates in its own way
  (CV -- linearly, Singer -- with decaying acceleration).
"""

import math

import numpy as np

H_ROW = np.array([[1.0, 0.0, 0.0]])


class AxisImm:
    """IMM of several MotionModels for one axis (pan or tilt).

    models -- list of MotionModel; switch_rates[i][j] -- rate of
    transition i -> j, 1/s (the diagonal is ignored); mu0 -- initial probabilities.
    """

    def __init__(self, models, switch_rates, r, mu0=None, p0=(1.0, 40.0 ** 2, 200.0 ** 2)):
        self.models = list(models)
        self.n = len(self.models)
        self.rates = np.asarray(switch_rates, float)
        self.r = float(r)
        self.mu0 = np.asarray(mu0 if mu0 is not None else [1.0 / self.n] * self.n, float)
        self.p0 = np.diag(p0)
        self.x = None  # list of model states
        self.P = None
        self.mu = self.mu0.copy()
        self.last_nis = 0.0  # normalized innovation of the last update (combined)

    @property
    def ready(self):
        return self.x is not None

    def init(self, z, r=None, v=0.0):
        """New track at angle z (°) with velocity v (°/s; 0 -- unknown, variance p0 is the same)."""
        p0 = self.p0.copy()
        p0[0, 0] = self.r if r is None else r
        self.x = [np.array([z, float(v), 0.0]) for _ in range(self.n)]
        self.P = [p0.copy() for _ in range(self.n)]
        self.mu = self.mu0.copy()

    def _pi(self, dt):
        """Transition probability matrix for a step dt (first-order approximation of a continuous Markov chain)."""
        pi = np.zeros((self.n, self.n))
        for i in range(self.n):
            for j in range(self.n):
                if i != j:
                    pi[i, j] = 1.0 - math.exp(-self.rates[i, j] * dt)
            pi[i, i] = max(0.0, 1.0 - pi[i].sum())
        return pi

    def step(self, dt, z=None, r=None):
        """Step by dt ≥ 0 s; z -- measured angle (None -- prediction only). Returns the combined x."""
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
        """z − prediction and the corresponding std at step dt -- for gating (without changing the state)."""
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
        """Combined state Σ μ_j x_j."""
        return sum(m * x for m, x in zip(self.mu, self.x))

    def predict(self, horizon):
        """Combined prediction [φ, ω, a] horizon seconds ahead (the state does not change)."""
        h = max(0.0, horizon)
        return sum(m * (model.transition(h) @ x) for m, model, x in zip(self.mu, self.models, self.x))

    def std(self):
        """Std of the angle of the combined estimate, °."""
        est = self.estimate()
        var = sum(m * (p[0, 0] + (x[0] - est[0]) ** 2) for m, p, x in zip(self.mu, self.P, self.x))
        return math.sqrt(max(var, 0.0))
