"""Динамічна затримка віртуальної камери: як змінюється «вік» кадру протягом прогону.

Справжня USB-камера віддає кадр із затримкою, що залежить від експозиції (світла) і драйвера:
за живими прогонами 130–240 мс (docs/REAL_CAMERA.md). Профіль задає затримку кожного кадру
L(t) у межах [lo, hi] навколо центру c (SimParams.latency_s):

  const  -- L = c (як до 03.12.2026);
  drift  -- повільна зміна експозиції: сума двох синусоїд з несумірними періодами
            (DRIFT_PERIODS_S), амплітуда -- до найближчої межі;
  steps  -- різкі зміни світла: рівень тримається STEP_HOLD_S, далі стрибок щонайменше
            на STEP_MIN_JUMP частки діапазону;
  real   -- усе разом: steps + 0.35·drift + тремтіння ±JITTER_S від кадру до кадру.

Затримка не росте швидше за MAX_RISE (с/с): інакше t_display = t_cap − L пішов би назад, і
кадр показав би минуле раніше за попередній (справжня камера в такому разі просто не віддає
кадрів). Тому стрибок угору -- лінійний підйом, униз -- миттєвий (кадр «перескакує» вперед).
Розклад детермінований (seed), однаковий у всіх прогонах -- методи порівнюються на одній
і тій самій зміні затримки. Час -- час сценарію (з першого кадру).
"""

import math

import numpy as np

PROFILES = ("const", "drift", "steps", "real")
PROFILE_NAMES = {"const": "стала", "drift": "повільний дрейф", "steps": "стрибки",
                 "real": "як у справжньої камери"}
DRIFT_PERIODS_S = (17.0, 41.0)  # періоди дрейфу, с (несумірні -- рух не повторюється)
DRIFT_WEIGHTS = (0.6, 0.4)
STEP_HOLD_S = (8.0, 15.0)  # скільки тримається рівень між стрибками, с
STEP_MIN_JUMP = 0.45  # мінімальний стрибок, частка діапазону hi − lo
MAX_RISE = 0.6  # найбільша швидкість росту затримки, с/с (t_display не йде назад)
JITTER_S = 0.012  # тремтіння від кадру до кадру (real), ±с
REAL_DRIFT_SHARE = 0.35  # частка амплітуди дрейфу в профілі real
HORIZON_S = 3600.0  # на скільки секунд наперед будується розклад стрибків


class LatencyProfile:
    """Затримка кадру L(t_scen, frame), с. at(...) викликається з SimCamera.read()."""

    def __init__(self, kind="const", center_s=0.05, lo_s=None, hi_s=None, seed=23):
        if kind not in PROFILES:
            raise ValueError(f"профіль затримки має бути одним з {PROFILES}")
        self.kind = kind
        self.center = float(center_s)
        self.lo = self.center if lo_s is None else float(lo_s)
        self.hi = self.center if hi_s is None else float(hi_s)
        if not self.lo <= self.center <= self.hi:
            raise ValueError(f"затримка {self.center:.3f} с поза межами {self.lo:.3f}–{self.hi:.3f} с")
        rng = np.random.default_rng(seed)
        self._phase = rng.uniform(0, 2 * math.pi, size=len(DRIFT_PERIODS_S))
        self._steps = self._step_schedule(rng)
        self._jitter = rng.uniform(-1.0, 1.0, size=200_000)  # на кадр (≈ 1.8 год при 30 кадр/с)
        self._last = None  # (t, L) -- для обмеження швидкості росту

    @property
    def dynamic(self):
        return self.kind != "const" and self.hi > self.lo

    def _drift(self, t):
        amp = min(self.center - self.lo, self.hi - self.center)
        s = sum(w * math.sin(2 * math.pi * t / p + ph)
                for w, p, ph in zip(DRIFT_WEIGHTS, DRIFT_PERIODS_S, self._phase))
        return self.center + amp * s

    def _step_schedule(self, rng):
        """[(час початку, рівень)]: перший рівень -- центр, далі стрибки по всьому діапазону."""
        out, t, level = [(0.0, self.center)], 0.0, self.center
        span = self.hi - self.lo
        while t < HORIZON_S and span > 0:
            t += rng.uniform(*STEP_HOLD_S)
            for _ in range(50):
                new = rng.uniform(self.lo, self.hi)
                if abs(new - level) >= STEP_MIN_JUMP * span:
                    break
            level = new
            out.append((t, level))
        return out

    def _step(self, t):
        times = [s[0] for s in self._steps]
        i = max(0, min(len(times) - 1, int(np.searchsorted(times, t, side="right")) - 1))
        return self._steps[i][1]

    def target(self, t, frame=0):
        """Затримка без обмеження швидкості росту (для графіків і перевірки)."""
        if not self.dynamic:
            return self.center
        if self.kind == "drift":
            val = self._drift(t)
        elif self.kind == "steps":
            val = self._step(t)
        else:  # real
            val = (self._step(t) + REAL_DRIFT_SHARE * (self._drift(t) - self.center)
                   + JITTER_S * self._jitter[frame % len(self._jitter)])
        return min(self.hi, max(self.lo, val))

    def at(self, t, frame=0):
        """Затримка кадру в момент сценарію t (кадр frame) з обмеженням росту MAX_RISE."""
        val = self.target(t, frame)
        if self._last is not None:
            t0, l0 = self._last
            if t > t0:
                val = min(val, l0 + MAX_RISE * (t - t0))
        self._last = (t, val)
        return val

    def reset(self):
        self._last = None
