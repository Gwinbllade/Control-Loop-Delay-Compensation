"""Фільтр глітчів потенціометрів серво: «фізичний коридор» для виміряного кута.

Що відбувається (видно в servo.csv живих прогонів, 29.11.2026). У момент, коли
серво MG995 рушає, пусковий струм двигуна піднімає «землю» всередині серво, і
напруга на повзунку потенціометра стрибає -- показ іде ПРОТИ руху на 10–30° і за
30–50 мс повертається (напр. команда 46 -> 50 -> 52°, виміряно 41 -> 28 -> 10.7 -> 38°).
Для регулятора зі зворотним зв'язком це «камера поїхала не туди» -- він штовхає
ще сильніше, і камера проскакує й розгойдується (додатний зворотний зв'язок).
Глітчі є майже в кожному живому прогоні (20–170 на прогін, переважно pan).

Фільтр. Справжній кут вала не може:
  * відійти від останнього прийнятого виміру ДАЛІ від команди, ніж на шум: він лежить
    між ним і командою (± cmd_tol на статичну похибку калібрування, перерегулювання) --
    коридор [min(θ_b, cmd − tol), max(θ_b, cmd + tol)] ± (noise + drift·час від θ_b);
  * змінитися швидше за max_speed (MG995 без навантаження ≈ 350–400 °/с).
Вимір за межами коридору обрізається до його краю. Коридор прив'язаний до
останнього ПРИЙНЯТОГО виміру (а не до обрізаної оцінки), тому під час глітча
межа не «повзе» за ним; допуск росте лише повільно (drift, °/с), щоб фільтр не
застряг, якщо вал справді зрушили не туди (рукою). Статичний зсув калібрування
проходить без змін. Перевірка на 22 живих прогонах: кадрів, де кут людини
φ = θ + α стрибає > 5° (α -- з кадру, без глітчів), 4.8 % -> 4.0 %, p99 стрибка 18 -> 16°;
решту стрибків φ дає сама рамка детектора.
Команда -- поле cmd з рядка A (кут, на який скетч зараз виставив серво);
для старого формату рядка A без команди лишається лише обмеження швидкості.
"""

import math

from .. import config


class AngleGate:
    """Фізичний коридор для однієї осі."""

    def __init__(self, cmd_tol=None, noise=None, max_speed=None, drift=None):
        self.cmd_tol = config.GLITCH_CMD_TOL_DEG if cmd_tol is None else cmd_tol
        self.noise = config.GLITCH_NOISE_DEG if noise is None else noise
        self.max_speed = config.GLITCH_MAX_SPEED_DEG_S if max_speed is None else max_speed
        self.drift = config.GLITCH_DRIFT_DEG_S if drift is None else drift
        self.value = None
        self._t = None
        self._base = None  # останній прийнятий (не обрізаний) вимір
        self._t_base = None
        self.clipped = 0  # скільки вимірів обрізано (діагностика)

    def reset(self):
        self.value = self._t = self._base = self._t_base = None

    def update(self, measured, cmd, t):
        """Новий вимір (°), команда (° або None), час (с) -> відфільтрований кут."""
        if measured is None or (isinstance(measured, float) and math.isnan(measured)):
            return self.value
        measured = float(measured)
        if self.value is None or t - self._t > config.FEEDBACK_TIMEOUT_S:
            # Перший вимір або довга перерва -- довіряємо як є.
            self.value = self._base = measured
            self._t = self._t_base = t
            return self.value
        base, prev = self._base, self.value
        slack = self.noise + self.drift * (t - self._t_base)
        lo, hi = -math.inf, math.inf
        if cmd is not None:
            lo = min(base, cmd - self.cmd_tol) - slack
            hi = max(base, cmd + self.cmd_tol) + slack
        step = self.max_speed * max(t - self._t, 0.0) + self.noise
        lo, hi = max(lo, prev - step), min(hi, prev + step)
        value = min(max(measured, lo), hi)
        if value != measured:
            self.clipped += 1
        else:
            self._base, self._t_base = value, t
        self.value, self._t = value, t
        return value
