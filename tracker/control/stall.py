"""Детектор зависання серво: команда змінюється або далеко, а виміряний кут стоїть.

Що трапилось (серія runs/test_20261202-160258, прогони 118–120). На старті прогону, коли
камера поверталась додому на tilt 180°, вал tilt зупинився на ~160° і простояв так ~85 с:
АЦП потенціометра ~155 відліків при командах від 15° до 180°, потім стрибок на 48° за 10 мс.
Регулятор і предиктор цього не знали: ціль «тікала» в кадрі, і команда tilt дійшла до межі 15°.
Захист від хибного зворотного зв'язку (PanTiltController._check_feedback) лише вимкнув би
зворотний зв'язок -- прогін записувався далі, і в метриках TA-IMM-FF з'явилось 17–40° похибки.

Критерій (на кожну вісь, кожен рядок A, тобто 100 Гц): |команда − виміряний кут| > gap_deg
безперервно довше window_s, і вал за це вікно майже не рухався: розмах p10–p90 виміряного кута
≤ motion_deg. Розмах -- за перцентилями, бо поодинокі глітчі потенціометра (1–5 відліків,
glitch.py) проходять навіть крізь коридор фільтра, коли команда далеко від вала. Звичайне
запізнення приводу (вал відстає, але їде) розмах дає великий -- це не зависання.
Кінець зависання -- похибка знову ≤ gap_deg або вал рушив (розмах > motion_deg).

Порогами 8° / 0.5 с / 2° у серії test_20261202-160258 (264 прогони) спрацьовує лише на 118–120.
Команда -- поле cmd з рядка A (кут, на який скетч зараз виставив серво, з плавним рухом скетча),
тож повільне паркування P (50 °/с) розбіжності не дає.
Онлайн -- SerialServoDriver (події servo_stall / servo_stall_end, лічильник stall_count);
офлайн -- analysis/validity.py проганяє той самий клас по servo.csv.
"""

import math
from collections import deque

from .. import config


class StallDetector:
    """Зависання однієї осі. update() повертає "start", "end" або None."""

    def __init__(self, axis="", gap_deg=None, window_s=None, motion_deg=None):
        self.axis = axis
        self.gap = config.STALL_GAP_DEG if gap_deg is None else float(gap_deg)
        self.window = config.STALL_WINDOW_S if window_s is None else float(window_s)
        self.motion = config.STALL_MOTION_DEG if motion_deg is None else float(motion_deg)
        self.stalled = False
        self.t_start = None  # початок зависання (момент, з якого розбіжність тримається)
        self.total_s = 0.0  # сумарна тривалість завершених зависань, с
        self.n_stalls = 0
        self.last = None  # (t_start, t_end, cmd, meas) останнього завершеного
        self._samples = deque()  # (t, виміряний кут) поки розбіжність > gap
        self._t_gap = None  # з якого моменту розбіжність > gap безперервно
        self._cmd = self._meas = None

    def reset(self):
        self.stalled = False
        self.t_start = self._t_gap = None
        self._samples.clear()

    def duration(self, t):
        """Сумарна тривалість зависань до моменту t, разом з поточним, с."""
        return self.total_s + (t - self.t_start if self.stalled and self.t_start is not None else 0.0)

    def _spread(self):
        vals = sorted(v for _, v in self._samples)
        n = len(vals)
        if n < 3:
            return 0.0
        return vals[int(0.9 * (n - 1))] - vals[int(0.1 * (n - 1))]

    def _finish(self, t):
        dur = t - self.t_start
        self.total_s += dur
        self.last = (self.t_start, t, self._cmd, self._meas)
        self.stalled = False
        self.t_start = None
        return "end"

    def update(self, t, cmd, meas):
        if cmd is None or meas is None:
            return None
        cmd, meas = float(cmd), float(meas)
        if math.isnan(cmd) or math.isnan(meas):
            return None
        self._cmd, self._meas = cmd, meas
        if abs(cmd - meas) <= self.gap:
            out = self._finish(t) if self.stalled else None
            self._t_gap = None
            self._samples.clear()
            return out
        if self._t_gap is None:
            self._t_gap = t
        self._samples.append((t, meas))
        while self._samples and t - self._samples[0][0] > self.window:
            self._samples.popleft()
        moving = self._spread() > self.motion
        if self.stalled:
            if moving:
                # Вал рушив: зависання скінчилося, далі -- звичайне запізнення.
                self._t_gap = t
                return self._finish(t)
            return None
        if moving:
            self._t_gap = self._samples[0][0]
            return None
        if t - self._t_gap >= self.window and t - self._samples[0][0] >= 0.8 * self.window:
            self.stalled = True
            self.n_stalls += 1
            self.t_start = self._t_gap
            return "start"
        return None


__all__ = ["StallDetector"]
