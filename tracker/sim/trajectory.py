"""Траєкторії цілі: функція часу -> (позиція xyz, visible, segment).

Осі світу -- tracker/sim/settings.py. Усі траєкторії задано відносно
установки через азимут (yaw, той самий знак, що й у камери), горизонтальну
відстань і висоту над землею, тому вони гарантовано лишаються перед
установкою: |yaw| ≤ 60°, ціль вище землі. При розумних параметрах
(відстань ≥ 3 м, висота ≤ 10 м) кути pan/tilt, потрібні для наведення,
лежать усередині config.PAN/TILT_MIN..MAX (перевіряє reachable_range()).

Параметри:
    distance -- середня горизонтальна відстань від установки, м;
    speed    -- середня лінійна швидкість цілі, м/с (C1 не використовує:
                там швидкість задано кутовою, ступенями 10, 20, … °/с);
    height   -- висота центру траєкторії над землею, м.

segment -- мітка фази сценарію (для журналу/аналізу):
    complex -> "complex", C1 -> ω у °/с (число), C2 -> "harmonic",
    C3 -> "leg<i>" (номер прямого відрізка), C4 -> "move"/"stop",
    C5 -> "visible"/"hidden".
"""

import math
from dataclasses import dataclass

import numpy as np

from . import settings


@dataclass(frozen=True)
class TrajSample:
    pos: tuple  # (x, y, z), м
    visible: bool
    segment: object


def polar(yaw_deg, dist, z):
    """Азимут (як yaw камери), горизонтальна відстань, висота -> (x, y, z)."""
    a = math.radians(yaw_deg)
    return (-dist * math.sin(a), dist * math.cos(a), z)


class Trajectory:
    """Базовий клас. sample(t, frame): t -- час сценарію, с; frame -- номер кадру."""

    name = "base"

    def sample(self, t, frame=0) -> TrajSample:
        raise NotImplementedError


class _TimeScaled(Trajectory):
    """Гладка крива shape(τ) з номінальним часом τ, масштабована до середньої швидкості."""

    def __init__(self, distance, speed, height, nominal_period=20.0):
        self.d, self.h = float(distance), float(height)
        taus = np.linspace(0.0, nominal_period, 4001)
        pts = np.array([self.shape(tau) for tau in taus])
        length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        self._k = max(float(speed), 1e-6) * nominal_period / length  # τ = k·t

    def shape(self, tau):
        raise NotImplementedError

    def pos(self, t):
        return self.shape(self._k * t)


class ComplexTrajectory(_TimeScaled):
    """Плавна 3D-«вісімка» Ліссажу: азимут sin(θ), висота sin(2θ), відстань sin(3θ)."""

    name = "complex"

    def shape(self, tau):
        th = 2 * math.pi * tau / 20.0
        yaw = 45.0 * math.sin(th)
        z = self.h + 1.2 * math.sin(2 * th)
        dist = self.d * (1.0 + 0.25 * math.sin(3 * th + 0.5))
        return polar(yaw, dist, z)

    def sample(self, t, frame=0):
        return TrajSample(self.pos(t), True, "complex")


class ArcStepsTrajectory(Trajectory):
    """C1: рух по дузі навколо установки (|yaw| ≤ 60°) з кутовою швидкістю,
    що росте ступенями 10, 20, … 90 °/с, кожна STAGE_S секунд; потім цикл
    повторюється. На краях дуги напрямок змінюється на протилежний."""

    name = "C1"
    STAGE_S = 6.0
    OMEGAS = tuple(range(10, 100, 10))
    AMPL_DEG = 60.0

    def __init__(self, distance, speed, height):
        self.d, self.h = float(distance), float(height)

    def _angle_path(self, t):
        cycle = self.STAGE_S * len(self.OMEGAS)
        per_cycle = sum(self.OMEGAS) * self.STAGE_S
        n, rem = divmod(t, cycle)
        k = min(int(rem // self.STAGE_S), len(self.OMEGAS) - 1)
        s = n * per_cycle + sum(self.OMEGAS[:k]) * self.STAGE_S + self.OMEGAS[k] * (rem - k * self.STAGE_S)
        return s, self.OMEGAS[k]

    def sample(self, t, frame=0):
        s, omega = self._angle_path(t)
        a = self.AMPL_DEG
        p = s % (4 * a)  # трикутна хвиля: 0 -> +A -> −A -> 0
        yaw = p if p < a else (2 * a - p if p < 3 * a else p - 4 * a)
        return TrajSample(polar(yaw, self.d, self.h), True, omega)


class HarmonicTrajectory(_TimeScaled):
    """C2: гармонічний рух по двох осях -- азимут і висота, різні частоти."""

    name = "C2"

    def shape(self, tau):
        yaw = 40.0 * math.sin(2 * math.pi * tau / 10.0)
        z = self.h + 1.2 * math.sin(2 * math.pi * tau / 6.5 + 0.7)
        return polar(yaw, self.d, z)

    def sample(self, t, frame=0):
        return TrajSample(self.pos(t), True, "harmonic")


class ZigZagTrajectory(Trajectory):
    """C3: рух із постійною швидкістю по ламаній -- різка зміна напрямку у вершинах."""

    name = "C3"
    # (азимут °, зсув висоти м, множник відстані)
    WAYPOINTS = [(0, 0.0, 1.0), (35, 1.0, 1.0), (-25, 1.5, 0.9), (40, -0.8, 1.1),
                 (-45, 0.2, 1.0), (10, 1.8, 0.95), (-15, -1.0, 1.05)]

    def __init__(self, distance, speed, height):
        self.speed = max(float(speed), 1e-6)
        pts = [np.array(polar(a, distance * k, height + dz)) for a, dz, k in self.WAYPOINTS]
        self.pts = pts + [pts[0]]
        self.lengths = [float(np.linalg.norm(b - a)) for a, b in zip(self.pts[:-1], self.pts[1:])]
        self.total = sum(self.lengths)

    def sample(self, t, frame=0):
        s = (self.speed * t) % self.total
        for i, length in enumerate(self.lengths):
            if s <= length or i == len(self.lengths) - 1:
                k = min(s / length, 1.0) if length > 0 else 0.0
                p = self.pts[i] + k * (self.pts[i + 1] - self.pts[i])
                return TrajSample(tuple(p), True, f"leg{i}")
            s -= length


class StopGoTrajectory(ComplexTrajectory):
    """C4: та сама «вісімка», але з зупинками: MOVE_S рух, STOP_S стоїть."""

    name = "C4"
    MOVE_S = 3.0
    STOP_S = 2.0

    def sample(self, t, frame=0):
        period = self.MOVE_S + self.STOP_S
        n, rem = divmod(t, period)
        moving = rem < self.MOVE_S
        moved = n * self.MOVE_S + min(rem, self.MOVE_S)
        return TrajSample(self.pos(moved), True, "move" if moving else "stop")


class BlinkTrajectory(ComplexTrajectory):
    """C5: «вісімка» з періодичним зникненням цілі на 3–10 кадрів.

    Розклад зникнень залежить від номера кадру (детермінований, seed),
    між зникненнями -- 20–45 кадрів.
    """

    name = "C5"

    def __init__(self, distance, speed, height, seed=1):
        super().__init__(distance, speed, height)
        self._rng = np.random.default_rng(seed)
        self._gaps = []  # (перший кадр, останній кадр) зникнення
        self._next = int(self._rng.integers(20, 46))

    def hidden(self, frame):
        while self._next <= frame:
            length = int(self._rng.integers(3, 11))
            self._gaps.append((self._next, self._next + length - 1))
            self._next += length + int(self._rng.integers(20, 46))
        for a, b in reversed(self._gaps):
            if a <= frame <= b:
                return True
            if b < frame:
                break
        return False

    def sample(self, t, frame=0):
        vis = not self.hidden(frame)
        return TrajSample(self.pos(t), vis, "visible" if vis else "hidden")


_CLASSES = {"complex": ComplexTrajectory, "C1": ArcStepsTrajectory, "C2": HarmonicTrajectory,
            "C3": ZigZagTrajectory, "C4": StopGoTrajectory, "C5": BlinkTrajectory}


def make_trajectory(name, distance=settings.DEFAULT_DISTANCE_M, speed=settings.DEFAULT_SPEED_M_S,
                    height=settings.DEFAULT_HEIGHT_M):
    if name not in _CLASSES:
        raise ValueError(f"Невідомий сценарій {name!r}; доступні: {', '.join(settings.SCENARIOS)}")
    return _CLASSES[name](distance, speed, height)


def reference_angles(pos):
    """Кути серво (pan, tilt), при яких ціль у pos точно в центрі кадру."""
    px, py, pz = settings.pivot_position()
    yaw, pitch = settings.direction_to_yaw_pitch(pos[0] - px, pos[1] - py, pos[2] - pz)
    return settings.map_camera_to_servo(yaw, pitch)


def reachable_range(traj, duration=60.0, step=0.05):
    """Діапазон (pan_min, pan_max, tilt_min, tilt_max), потрібний траєкторії."""
    angles = np.array([reference_angles(traj.sample(t, int(t * 30)).pos)
                       for t in np.arange(0.0, duration, step)])
    return angles[:, 0].min(), angles[:, 0].max(), angles[:, 1].min(), angles[:, 1].max()
