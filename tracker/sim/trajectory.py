"""Траєкторії цілі: функція часу -> (позиція xyz, visible, segment).

Осі світу -- tracker/sim/settings.py. Траєкторії C2–C5 задано відносно
установки через азимут (yaw, той самий знак, що й у камери), горизонтальну
відстань і висоту над землею, тому вони лишаються перед установкою:
|yaw| ≤ 60°, ціль вище землі. При розумних параметрах (відстань ≥ 3 м,
висота ≤ 10 м) кути pan/tilt, потрібні для наведення, лежать усередині
config.PAN/TILT_MIN..MAX (перевіряє reachable_range()).

Параметри:
    distance  -- середня горизонтальна відстань від установки, м;
    speed     -- середня лінійна швидкість цілі, м/с (C1 не використовує:
                 там швидкість задано кутовою, ступенями 10, 20, … °/с);
    height    -- висота центру траєкторії над землею, м;
    speed_var -- зміна швидкості в процесі руху, 0..1 (SpeedProfile): ціль
                 розганяється і гальмує, швидкість гуляє в межах
                 speed·(1 ± speed_var); 0 -- рух без зміни темпу. C1 не використовує.

segment -- мітка фази сценарію (для журналу/аналізу):
    complex -> "front"/"zenith"/"back" (ціль спереду, біля зеніту, позаду),
    C1 -> ω у °/с (число), C2 -> "harmonic", C3 -> "leg<i>" (номер прямого
    відрізка), C4 -> "move"/"stop", C5 -> "visible"/"hidden",
    sweep/overhead/dome -> назва, random -> "wp<i>".

Траєкторії complex, sweep, overhead, dome, random задано прямо в кутах серво
(_ServoSpace) і проходять майже весь допустимий діапазон: pan 5–175°,
tilt 20–178° -- спереду, через зеніт і позаду установки. height вони не
використовують (висоту задає tilt).
"""

import math
from dataclasses import dataclass

import numpy as np

from .. import config
from . import settings

MAX_SPEED_VAR = 1.0  # найбільша зміна швидкості: 1 -- від зупинки до подвійної швидкості


@dataclass(frozen=True)
class TrajSample:
    pos: tuple  # (x, y, z), м
    visible: bool
    segment: object


def polar(yaw_deg, dist, z):
    """Азимут (як yaw камери), горизонтальна відстань, висота -> (x, y, z)."""
    a = math.radians(yaw_deg)
    return (-dist * math.sin(a), dist * math.cos(a), z)


class SpeedProfile:
    """Зміна швидкості цілі в процесі руху: множник f(t) і «номінальний час» s(t) = ∫ f dt від 0 до t.

    Через кожні STEP_S (випадково 1.5–4 с) ціль обирає новий множник швидкості
    з [1 − var, 1 + var] і плавно (косинусом) переходить до нього: розгін,
    гальмування, ділянки майже сталої швидкості. Середній множник ≈ 1, тож середня
    швидкість та сама, що й без зміни. Траєкторія береться в момент s(t) замість t:
    форма шляху не змінюється, змінюється лише темп руху по ньому.
    Розклад детермінований (SEED) -- однаковий у всіх прогонах з тим самим var,
    тож предиктори порівнюються на одному й тому самому русі.
    """

    SEED = 11
    STEP_S = (1.5, 4.0)

    def __init__(self, var=0.0, seed=SEED):
        self.var = min(max(float(var), 0.0), MAX_SPEED_VAR)
        self._rng = np.random.default_rng(seed)
        self._t = [0.0]  # моменти вузлів, с
        self._f = [1.0]  # множник у вузлі (старт -- номінальна швидкість)
        self._s = [0.0]  # s(t) у вузлі

    def _extend(self, t):
        while self._t[-1] <= t:
            dt = float(self._rng.uniform(*self.STEP_S))
            f = 1.0 + self.var * float(self._rng.uniform(-1.0, 1.0))
            self._s.append(self._s[-1] + dt * (self._f[-1] + f) / 2)
            self._t.append(self._t[-1] + dt)
            self._f.append(f)

    def _segment(self, t):
        self._extend(t)
        i = int(np.searchsorted(self._t, t, side="right")) - 1
        dt = self._t[i + 1] - self._t[i]
        return i, dt, (t - self._t[i]) / dt

    def factor(self, t):
        """Множник швидкості в момент t (1 -- номінальна)."""
        if self.var == 0.0 or t <= 0.0:
            return 1.0
        i, _, u = self._segment(t)
        f0, f1 = self._f[i], self._f[i + 1]
        return f0 + (f1 - f0) * (1.0 - math.cos(math.pi * u)) / 2

    def warp(self, t):
        """Номінальний час s(t) -- інтеграл множника від 0 до t, с (без зміни швидкості -- t)."""
        if self.var == 0.0 or t <= 0.0:
            return t
        i, dt, u = self._segment(t)
        f0, f1 = self._f[i], self._f[i + 1]
        return self._s[i] + dt * (f0 * u + (f1 - f0) * (u - math.sin(math.pi * u) / math.pi) / 2)


class Trajectory:
    """Базовий клас. sample(t, frame): t -- час сценарію, с; frame -- номер кадру."""

    name = "base"

    def sample(self, t, frame=0) -> TrajSample:
        raise NotImplementedError


class _TimeScaled(Trajectory):
    """Гладка крива shape(τ) з номінальним часом τ, масштабована до середньої швидкості.

    τ = k·s(t), де s(t) -- час з урахуванням зміни швидкості (SpeedProfile).
    """

    SAMPLES = 4001  # точок для оцінки довжини кривої на [0, nominal_period]

    def __init__(self, distance, speed, height, nominal_period=20.0, speed_var=0.0):
        self.d, self.h = float(distance), float(height)
        self.speed_profile = SpeedProfile(speed_var)
        taus = np.linspace(0.0, nominal_period, self.SAMPLES)
        pts = np.array([self.shape(tau) for tau in taus])
        length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        self._k = max(float(speed), 1e-6) * nominal_period / length  # τ = k·s(t)

    def shape(self, tau):
        raise NotImplementedError

    def tau(self, t):
        return self._k * self.speed_profile.warp(t)

    def pos(self, t):
        return self.shape(self.tau(t))


class FigureEightTrajectory(_TimeScaled):
    """Плавна 3D-«вісімка» Ліссажу перед установкою: азимут sin(θ), висота sin(2θ),
    відстань sin(3θ). Основа C4 і C5 (окремим сценарієм не реєструється)."""

    name = "eight"

    def shape(self, tau):
        th = 2 * math.pi * tau / 20.0
        yaw = 45.0 * math.sin(th)
        z = self.h + 1.2 * math.sin(2 * th)
        dist = self.d * (1.0 + 0.25 * math.sin(3 * th + 0.5))
        return polar(yaw, dist, z)

    def sample(self, t, frame=0):
        return TrajSample(self.pos(t), True, "eight")


class ArcStepsTrajectory(Trajectory):
    """C1: рух по дузі навколо установки (|yaw| ≤ 60°) з кутовою швидкістю,
    що росте ступенями 10, 20, … 90 °/с, кожна STAGE_S секунд; потім цикл
    повторюється. На краях дуги напрямок змінюється на протилежний."""

    name = "C1"
    STAGE_S = 6.0
    OMEGAS = tuple(range(10, 100, 10))
    AMPL_DEG = 60.0

    def __init__(self, distance, speed, height, speed_var=0.0):
        self.d, self.h = float(distance), float(height)  # speed і speed_var не використовує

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

    def __init__(self, distance, speed, height, speed_var=0.0):
        self.speed = max(float(speed), 1e-6)
        self.speed_profile = SpeedProfile(speed_var)
        pts = [np.array(polar(a, distance * k, height + dz)) for a, dz, k in self.WAYPOINTS]
        self.pts = pts + [pts[0]]
        self.lengths = [float(np.linalg.norm(b - a)) for a, b in zip(self.pts[:-1], self.pts[1:])]
        self.total = sum(self.lengths)

    def sample(self, t, frame=0):
        s = (self.speed * self.speed_profile.warp(t)) % self.total
        for i, length in enumerate(self.lengths):
            if s <= length or i == len(self.lengths) - 1:
                k = min(s / length, 1.0) if length > 0 else 0.0
                p = self.pts[i] + k * (self.pts[i + 1] - self.pts[i])
                return TrajSample(tuple(p), True, f"leg{i}")
            s -= length


class StopGoTrajectory(FigureEightTrajectory):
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


class BlinkTrajectory(FigureEightTrajectory):
    """C5: «вісімка» з періодичним зникненням цілі на 3–10 кадрів.

    Розклад зникнень залежить від номера кадру (детермінований, seed),
    між зникненнями -- 20–45 кадрів.
    """

    name = "C5"

    def __init__(self, distance, speed, height, speed_var=0.0, seed=1):
        super().__init__(distance, speed, height, speed_var=speed_var)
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


# ---------------------------------------------------------------- траєкторії на весь діапазон кутів
def servo_point(pan, tilt, dist):
    """Точка на відстані dist від центру обертання в напрямку, куди дивиться камера
    з кутами серво (pan, tilt). tilt < 90° -- за зенітом, позаду установки."""
    yaw, pitch = settings.map_servo_to_camera(pan, tilt)
    a, b = math.radians(yaw), math.radians(pitch)
    px, py, pz = settings.pivot_position()
    return (px - dist * math.sin(a) * math.cos(b), py + dist * math.cos(a) * math.cos(b),
            pz + dist * math.sin(b))


# Робочий діапазон нових траєкторій -- майже всі допустимі кути серво
# (config.PAN/TILT_MIN..MAX) із запасом, щоб ціль не впиралась у межу.
FULL_PAN = (5.0, 175.0)
FULL_TILT = (20.0, 178.0)


def _span(lo_hi, s):
    """s у [−1, 1] -> значення в діапазоні lo_hi."""
    lo, hi = lo_hi
    return (lo + hi) / 2 + (hi - lo) / 2 * s


class _ServoSpace(_TimeScaled):
    """Траєкторія, задана в кутах серво: angles(τ) -> (pan, tilt, множник відстані).

    Так вона гарантовано лишається в досяжних кутах. speed -- середня лінійна
    швидкість цілі в просторі, м/с (кутова залежить від відстані).
    """

    def angles(self, tau):
        raise NotImplementedError

    def shape(self, tau):
        pan, tilt, k = self.angles(tau)
        return servo_point(pan, tilt, self.d * k)

    def sample(self, t, frame=0):
        return TrajSample(self.pos(t), True, self.name)


class SweepTrajectory(_ServoSpace):
    """Горизонтальний проліт: pan від краю до краю (5–175°), низько над горизонтом,
    з повільним коливанням висоти."""

    name = "sweep"

    def angles(self, tau):
        pan = _span(FULL_PAN, math.sin(2 * math.pi * tau / 20.0))
        tilt = _span((150.0, 178.0), math.sin(2 * math.pi * tau / 7.0))
        return pan, tilt, 1.0 + 0.1 * math.sin(2 * math.pi * tau / 11.0)


class OverheadTrajectory(_ServoSpace):
    """Вертикальний проліт через зеніт: tilt від горизонту спереду (178°) через
    зеніт (90°) назад (20°) і знову вперед; pan трохи гуляє навколо 90°."""

    name = "overhead"

    def angles(self, tau):
        tilt = _span(FULL_TILT, math.cos(2 * math.pi * tau / 20.0))
        pan = 90.0 + 30.0 * math.sin(2 * math.pi * tau / 13.0)
        return pan, tilt, 1.0


class DomeTrajectory(_ServoSpace):
    """Обліт усього «купола»: pan і tilt -- Ліссажу з різними періодами,
    за кілька циклів ціль проходить усі допустимі кути (спереду, згори, позаду)."""

    name = "dome"

    def angles(self, tau):
        pan = _span(FULL_PAN, math.sin(2 * math.pi * tau / 23.0))
        # Фаза 1.12: на старті tilt ≈ 170° -- ціль біля домашньої позиції (90, 180), у кадрі.
        tilt = _span(FULL_TILT, math.sin(2 * math.pi * tau / 9.0 + 1.12))
        return pan, tilt, 1.0 + 0.15 * math.sin(2 * math.pi * tau / 17.0)


class RandomTrajectory(_ServoSpace):
    """Випадкові точки по всьому діапазону кутів (seed), рух між ними по прямих
    у кутах серво: різкі зміни напрямку в будь-якій частині поля."""

    name = "random"
    N_POINTS = 14
    SEED = 7

    def __init__(self, distance, speed, height, speed_var=0.0):
        rng = np.random.default_rng(self.SEED)
        pts = [(90.0, 170.0, 1.0)]
        for _ in range(self.N_POINTS - 1):
            pts.append((rng.uniform(*FULL_PAN), rng.uniform(*FULL_TILT), rng.uniform(0.8, 1.2)))
        self.pts = pts + [pts[0]]
        self.period = 4.0 * self.N_POINTS
        super().__init__(distance, speed, height, nominal_period=self.period, speed_var=speed_var)

    def _index(self, tau):
        x = (tau % self.period) / self.period * self.N_POINTS
        i = min(int(x), self.N_POINTS - 1)
        return i, x - i

    def angles(self, tau):
        i, f = self._index(tau)
        a, b = self.pts[i], self.pts[i + 1]
        return tuple(a[j] + f * (b[j] - a[j]) for j in range(3))

    def sample(self, t, frame=0):
        i, _ = self._index(self.tau(t))
        return TrajSample(self.pos(t), True, f"wp{i}")


class ComplexTrajectory(_ServoSpace):
    """Складна 3D-траєкторія по всій сфері, яку бачить камера: спереду від горизонту
    до зеніту, через зеніт позаду установки, з краю до краю по pan.

    Кожна вісь -- коливання на весь діапазон (FULL_PAN, FULL_TILT) з частотною
    модуляцією: фаза θ(τ) = ωτ + a·sin(Ωτ) росте нерівномірно, тож розмахи мають
    різну тривалість, а періоди pan (19), tilt (31) і модуляцій (47, 37) несумірні --
    шлях не повторюється і з часом щільно покриває всю досяжну сферу. Поверх --
    петлі-маневри радіусом LOOP_DEG (період 3.7), що то з'являються, то зникають
    (обвідна sin² з періодом 23), і зміна відстані ±30 % (ближче-далі).
    Старт -- біля домашньої позиції симуляції (pan 90°, tilt ≈ 170°).
    """

    name = "complex"
    LOOP_DEG = 7.0
    NOMINAL_S = 120.0  # вікно оцінки довжини (шлях неперіодичний)
    SAMPLES = 12001
    # Діапазон кутів серво разом із петлями (база -- вужча на LOOP_DEG з кожного боку).
    PAN_RANGE = FULL_PAN
    TILT_RANGE = FULL_TILT

    def __init__(self, distance, speed, height, speed_var=0.0):
        super().__init__(distance, speed, height, nominal_period=self.NOMINAL_S, speed_var=speed_var)

    def _base(self, tau):
        w = 2 * math.pi
        th_p = w * tau / 19.0 + 0.8 * (math.sin(w * tau / 47.0 + 0.3) - math.sin(0.3))
        # 1.3 рад: на старті tilt ≈ 168° і росте -- ціль спереду, у кадрі домашньої позиції.
        th_t = 1.3 + w * tau / 31.0 + 0.7 * math.sin(w * tau / 37.0)
        loop = self.LOOP_DEG
        pan = _span((self.PAN_RANGE[0] + loop, self.PAN_RANGE[1] - loop), math.sin(th_p))
        tilt = _span((self.TILT_RANGE[0] + loop, self.TILT_RANGE[1] - loop), math.sin(th_t))
        return pan, tilt

    def angles(self, tau):
        pan, tilt = self._base(tau)
        w = 2 * math.pi
        env = math.sin(math.pi * tau / 23.0) ** 2
        lp = w * tau / 3.7
        pan += self.LOOP_DEG * env * math.sin(lp)
        tilt += self.LOOP_DEG * env * math.cos(lp)
        k = 1.0 + 0.3 * math.sin(w * tau / 13.3 + 0.5) + 0.05 * math.sin(w * tau / 2.9)
        return pan, tilt, k

    def sample(self, t, frame=0):
        tau = self.tau(t)
        tilt = self._base(tau)[1]
        seg = "front" if tilt >= 110.0 else ("zenith" if tilt > 70.0 else "back")
        return TrajSample(self.shape(tau), True, seg)


class ComplexFrontTrajectory(ComplexTrajectory):
    """Та сама складна траєкторія (частотна модуляція, петлі, зміна відстані, зміна
    швидкості), але лише в передній півсфері: без зеніту і без ділянки позаду.

    pan -- на весь FULL_PAN (±85° від напрямку вперед), tilt -- від TILT_RANGE[0] = 110°
    (70° над горизонтом) до 178° (2° над горизонтом) разом із петлями. Нижня межа --
    межа ділянки «front» у complex; при 70° над горизонтом поправка регулятора
    pan_scale = 1/cos 70° ≈ 2.9 ще не впирається в PAN_TILT_COS_MIN (0.25 ≈ 75.5°), а
    φ_ref -- завжди пара кутів «спереду». Нижче горизонту ціль не опускається
    (TILT_MAX = 180°). Середня лінійна швидкість -- та сама `speed`: шлях у кутах
    коротший, тож τ іде швидше (_TimeScaled масштабує за довжиною дуги).
    Старт -- pan 90°, tilt ≈ 170° (10° над горизонтом), у кадрі домашньої позиції.
    """

    name = "complex_front"
    TILT_RANGE = (110.0, FULL_TILT[1])

    def sample(self, t, frame=0):
        return TrajSample(self.pos(t), True, "front")


_CLASSES = {"complex": ComplexTrajectory, "complex_front": ComplexFrontTrajectory, "C1": ArcStepsTrajectory,
            "C2": HarmonicTrajectory,
            "C3": ZigZagTrajectory, "C4": StopGoTrajectory, "C5": BlinkTrajectory,
            "sweep": SweepTrajectory, "overhead": OverheadTrajectory, "dome": DomeTrajectory,
            "random": RandomTrajectory}


def make_trajectory(name, distance=settings.DEFAULT_DISTANCE_M, speed=settings.DEFAULT_SPEED_M_S,
                    height=settings.DEFAULT_HEIGHT_M, speed_var=0.0):
    """Траєкторія сценарію name; speed_var -- зміна швидкості в процесі руху (SpeedProfile), 0..1."""
    if name not in _CLASSES:
        raise ValueError(f"Невідомий сценарій {name!r}; доступні: {', '.join(settings.SCENARIOS)}")
    return _CLASSES[name](distance, speed, height, speed_var=speed_var)


def _limits_excess(pan, tilt):
    """На скільки градусів (pan, tilt) виходять за config.PAN/TILT_MIN..MAX (0 -- в межах)."""
    return (max(0.0, config.PAN_MIN - pan, pan - config.PAN_MAX)
            + max(0.0, config.TILT_MIN - tilt, tilt - config.TILT_MAX))


def reference_angles(pos):
    """Кути серво (pan, tilt), при яких ціль у pos точно в центрі кадру.

    Той самий напрям дають дві пари кутів: «спереду» (yaw, pitch ≤ 90°) і
    «через зеніт» (yaw + 180°, 180° − pitch) -- камера дивиться назад догори
    ногами. Обирається пара в межах серво (для цілі позаду досяжна лише
    друга); якщо в межах обидві або жодна -- та, що менше за них виходить.
    """
    px, py, pz = settings.pivot_position()
    yaw, pitch = settings.direction_to_yaw_pitch(pos[0] - px, pos[1] - py, pos[2] - pz)
    front = settings.map_camera_to_servo(yaw, pitch)
    yaw_b = (yaw + 360.0) % 360.0 - 180.0  # yaw + 180°, у діапазоні [−180, 180)
    back = settings.map_camera_to_servo(yaw_b, 180.0 - pitch)
    return min((front, back), key=lambda a: _limits_excess(*a))


def reachable_range(traj, duration=60.0, step=0.05):
    """Діапазон (pan_min, pan_max, tilt_min, tilt_max), потрібний траєкторії."""
    angles = np.array([reference_angles(traj.sample(t, int(t * 30)).pos)
                       for t in np.arange(0.0, duration, step)])
    return angles[:, 0].min(), angles[:, 0].max(), angles[:, 1].min(), angles[:, 1].max()
