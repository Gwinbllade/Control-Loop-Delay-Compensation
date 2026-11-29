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
    C5 -> "visible"/"hidden", sweep/overhead/dome -> назва, random -> "wp<i>".
    Відволікачі (DistractorTrajectory, --distractors, --distractor-seed) -> "distractor".

Траєкторії sweep, overhead, dome, random задано прямо в кутах серво
(_ServoSpace) і проходять майже весь допустимий діапазон: pan 5–175°,
tilt 20–178° -- спереду, через зеніт і позаду установки. height вони не
використовують (висоту задає tilt).
"""

import math
from dataclasses import dataclass

import numpy as np

from .. import config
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

    def __init__(self, distance, speed, height):
        rng = np.random.default_rng(self.SEED)
        pts = [(90.0, 170.0, 1.0)]
        for _ in range(self.N_POINTS - 1):
            pts.append((rng.uniform(*FULL_PAN), rng.uniform(*FULL_TILT), rng.uniform(0.8, 1.2)))
        self.pts = pts + [pts[0]]
        self.period = 4.0 * self.N_POINTS
        super().__init__(distance, speed, height, nominal_period=self.period)

    def _index(self, tau):
        x = (tau % self.period) / self.period * self.N_POINTS
        i = min(int(x), self.N_POINTS - 1)
        return i, x - i

    def angles(self, tau):
        i, f = self._index(tau)
        a, b = self.pts[i], self.pts[i + 1]
        return tuple(a[j] + f * (b[j] - a[j]) for j in range(3))

    def sample(self, t, frame=0):
        i, _ = self._index(self._k * t)
        return TrajSample(self.pos(t), True, f"wp{i}")


_CLASSES = {"complex": ComplexTrajectory, "C1": ArcStepsTrajectory, "C2": HarmonicTrajectory,
            "C3": ZigZagTrajectory, "C4": StopGoTrajectory, "C5": BlinkTrajectory,
            "sweep": SweepTrajectory, "overhead": OverheadTrajectory, "dome": DomeTrajectory,
            "random": RandomTrajectory}


def make_trajectory(name, distance=settings.DEFAULT_DISTANCE_M, speed=settings.DEFAULT_SPEED_M_S,
                    height=settings.DEFAULT_HEIGHT_M):
    if name not in _CLASSES:
        raise ValueError(f"Невідомий сценарій {name!r}; доступні: {', '.join(settings.SCENARIOS)}")
    return _CLASSES[name](distance, speed, height)


# ---------------------------------------------------------------- відволікачі
@dataclass(frozen=True)
class DistractorSpec:
    """Як із траєкторії основної цілі (або іншого сценарію) отримати траєкторію відволікача.

    mirror  -- дзеркально відносно площини x = 0 (азимут −yaw): відволікач
               рухається назустріч цілі й перетинає її шлях у кадрі;
    phase_s -- зсув у часі, с (від'ємний -- відстає, летить «слідом»);
               для hover -- момент базової траєкторії, у точці якого він зависає;
    dz      -- зсув висоти, м (щоб у 3D не зіткнулися);
    k_dist  -- множник горизонтальної відстані від установки (< 1 -- ближче, більший у кадрі);
    scale   -- розмір відносно цілі;
    shade   -- колір корпусу (scene.DISTRACTOR_COLORS): "red" -- як у цілі, "crimson",
               "scarlet", "maroon" -- інші відтінки червоного (детектор їх теж бачить);
    appear_s -- з цього часу сценарію відволікач видно (до того -- у кадрі лише ціль,
               її захоплення однозначне, як коли оператор вказує ціль першою);
    base    -- сценарій базової траєкторії; None -- той самий, що в цілі;
    hover   -- зависає (з легким погойдуванням) у точці базової траєкторії на момент
               phase_s: ціль пролітає повз нерухомий схожий об'єкт;
    on_s, off_s -- якщо on_s > 0, після появи on_s секунд його видно, off_s -- ні
               (з'являється і зникає, як за перешкодою).
    """

    mirror: bool
    phase_s: float
    dz: float
    k_dist: float
    scale: float
    shade: str
    appear_s: float
    base: str = None
    hover: bool = False
    on_s: float = 0.0
    off_s: float = 0.0

    def describe(self):
        """Короткий опис поведінки українською (підказка GUI)."""
        if self.hover:
            what = "зависає біля шляху цілі"
        elif self.base is not None:
            what = f"власний шлях ({self.base})"
        elif self.mirror:
            what = "назустріч цілі"
        else:
            what = f"слідом за ціллю ({-self.phase_s:.1f} с)" if self.phase_s < 0 else \
                f"попереду цілі ({self.phase_s:.1f} с)"
        blink = f", блимає {self.on_s:.1f}/{self.off_s:.1f} с" if self.on_s > 0 else ""
        return f"{what}, ×{self.scale:.2f}, {self.shade}, з {self.appear_s:.1f} с{blink}"


# Фіксований набір (seed = None): --distractors N бере перші N. Порядок важливий --
# на ньому зроблено експерименти docs/MEMORY.md, розділ 6.
DISTRACTOR_SPECS = (
    # 1: назустріч, перетинає шлях цілі в кадрі, на 0.5 м вище і на 10 % далі, на 15 % більший.
    DistractorSpec(mirror=True, phase_s=0.0, dz=0.5, k_dist=1.1, scale=1.15, shade="red", appear_s=1.5),
    # 2: «переслідувач» -- та сама траєкторія на 2 с позаду, нижче і ближче, інший відтінок.
    DistractorSpec(mirror=False, phase_s=-2.0, dz=-0.4, k_dist=0.9, scale=0.85, shade="crimson", appear_s=2.5),
    # 3: назустріч зі зсувом фази, ближче за ціль -- у кадрі помітно більший.
    DistractorSpec(mirror=True, phase_s=4.0, dz=-0.25, k_dist=0.85, scale=1.2, shade="red", appear_s=3.5),
)
MAX_DISTRACTORS = 8  # межа GUI/CLI і колонок d<i>_* у truth.csv (runlog/fields.py)

# Сценарії для відволікачів із власним шляхом -- з тієї самої «родини», що й ціль,
# щоб відволікач літав у тій самій частині неба (спереду або по всьому куполу).
_FRONT_FAMILY = ("complex", "C2", "C3", "C4")
_DOME_FAMILY = ("sweep", "dome", "random")
_KINDS = ("cross", "follow", "hover", "own")


def random_distractor_specs(n, seed, scenario="complex"):
    """n випадкових відволікачів (seed -- для відтворюваності).

    Поведінки чергуються (порядок перемішано): cross -- назустріч цілі зі зсувом фази;
    follow -- той самий шлях позаду або попереду на 1–3.5 с; hover -- зависає біля
    точки шляху цілі, ціль пролітає поруч; own -- власний шлях іншого сценарію тієї
    самої родини. Розмір ×0.8–1.25; колір -- половина точно як у цілі, решта інші
    відтінки червоного; третина блимає. З'являються по черзі з 1.5 с, тож на першому
    кадрі в полі зору лише ціль. Генерується завжди MAX_DISTRACTORS, повертаються перші
    n: з тим самим seed більше відволікачів -- ті самі плюс нові.
    """
    rng = np.random.default_rng(seed)
    family = _DOME_FAMILY if scenario in _DOME_FAMILY + ("overhead",) else _FRONT_FAMILY
    own = [s for s in family if s != scenario] or list(family)
    kinds = [_KINDS[i % len(_KINDS)] for i in range(MAX_DISTRACTORS)]
    rng.shuffle(kinds)
    specs = []
    for i, kind in enumerate(kinds):
        appear = 1.5 + 0.9 * i + float(rng.uniform(0.0, 0.6))
        common = dict(dz=float(rng.uniform(-0.5, 0.6)), k_dist=float(rng.uniform(0.8, 1.2)),
                      scale=float(rng.uniform(0.8, 1.25)),
                      shade="red" if rng.random() < 0.5 else str(rng.choice(["crimson", "scarlet", "maroon"])))
        if rng.random() < 1 / 3:
            common.update(on_s=float(rng.uniform(2.0, 5.0)), off_s=float(rng.uniform(0.8, 2.5)))
        if kind == "cross":
            spec = DistractorSpec(mirror=True, phase_s=float(rng.uniform(-4.0, 4.0)), appear_s=appear, **common)
        elif kind == "follow":
            lag = float(rng.uniform(1.0, 3.5)) * (1 if rng.random() < 0.4 else -1)
            # Слідом -- видно лише тоді, коли його точка шляху вже існує (t + phase ≥ 0).
            spec = DistractorSpec(mirror=False, phase_s=lag, appear_s=max(appear, -lag + 0.5), **common)
        elif kind == "hover":
            # Близько до шляху цілі по висоті -- щоб вона пролітала впритул.
            common["dz"] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.6))
            spec = DistractorSpec(mirror=bool(rng.random() < 0.5), phase_s=float(rng.uniform(2.0, 15.0)),
                                  hover=True, appear_s=appear, **common)
        else:
            spec = DistractorSpec(mirror=bool(rng.random() < 0.5), phase_s=float(rng.uniform(0.0, 10.0)),
                                  base=str(rng.choice(own)), appear_s=appear, **common)
        specs.append(spec)
    return specs[:max(0, n)]


def distractor_specs(n, seed=None, scenario="complex"):
    """Специфікації n відволікачів (0..MAX_DISTRACTORS).

    seed = None -- фіксований набір: перші 3 -- DISTRACTOR_SPECS, далі випадкові з
    seed 0 (з індексом ≥ 3 вони з'являються з ≥ 4.2 с, тобто після фіксованих);
    число -- усі випадкові з цим seed.
    """
    n = max(0, min(int(n), MAX_DISTRACTORS))
    if seed is not None:
        return random_distractor_specs(n, int(seed), scenario)
    return list(DISTRACTOR_SPECS[:n]) + random_distractor_specs(n, 0, scenario)[len(DISTRACTOR_SPECS):]


class DistractorTrajectory(Trajectory):
    """Відволікач: траєкторія основного (або іншого) сценарію, перетворена за DistractorSpec.

    Базова траєкторія -- окремий екземпляр сценарію (у C5 розклад зникнень належить
    лише цілі: відволікач не зникає, якщо сам не блимає). segment = "distractor".
    """

    name = "distractor"
    MIN_Z_M = 1.0  # не нижче: дзеркало і зсув висоти не заводять під землю

    def __init__(self, base, spec):
        self.base = base
        self.spec = spec

    def sample(self, t, frame=0):
        sp = self.spec
        if sp.hover:
            x, y, z = self.base.sample(sp.phase_s, 0).pos
            # Погойдування ~0.3 м: зависання, а не нерухома точка.
            x += 0.3 * math.sin(0.9 * t + sp.phase_s)
            z += 0.2 * math.sin(1.3 * t + 2.0 * sp.phase_s)
        else:
            x, y, z = self.base.sample(max(0.0, t + sp.phase_s), 0).pos
        if sp.mirror:
            x = -x
        visible = t >= sp.appear_s
        if visible and sp.on_s > 0:
            visible = (t - sp.appear_s) % (sp.on_s + sp.off_s) < sp.on_s
        return TrajSample((x * sp.k_dist, y * sp.k_dist, max(self.MIN_Z_M, z + sp.dz)), visible, "distractor")


def make_distractors(name, n, distance=settings.DEFAULT_DISTANCE_M, speed=settings.DEFAULT_SPEED_M_S,
                     height=settings.DEFAULT_HEIGHT_M, seed=None):
    """n відволікачів (0..MAX_DISTRACTORS) для сценарію name; seed -- див. distractor_specs."""
    return [DistractorTrajectory(make_trajectory(spec.base or name, distance, speed, height), spec)
            for spec in distractor_specs(n, seed, name)]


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
