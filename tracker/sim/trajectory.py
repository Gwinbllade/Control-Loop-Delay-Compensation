"""Target trajectories: a function of time -> (xyz position, visible, segment).

World axes -- tracker/sim/settings.py. Trajectories C2–C5 are defined relative to
the rig via the azimuth (yaw, the same sign as for the camera), the horizontal
distance and the height above the ground, so they stay in front of the rig:
|yaw| ≤ 60°, the target above the ground. With reasonable parameters (distance ≥ 3 m,
height ≤ 10 m) the pan/tilt angles needed for aiming lie within
config.PAN/TILT_MIN..MAX (checked by reachable_range()).

Parameters:
    distance  -- mean horizontal distance from the rig, m;
    speed     -- mean linear speed of the target, m/s (C1 does not use it:
                 there the speed is set as an angular one, in steps of 10, 20, … °/s);
    height    -- height of the trajectory center above the ground, m;
    speed_var -- speed change during motion, 0..1 (SpeedProfile): the target
                 accelerates and decelerates, the speed varies within
                 speed·(1 ± speed_var); 0 -- motion without a change of pace. C1 does not use it.

segment -- label of the scenario phase (for the log/analysis):
    complex -> "front"/"zenith"/"back" (target in front, near the zenith, behind),
    C1 -> ω in °/s (a number), C2 -> "harmonic", C3 -> "leg<i>" (number of the straight
    segment), C4 -> "move"/"stop", C5 -> "visible"/"hidden",
    sweep/overhead/dome -> the name, random -> "wp<i>".

The trajectories complex, sweep, overhead, dome, random are defined directly in servo angles
(_ServoSpace) and cover almost the whole allowed range: pan 5–175°,
tilt 20–178° -- in front, over the zenith and behind the rig. They do not use
height (the height is set by tilt).
"""

import math
from dataclasses import dataclass

import numpy as np

from .. import config
from . import settings

MAX_SPEED_VAR = 1.0  # the largest speed change: 1 -- from a stop to double speed


@dataclass(frozen=True)
class TrajSample:
    pos: tuple  # (x, y, z), m
    visible: bool
    segment: object


def polar(yaw_deg, dist, z):
    """Azimuth (like the camera yaw), horizontal distance, height -> (x, y, z)."""
    a = math.radians(yaw_deg)
    return (-dist * math.sin(a), dist * math.cos(a), z)


class SpeedProfile:
    """Change of the target speed during motion: multiplier f(t) and "nominal time" s(t) = ∫ f dt from 0 to t.

    Every STEP_S (randomly 1.5–4 s) the target picks a new speed multiplier
    from [1 − var, 1 + var] and smoothly (by a cosine) transitions to it: acceleration,
    deceleration, segments of almost constant speed. The mean multiplier ≈ 1, so the mean
    speed is the same as without the change. The trajectory is taken at moment s(t) instead of t:
    the path shape does not change, only the pace of motion along it changes.
    The schedule is deterministic (SEED) -- the same in all runs with the same var,
    so the predictors are compared on one and the same motion.
    """

    SEED = 11
    STEP_S = (1.5, 4.0)

    def __init__(self, var=0.0, seed=SEED):
        self.var = min(max(float(var), 0.0), MAX_SPEED_VAR)
        self._rng = np.random.default_rng(seed)
        self._t = [0.0]  # node moments, s
        self._f = [1.0]  # multiplier at the node (start -- nominal speed)
        self._s = [0.0]  # s(t) at the node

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
        """Speed multiplier at moment t (1 -- nominal)."""
        if self.var == 0.0 or t <= 0.0:
            return 1.0
        i, _, u = self._segment(t)
        f0, f1 = self._f[i], self._f[i + 1]
        return f0 + (f1 - f0) * (1.0 - math.cos(math.pi * u)) / 2

    def warp(self, t):
        """Nominal time s(t) -- the integral of the multiplier from 0 to t, s (without speed change -- t)."""
        if self.var == 0.0 or t <= 0.0:
            return t
        i, dt, u = self._segment(t)
        f0, f1 = self._f[i], self._f[i + 1]
        return self._s[i] + dt * (f0 * u + (f1 - f0) * (u - math.sin(math.pi * u) / math.pi) / 2)


class Trajectory:
    """Base class. sample(t, frame): t -- scenario time, s; frame -- frame number."""

    name = "base"

    def sample(self, t, frame=0) -> TrajSample:
        raise NotImplementedError


class _TimeScaled(Trajectory):
    """Smooth curve shape(τ) with nominal time τ, scaled to the mean speed.

    τ = k·s(t), where s(t) is the time taking the speed change into account (SpeedProfile).
    """

    SAMPLES = 4001  # points for estimating the curve length on [0, nominal_period]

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
    """A smooth 3D Lissajous "figure eight" in front of the rig: azimuth sin(θ), height sin(2θ),
    distance sin(3θ). The basis of C4 and C5 (not registered as a separate scenario)."""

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
    """C1: motion along an arc around the rig (|yaw| ≤ 60°) with an angular velocity
    that grows in steps of 10, 20, … 90 °/s, each STAGE_S seconds; then the cycle
    repeats. At the ends of the arc the direction reverses."""

    name = "C1"
    STAGE_S = 6.0
    OMEGAS = tuple(range(10, 100, 10))
    AMPL_DEG = 60.0

    def __init__(self, distance, speed, height, speed_var=0.0):
        self.d, self.h = float(distance), float(height)  # does not use speed and speed_var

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
        p = s % (4 * a)  # triangle wave: 0 -> +A -> −A -> 0
        yaw = p if p < a else (2 * a - p if p < 3 * a else p - 4 * a)
        return TrajSample(polar(yaw, self.d, self.h), True, omega)


class HarmonicTrajectory(_TimeScaled):
    """C2: harmonic motion along two axes -- azimuth and height, different frequencies."""

    name = "C2"

    def shape(self, tau):
        yaw = 40.0 * math.sin(2 * math.pi * tau / 10.0)
        z = self.h + 1.2 * math.sin(2 * math.pi * tau / 6.5 + 0.7)
        return polar(yaw, self.d, z)

    def sample(self, t, frame=0):
        return TrajSample(self.pos(t), True, "harmonic")


class ZigZagTrajectory(Trajectory):
    """C3: motion at constant speed along a polyline -- abrupt change of direction at the vertices."""

    name = "C3"
    # (azimuth °, height offset m, distance multiplier)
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
    """C4: the same "figure eight", but with stops: MOVE_S of motion, STOP_S standing."""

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
    """C5: a "figure eight" with periodic disappearance of the target for 3–10 frames.

    The disappearance schedule depends on the frame number (deterministic, seed),
    between disappearances -- 20–45 frames.
    """

    name = "C5"

    def __init__(self, distance, speed, height, speed_var=0.0, seed=1):
        super().__init__(distance, speed, height, speed_var=speed_var)
        self._rng = np.random.default_rng(seed)
        self._gaps = []  # (first frame, last frame) of a disappearance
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


# ---------------------------------------------------------------- trajectories over the whole angle range
def servo_point(pan, tilt, dist):
    """A point at distance dist from the center of rotation in the direction the camera looks
    with servo angles (pan, tilt). tilt < 90° -- past the zenith, behind the rig."""
    yaw, pitch = settings.map_servo_to_camera(pan, tilt)
    a, b = math.radians(yaw), math.radians(pitch)
    px, py, pz = settings.pivot_position()
    return (px - dist * math.sin(a) * math.cos(b), py + dist * math.cos(a) * math.cos(b),
            pz + dist * math.sin(b))


# Working range of the new trajectories -- almost all allowed servo angles
# (config.PAN/TILT_MIN..MAX) with a margin, so that the target does not hit the limit.
FULL_PAN = (5.0, 175.0)
FULL_TILT = (20.0, 178.0)


def _span(lo_hi, s):
    """s in [−1, 1] -> a value in the range lo_hi."""
    lo, hi = lo_hi
    return (lo + hi) / 2 + (hi - lo) / 2 * s


class _ServoSpace(_TimeScaled):
    """A trajectory defined in servo angles: angles(τ) -> (pan, tilt, distance multiplier).

    This way it is guaranteed to stay within reachable angles. speed -- the mean linear
    speed of the target in space, m/s (the angular one depends on the distance).
    """

    def angles(self, tau):
        raise NotImplementedError

    def shape(self, tau):
        pan, tilt, k = self.angles(tau)
        return servo_point(pan, tilt, self.d * k)

    def sample(self, t, frame=0):
        return TrajSample(self.pos(t), True, self.name)


class SweepTrajectory(_ServoSpace):
    """A horizontal pass: pan from edge to edge (5–175°), low above the horizon,
    with a slow oscillation of the height."""

    name = "sweep"

    def angles(self, tau):
        pan = _span(FULL_PAN, math.sin(2 * math.pi * tau / 20.0))
        tilt = _span((150.0, 178.0), math.sin(2 * math.pi * tau / 7.0))
        return pan, tilt, 1.0 + 0.1 * math.sin(2 * math.pi * tau / 11.0)


class OverheadTrajectory(_ServoSpace):
    """A vertical pass over the zenith: tilt from the horizon in front (178°) over
    the zenith (90°) backwards (20°) and forward again; pan wanders slightly around 90°."""

    name = "overhead"

    def angles(self, tau):
        tilt = _span(FULL_TILT, math.cos(2 * math.pi * tau / 20.0))
        pan = 90.0 + 30.0 * math.sin(2 * math.pi * tau / 13.0)
        return pan, tilt, 1.0


class DomeTrajectory(_ServoSpace):
    """A flight over the whole "dome": pan and tilt -- Lissajous with different periods,
    within a few cycles the target goes through all allowed angles (in front, above, behind)."""

    name = "dome"

    def angles(self, tau):
        pan = _span(FULL_PAN, math.sin(2 * math.pi * tau / 23.0))
        # Phase 1.12: at the start tilt ≈ 170° -- the target is near the home position (90, 180), in the frame.
        tilt = _span(FULL_TILT, math.sin(2 * math.pi * tau / 9.0 + 1.12))
        return pan, tilt, 1.0 + 0.15 * math.sin(2 * math.pi * tau / 17.0)


class RandomTrajectory(_ServoSpace):
    """Random points over the whole angle range (seed), motion between them along straight lines
    in servo angles: abrupt changes of direction in any part of the field."""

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
    """A complex 3D trajectory over the whole sphere the camera sees: in front from the horizon
    to the zenith, over the zenith behind the rig, from edge to edge in pan.

    Each axis is an oscillation over the whole range (FULL_PAN, FULL_TILT) with frequency
    modulation: the phase θ(τ) = ωτ + a·sin(Ωτ) grows unevenly, so the swings have
    different durations, and the periods of pan (19), tilt (31) and the modulations (47, 37) are incommensurate --
    the path does not repeat and over time densely covers the whole reachable sphere. On top --
    maneuver loops of radius LOOP_DEG (period 3.7) that appear and disappear
    (envelope sin² with period 23), and a distance change of ±30 % (closer-farther).
    Start -- near the simulation home position (pan 90°, tilt ≈ 170°).
    """

    name = "complex"
    LOOP_DEG = 7.0
    NOMINAL_S = 120.0  # window for estimating the length (the path is non-periodic)
    SAMPLES = 12001
    # Servo angle range including the loops (the base is narrower by LOOP_DEG on each side).
    PAN_RANGE = FULL_PAN
    TILT_RANGE = FULL_TILT

    def __init__(self, distance, speed, height, speed_var=0.0):
        super().__init__(distance, speed, height, nominal_period=self.NOMINAL_S, speed_var=speed_var)

    def _base(self, tau):
        w = 2 * math.pi
        th_p = w * tau / 19.0 + 0.8 * (math.sin(w * tau / 47.0 + 0.3) - math.sin(0.3))
        # 1.3 rad: at the start tilt ≈ 168° and grows -- the target is in front, in the frame of the home position.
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
    """The same complex trajectory (frequency modulation, loops, distance change, speed
    change), but only in the front hemisphere: without the zenith and without the part behind.

    pan -- over the whole FULL_PAN (±85° from the forward direction), tilt -- from TILT_RANGE[0] = 110°
    (70° above the horizon) to 178° (2° above the horizon) including the loops. The lower limit is
    the boundary of the "front" part in complex; at 70° above the horizon the controller correction
    pan_scale = 1/cos 70° ≈ 2.9 does not yet hit PAN_TILT_COS_MIN (0.25 ≈ 75.5°), and
    φ_ref is always the "front" angle pair. The target does not go below the horizon
    (TILT_MAX = 180°). The mean linear speed is the same `speed`: the path in angles
    is shorter, so τ goes faster (_TimeScaled scales by the arc length).
    Start -- pan 90°, tilt ≈ 170° (10° above the horizon), in the frame of the home position.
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
    """Trajectory of scenario name; speed_var -- speed change during motion (SpeedProfile), 0..1."""
    if name not in _CLASSES:
        raise ValueError(f"Unknown scenario {name!r}; available: {', '.join(settings.SCENARIOS)}")
    return _CLASSES[name](distance, speed, height, speed_var=speed_var)


def _limits_excess(pan, tilt):
    """By how many degrees (pan, tilt) go beyond config.PAN/TILT_MIN..MAX (0 -- within the limits)."""
    return (max(0.0, config.PAN_MIN - pan, pan - config.PAN_MAX)
            + max(0.0, config.TILT_MIN - tilt, tilt - config.TILT_MAX))


def reference_angles(pos):
    """Servo angles (pan, tilt) at which the target at pos is exactly in the center of the frame.

    The same direction is given by two angle pairs: "front" (yaw, pitch ≤ 90°) and
    "over the zenith" (yaw + 180°, 180° − pitch) -- the camera looks backwards upside
    down. The pair within the servo limits is chosen (for a target behind only the
    second one is reachable); if both or neither are within -- the one that goes beyond them less.
    """
    px, py, pz = settings.pivot_position()
    yaw, pitch = settings.direction_to_yaw_pitch(pos[0] - px, pos[1] - py, pos[2] - pz)
    front = settings.map_camera_to_servo(yaw, pitch)
    yaw_b = (yaw + 360.0) % 360.0 - 180.0  # yaw + 180°, in the range [−180, 180)
    back = settings.map_camera_to_servo(yaw_b, 180.0 - pitch)
    return min((front, back), key=lambda a: _limits_excess(*a))


def reachable_range(traj, duration=60.0, step=0.05):
    """Range (pan_min, pan_max, tilt_min, tilt_max) required by the trajectory."""
    angles = np.array([reference_angles(traj.sample(t, int(t * 30)).pos)
                       for t in np.arange(0.0, duration, step)])
    return angles[:, 0].min(), angles[:, 0].max(), angles[:, 1].min(), angles[:, 1].max()
