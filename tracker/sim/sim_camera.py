"""Virtual tracker camera: renders the scene with the orientation given by the servo angles.

Replaces the USB camera (duck typing like tracker.camera.Camera: read(), close()).
Takes the orientation from the driver: VirtualServoDriver.true_angles_at (the true
angle without measurement noise) or angles_at of any driver, e.g.
SerialServoDriver with real servos (HIL). If there are no measurements --
the last sent command, and before the first command -- the home position.
"""

import threading
from collections import deque
from dataclasses import dataclass, replace
import numpy as np

from .. import clock, config
from . import settings
from .render import Mesh, PinholeCamera, Renderer
from .scene import Scene, drone_mesh
from .latency import LatencyProfile
from .trajectory import make_trajectory, reference_angles


@dataclass(frozen=True)
class SimParams:
    """Simulation parameters (CLI --sim-*, left GUI panel)."""

    width: int = settings.DEFAULT_RES[0]
    height: int = settings.DEFAULT_RES[1]
    hfov_deg: float = settings.DEFAULT_HFOV_DEG
    fps: float = settings.DEFAULT_FPS
    distance_m: float = settings.DEFAULT_DISTANCE_M
    speed_m_s: float = settings.DEFAULT_SPEED_M_S
    height_m: float = settings.DEFAULT_HEIGHT_M
    target_size_m: float = settings.DEFAULT_TARGET_SIZE_M
    latency_s: float = settings.DEFAULT_LATENCY_S
    # Change of the target speed during motion, 0..1 (trajectory.SpeedProfile): the speed varies
    # within speed_m_s·(1 ± speed_var) with accelerations and decelerations; 0 -- constant pace.
    speed_var: float = 0.0
    # Dynamic camera latency (tracker/sim/latency.py): "const" -- constant latency_s; "drift", "steps",
    # "real" -- varies within latency_min_s..latency_max_s around latency_s.
    latency_profile: str = "const"
    latency_min_s: float = settings.DYN_LATENCY_MIN_S
    latency_max_s: float = settings.DYN_LATENCY_MAX_S
    latency_seed: int = 23  # schedule of the dynamic latency (LatencyProfile); 23 -- the series of 03–04.12.2026
    # Mismatch "potentiometer reading -> true optical axis" (reviewer remark A2): the frame is rendered not with the
    # measured angle θ but with ref + (θ − ref)·(1 + render_scale) (ref -- forward / horizon) and with a backlash
    # of render_backlash_deg (the axis lags θ by up to half of it). 0, 0 -- as before: the axis equals θ.
    render_scale: float = 0.0
    render_backlash_deg: float = 0.0

    def with_(self, **kw):
        return replace(self, **kw)


class SimCamera:
    """Frame source from the virtual scene.

    read() keeps the params.fps rate and returns (BGR frame, t_cap), where
    t_cap = clock.now() at the moment of return. The frame shows the scene at the moment
    t_display = t_cap − latency_s: both the target and the camera orientation (servo angle
    from the driver at the same moment). This imitates the camera latency --
    the frame was "taken" earlier than received. With params.latency_profile != "const" the latency
    of each frame is its own (LatencyProfile, time -- from the first frame).

    last_truth (dict | None) -- the truth about the last frame:
        t_display   the moment the frame shows (clock.now() scale), s;
        t_cap       time returned by read();
        scen_frame  scenario frame number (from 0);
        x_screen_px, y_screen_px  exact projection of the target center, px (None -- outside the frame);
        phi_ref_p, phi_ref_t      servo angles (0–180°) at which the target is exactly in the center;
        visible     1/0 -- whether the target is drawn (0 in the C5 disappearance phases);
        segment     scenario phase label (see trajectory.py);
        x_world, y_world, z_world  position of the target center, m;
        cam_pan, cam_tilt          servo angles with which the frame was rendered;
        speed_m_s   true linear speed of the target, m/s (position difference over SPEED_DT_S);
        latency_s   true latency of this frame, s (t_cap − t_display).
    """

    TRAIL_S = 6.0  # how many seconds of the trajectory to keep for the overview scene
    SPEED_DT_S = 0.05  # difference step for the true target speed

    def __init__(self, driver, scenario=settings.DEFAULT_SCENARIO, params=None, home=settings.SIM_HOME):
        self.params = params or SimParams()
        self.scenario = scenario
        self._driver = driver
        self._home = home
        p = self.params
        self.trajectory = make_trajectory(scenario, p.distance_m, p.speed_m_s, p.height_m, p.speed_var)
        self.scene = Scene()
        self.renderer = Renderer(self.scene.ground)
        self.camera = PinholeCamera(p.width, p.height, p.hfov_deg, settings.pivot_position())
        self._drone = Mesh.merge(drone_mesh(p.target_size_m))
        if p.latency_profile == "const":
            self.latency = LatencyProfile("const", p.latency_s)
        else:
            lo, hi = min(p.latency_min_s, p.latency_s), max(p.latency_max_s, p.latency_s)
            self.latency = LatencyProfile(p.latency_profile, p.latency_s, lo, hi, seed=p.latency_seed)
        self._play = None  # backlash state of the optical axis, (pan, tilt)
        self._t_cap0 = None
        self._interval = 1.0 / p.fps
        self._next_due = None
        self._t0 = None
        self.frame_index = 0
        self.last_truth = None
        self.last_render_s = 0.0  # duration of the last render, s
        self._lock = threading.Lock()
        self._trail = deque()
        self._state = None

    # ---- camera interface ----
    def read(self):
        now = clock.now()
        if self._next_due is not None and now < self._next_due:
            clock.sleep(self._next_due - now)
        t_cap = clock.now()
        if self._next_due is None or t_cap - self._next_due > self._interval:
            self._next_due = t_cap  # fell behind by more than a frame -- do not catch up
        self._next_due += self._interval
        if self._t_cap0 is None:
            self._t_cap0 = t_cap
        latency = self.latency.at(t_cap - self._t_cap0, self.frame_index)
        t_display = t_cap - latency
        if self._t0 is None:
            self._t0 = t_display  # the scenario starts from the first frame
        t_scen = max(0.0, t_display - self._t0)
        sample = self.trajectory.sample(t_scen, self.frame_index)
        pan, tilt = self._optical_axis(*self._servo_angles(t_display))
        yaw, pitch = settings.map_servo_to_camera(pan, tilt)
        self.camera.set_pose(settings.pivot_position(), yaw, pitch)

        meshes = [self.scene.static]
        if sample.visible:
            meshes.append(self._drone.transformed(offset=sample.pos))
        start = clock.now()
        frame = self.renderer.render(self.camera, meshes)
        self.last_render_s = clock.now() - start

        pos = sample.pos
        xy = self._on_screen(pos)
        ref_p, ref_t = reference_angles(pos)
        prev = self.trajectory.sample(max(0.0, t_scen - self.SPEED_DT_S), self.frame_index).pos
        speed = (float(np.linalg.norm(np.subtract(pos, prev))) / min(t_scen, self.SPEED_DT_S)
                 if t_scen > 0 else 0.0)
        self.last_truth = {
            "t_display": t_display, "t_cap": t_cap, "scen_frame": self.frame_index,
            "x_screen_px": None if xy is None else xy[0], "y_screen_px": None if xy is None else xy[1],
            "phi_ref_p": ref_p, "phi_ref_t": ref_t, "visible": int(sample.visible),
            "segment": sample.segment, "x_world": pos[0], "y_world": pos[1], "z_world": pos[2],
            "cam_pan": pan, "cam_tilt": tilt, "speed_m_s": speed, "latency_s": latency,
        }
        with self._lock:
            self._trail.append((t_scen, *pos))
            while self._trail and t_scen - self._trail[0][0] > self.TRAIL_S:
                self._trail.popleft()
            self._state = {"t_scen": t_scen, "target_pos": np.array(pos, float),
                           "visible": sample.visible, "segment": sample.segment,
                           "cam_angles": (pan, tilt), "speed_m_s": speed}
        self.frame_index += 1
        return frame, t_cap

    def close(self):
        pass

    def _on_screen(self, pos):
        """Projection of a point onto the tracker frame, px; None -- outside the frame or behind the camera."""
        xy = self.camera.project(pos)
        if xy is not None and not (0 <= xy[0] < self.params.width and 0 <= xy[1] < self.params.height):
            return None
        return xy

    # ---- for the overview scene ----
    def scene_state(self):
        """State snapshot for the GUI: scenario time, target, camera orientation, trajectory trail."""
        with self._lock:
            if self._state is None:
                return None
            state = dict(self._state)
            state["trail"] = np.array([p[1:] for p in self._trail], float).reshape(-1, 3)
        return state

    def _optical_axis(self, pan, tilt):
        """Measured servo angles -> the angles the camera really looks at (render_scale, render_backlash_deg)."""
        p = self.params
        if p.render_scale:
            pan = config.PAN_FORWARD_DEG + (pan - config.PAN_FORWARD_DEG) * (1.0 + p.render_scale)
            tilt = config.TILT_LEVEL_DEG + (tilt - config.TILT_LEVEL_DEG) * (1.0 + p.render_scale)
        if p.render_backlash_deg:
            half = p.render_backlash_deg / 2.0
            if self._play is None:
                self._play = [pan, tilt]
            for i, v in enumerate((pan, tilt)):
                if v - self._play[i] > half:
                    self._play[i] = v - half
                elif self._play[i] - v > half:
                    self._play[i] = v + half
            pan, tilt = self._play
        return pan, tilt

    def _servo_angles(self, t):
        drv = self._driver
        getter = getattr(drv, "true_angles_at", None) or drv.angles_at
        angles = getter(t)
        if angles is not None:
            return angles
        # Without measurements: the last driver command (VirtualServoDriver.last_command,
        # SerialServoDriver._last_sent), otherwise -- the home position.
        cmd = getattr(drv, "last_command", None) or getattr(drv, "_last_sent", None)
        return tuple(cmd) if cmd is not None else self._home
