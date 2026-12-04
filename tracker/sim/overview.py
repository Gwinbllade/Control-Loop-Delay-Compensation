"""Overview scene for the GUI: a free (orbital) camera around the rig.

Draws the same scene with the same renderer, plus the rig with the current
angles, the tracker camera frustum, the target, its trail and four directions:
    red          -- true direction to the target;
    blue         -- camera axis (measured angle);
    purple       -- setpoint sent to the MCU (commanded angles);
    green        -- filter estimate (the predictor's Target converted to angles).
"""

import math

import numpy as np

from . import settings
from .render import Mesh, PinholeCamera, basis
from .scene import disc, drone_mesh, rig_meshes

# Line colors (BGR).
COLOR_TRUE = (40, 40, 225)
COLOR_AXIS = (225, 120, 30)
COLOR_CMD = (200, 60, 170)
COLOR_EST = (40, 170, 40)
COLOR_FRUSTUM = (210, 120, 40)
COLOR_TRAIL = (110, 120, 235)
COLOR_DROP = (90, 100, 100)
SHADOW = (88, 140, 122)

PRESETS = {
    # (yaw, pitch, distance, focus)
    "back": (0.0, -15.0, 11.5, (0.0, 3.5, 1.4)),
    "top": (0.0, -88.0, 24.0, (0.0, 4.0, 0.0)),
    "side": (90.0, -10.0, 13.0, (0.0, 4.5, 1.6)),
}


class OrbitCamera:
    """A camera orbiting around the focus point (by default -- behind the rig)."""

    def __init__(self, preset="back"):
        self.set_preset(preset)

    def set_preset(self, name):
        yaw, pitch, dist, focus = PRESETS[name]
        self.yaw, self.pitch, self.dist = yaw, pitch, dist
        self.focus = np.array(focus, float)

    def orbit(self, dx_px, dy_px):
        self.yaw -= dx_px * 0.3
        self.pitch = min(max(self.pitch - dy_px * 0.3, -89.0), 10.0)

    def zoom(self, factor):
        self.dist = min(max(self.dist * factor, 2.0), 120.0)

    def shift(self, dx_px, dy_px):
        r, u, _ = basis(self.yaw, self.pitch)
        k = self.dist * 0.0015
        self.focus = self.focus - r * dx_px * k + u * dy_px * k

    def camera(self, width, height, hfov=60.0):
        _, _, d = basis(self.yaw, self.pitch)
        return PinholeCamera(width, height, hfov, self.focus - d * self.dist, self.yaw, self.pitch)


def angles_direction(pan, tilt):
    """Servo angles -> unit direction of the camera axis in the world."""
    yaw, pitch = settings.map_servo_to_camera(pan, tilt)
    return basis(yaw, pitch)[2]


def estimate_direction(target_xy, cam_angles, width, height, hfov):
    """A Target point (px) on a frame taken with angles cam_angles -> direction in the world."""
    yaw, pitch = settings.map_servo_to_camera(*cam_angles)
    cam = PinholeCamera(width, height, hfov, settings.pivot_position(), yaw, pitch)
    return cam.pixel_ray(*target_xy)


class OverviewRenderer:
    """Rendering of the overview scene from the simulation/pipeline state."""

    def __init__(self, scene, renderer, target_size=settings.DEFAULT_TARGET_SIZE_M):
        self.scene = scene
        self.renderer = renderer
        self.set_target_size(target_size)

    def set_target_size(self, size):
        # In the overview scene the target is slightly enlarged to be visible from afar.
        self._size = size
        self._drone = Mesh.merge(drone_mesh(size * 1.5))
        self._shadow = Mesh.merge([disc((0, 0, 0.02), size * 0.6, 16, SHADOW)])

    def render(self, orbit, width, height, state):
        """state: dict with keys (all optional):
        target_pos (xyz), visible, trail (N×3), meas (pan, tilt), cmd (pan, tilt),
        est_dir (vector), hfov, aspect -- field of view and aspect ratio of the tracker camera.
        """
        cam = orbit.camera(width, height)
        pivot = np.array(settings.pivot_position())
        meas, cmd = state.get("meas"), state.get("cmd")
        body = meas or cmd or settings.SIM_HOME
        yaw, pitch = settings.map_servo_to_camera(*body)

        meshes = [self.scene.static, Mesh.merge(rig_meshes(yaw, pitch))]
        target = state.get("target_pos")
        lines = []
        reach = 6.0
        if target is not None:
            target = np.asarray(target, float)
            reach = float(np.linalg.norm(target - pivot))
            if state.get("visible", True):
                meshes.append(self._drone.transformed(offset=target))
            meshes.append(self._shadow.transformed(offset=(target[0], target[1], 0.0)))
            lines.append((np.array([[target, (target[0], target[1], 0.0)]]), COLOR_DROP, 1))
        trail = state.get("trail")
        if trail is not None and len(trail) > 1:
            lines.append((np.stack([trail[:-1], trail[1:]], axis=1), COLOR_TRAIL, 1))

        hfov = state.get("hfov", settings.DEFAULT_HFOV_DEG)
        aspect = state.get("aspect", 0.75)
        lines.append((self._frustum(pivot, yaw, pitch, hfov, aspect, min(reach * 0.45, 3.0)), COLOR_FRUSTUM, 1))
        # The filter estimate usually almost coincides with the direction to the target, so it
        # is wider and underneath, and the red line is drawn last, on top of all.
        if state.get("est_dir") is not None:
            lines.append((np.array([[pivot, pivot + np.asarray(state["est_dir"]) * reach]]), COLOR_EST, 5))
        if cmd is not None:
            lines.append((np.array([[pivot, pivot + angles_direction(*cmd) * reach]]), COLOR_CMD, 2))
        if meas is not None:
            lines.append((np.array([[pivot, pivot + angles_direction(*meas) * reach]]), COLOR_AXIS, 2))
        if target is not None:
            lines.append((np.array([[pivot, target]]), COLOR_TRUE, 2))
        return self.renderer.render(cam, meshes, lines)

    @staticmethod
    def _frustum(pivot, yaw, pitch, hfov, aspect, length):
        r, u, d = basis(yaw, pitch)
        tx = math.tan(math.radians(hfov) / 2)
        ty = tx * aspect
        corners = [pivot + (d + r * sx * tx + u * sy * ty) * length
                   for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        segs = [[pivot, c] for c in corners]
        segs += [[corners[i], corners[(i + 1) % 4]] for i in range(4)]
        return np.array(segs)
