"""Simulation settings (virtual scene and virtual servos).

World axis convention (right-handed, meters):
    x -- right, y -- forward (from the rig towards the scene), z -- up.
    The rig stands at the origin, the camera center of rotation is
    at the height PIVOT_HEIGHT_M above the ground. The optical center of the camera coincides
    with the center of rotation (lens offset is not modeled).

Camera orientation -- two angles (in degrees):
    yaw   -- heading, 0 = along +y, positive -- turning left (counter-
             clockwise when viewed from above);
    pitch -- elevation, 0 = horizon, positive -- up.

Mapping "servo angle -> camera orientation" (map_servo_to_camera):
    yaw   = -PAN_DIR  * (pan  - PAN_FORWARD_DEG)
    pitch = -TILT_DIR * (tilt - TILT_LEVEL_DEG)
The signs are chosen so that the closed loop converges: the controller shifts pan by
off_pan = PAN_DIR·(x − cx)·DEG_PER_PX_X, and exactly such a shift turns the camera
towards the target (target to the right of the center -> the camera turns right). The same
for tilt (frame y grows downwards: target below the center -> the camera goes down).
If the sign of PAN_DIR or TILT_DIR in config.py is changed, the mapping
changes along with it.
"""

import math

from .. import config

# ---- Servo angle mapping ----
# Taken from config.py (the controller uses them there too):
# PAN_FORWARD_DEG -- pan at which the camera looks along +y;
# TILT_LEVEL_DEG -- tilt at which the camera looks at the horizon. As on the real
# rig: 180° -- straight ahead, 90° -- at the zenith, 0° -- backwards (the angle decreases --
# the camera goes up). The camera does not go below the horizon: TILT_MAX = 180.
PAN_FORWARD_DEG = config.PAN_FORWARD_DEG
TILT_LEVEL_DEG = config.TILT_LEVEL_DEG
# Home position in the simulation: straight ahead at the horizon.
SIM_HOME = (PAN_FORWARD_DEG, TILT_LEVEL_DEG)

# ---- Rig geometry ----
PIVOT_HEIGHT_M = 1.2  # height of the camera center of rotation above the ground

# ---- Default values (CLI and GUI) ----
DEFAULT_FPS = 30.0
DEFAULT_RES = (640, 480)
DEFAULT_HFOV_DEG = 60.0
DEFAULT_DISTANCE_M = 8.0  # mean distance from the rig to the target
DEFAULT_SPEED_M_S = 2.0  # mean linear speed of the target, m/s (C1 does not use it)
DEFAULT_HEIGHT_M = 3.0  # height of the trajectory center above the ground
DEFAULT_TARGET_SIZE_M = 0.6  # span of the "drone" (from propeller to propeller)
DEFAULT_LATENCY_S = config.CAMERA_DELAY_S  # simulated camera latency
# Limits of the dynamic camera latency (SimParams.latency_profile != "const", tracker/sim/latency.py):
# as for a real USB camera in live runs (docs/REAL_CAMERA.md), center -- SimParams.latency_s.
DYN_LATENCY_MIN_S = 0.13
DYN_LATENCY_MAX_S = 0.24
DEFAULT_SCENARIO = "complex"
SCENARIOS = ("complex", "complex_front", "C1", "C2", "C3", "C4", "C5", "sweep", "overhead", "dome", "random")

# ---- Virtual servos (VirtualServoDriver) ----
VSERVO_RATE_HZ = 100.0  # simulation and measurement rate
VSERVO_DELAY_S = 0.03  # transport delay of a command (USB + MCU)
VSERVO_MAX_SPEED_DEG_S = 250.0  # as in the sketch: 1° every 4 ms
VSERVO_PARK_SPEED_DEG_S = 50.0  # slow motion (park), like PARK_DELAY_MS = 20
VSERVO_TAU_S = 0.05  # time constant of the first-order inertia
VSERVO_NOISE_DEG = 0.3  # std of the angle measurement noise

# ---- 360-відео (tracker/sim/panorama.py) ----
# Скільки пам'яті під кадри для повтору «туди-назад» (pingpong): назад відео грає з RAM;
# що не влізло -- декодується назад блоками з перемотуванням (повільніше).
VIDEO_CACHE_MB = 2048


def vfov_from_hfov(hfov_deg, width, height):
    """Vertical field of view of a pinhole camera with the same focal length."""
    return math.degrees(2 * math.atan(math.tan(math.radians(hfov_deg) / 2) * height / width))


# Values from config.py, to restore them for the real camera (the GUI may
# run the simulation and the real camera alternately in one process).
_CAMERA_DEFAULTS = {name: getattr(config, name) for name in (
    "FRAME_WIDTH", "FRAME_HEIGHT", "CAMERA_HFOV_DEG", "CAMERA_VFOV_DEG", "DEG_PER_PX_X", "DEG_PER_PX_Y")}


def restore_camera_config():
    """Restores in tracker.config the camera parameters set in config.py."""
    for name, value in _CAMERA_DEFAULTS.items():
        setattr(config, name, value)


def apply_camera_config(width, height, hfov_deg):
    """Writes the resolution and field of view of the virtual camera into tracker.config.

    Call BEFORE creating the detector, the controller and other components:
    PanTiltController reads DEG_PER_PX_X/Y from config on every step,
    while the default values in the constructors (frame_size) are read already
    at import -- so frame_size must be passed to the controller explicitly.
    VFOV is computed from the frame aspect ratio (pinhole), not set separately.
    """
    config.FRAME_WIDTH = int(width)
    config.FRAME_HEIGHT = int(height)
    config.CAMERA_HFOV_DEG = float(hfov_deg)
    config.CAMERA_VFOV_DEG = vfov_from_hfov(hfov_deg, width, height)
    config.DEG_PER_PX_X = config.CAMERA_HFOV_DEG / config.FRAME_WIDTH
    config.DEG_PER_PX_Y = config.CAMERA_VFOV_DEG / config.FRAME_HEIGHT


def map_servo_to_camera(pan, tilt):
    """Servo angles (0–180° scale) -> camera (yaw, pitch), degrees."""
    yaw = -config.PAN_DIR * (pan - PAN_FORWARD_DEG)
    pitch = -config.TILT_DIR * (tilt - TILT_LEVEL_DEG)
    return yaw, pitch


def map_camera_to_servo(yaw, pitch):
    """Inverse of map_servo_to_camera: (yaw, pitch) -> (pan, tilt)."""
    pan = PAN_FORWARD_DEG - config.PAN_DIR * yaw
    tilt = TILT_LEVEL_DEG - config.TILT_DIR * pitch
    return pan, tilt


def pivot_position():
    return (0.0, 0.0, PIVOT_HEIGHT_M)


def direction_to_yaw_pitch(dx, dy, dz):
    """Direction (world axes) -> (yaw, pitch) in degrees; atan2, no singularities."""
    yaw = math.degrees(math.atan2(-dx, dy))
    pitch = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return yaw, pitch
