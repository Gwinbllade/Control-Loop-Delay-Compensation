"""Conversions "frame pixel ↔ servo angle", shared by the controller, logging and predictors.

Angles are on the servo scale (°, 0–180). Target offset from the frame center in angles:
    alpha = PAN_DIR  · (u − W/2) · DEG_PER_PX_X · pan_scale(tilt)
    beta  = TILT_DIR · (v − H/2) · DEG_PER_PX_Y
Absolute target angle phi = theta + (alpha, beta), where theta is the camera angle at
the moment of capture. The conversion is linear (FOV / width), without atan -- the same
as in the controller (at the frame edge the error is a few percent).

DEG_PER_PX_* are read from config on every call: the simulation changes them
(settings.apply_camera_config) after import.
"""

import math

from . import config


def pan_scale(tilt):
    """How many degrees of pan are needed per 1° of horizontal target shift in the frame, signed.

    A pan rotation by Δ shifts the image by Δ·cos(elevation), where the elevation is the camera
    angle from the horizon: tilt − TILT_LEVEL_DEG. Near the zenith pan barely
    shifts the image, and past the zenith (the camera looks backwards "upside down")
    it shifts it in the opposite direction. So the offset in the frame is divided by
    cos(elevation); |cos| is bounded from below by PAN_TILT_COS_MIN (near the zenith --
    a singularity).
    """
    c = math.cos(math.radians(tilt - config.TILT_LEVEL_DEG))
    if abs(c) < config.PAN_TILT_COS_MIN:
        c = math.copysign(config.PAN_TILT_COS_MIN, c)
    return 1.0 / c


def _center(frame_size):
    w, h = frame_size or (config.FRAME_WIDTH, config.FRAME_HEIGHT)
    return w / 2, h / 2


def pixel_offset_to_angles(dx, dy, tilt):
    """Offset from the frame center (px) -> (alpha, beta), ° on the servo scale."""
    alpha = config.PAN_DIR * dx * config.DEG_PER_PX_X * pan_scale(tilt)
    beta = config.TILT_DIR * dy * config.DEG_PER_PX_Y
    return alpha, beta


def pixel_to_angles(u, v, tilt, frame_size=None):
    """Frame point (u, v) -> (alpha, beta) relative to the optical axis, °."""
    cx, cy = _center(frame_size)
    return pixel_offset_to_angles(u - cx, v - cy, tilt)


def angles_to_pixel(alpha, beta, tilt, frame_size=None):
    """Inverse of pixel_to_angles: (alpha, beta), ° -> frame point (u, v), px."""
    cx, cy = _center(frame_size)
    u = cx + alpha / (config.PAN_DIR * config.DEG_PER_PX_X * pan_scale(tilt))
    v = cy + beta / (config.TILT_DIR * config.DEG_PER_PX_Y)
    return u, v


def absolute_angles(u, v, theta, frame_size=None):
    """Absolute target angle phi = theta + (alpha, beta) from a frame point and the camera angle theta."""
    alpha, beta = pixel_to_angles(u, v, theta[1], frame_size)
    return theta[0] + alpha, theta[1] + beta


def absolute_to_pixel(phi, theta, frame_size=None):
    """Where in a frame taken with camera angle theta the direction phi is seen (inverse of absolute_angles)."""
    return angles_to_pixel(phi[0] - theta[0], phi[1] - theta[1], theta[1], frame_size)
