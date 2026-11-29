"""Перетворення «піксель кадру ↔ кут серво», спільні для регулятора, логування і предикторів.

Кути -- у шкалі серво (°, 0–180). Зміщення цілі від центру кадру в кутах:
    alpha = PAN_DIR  · (u − W/2) · DEG_PER_PX_X · pan_scale(tilt)
    beta  = TILT_DIR · (v − H/2) · DEG_PER_PX_Y
Абсолютний кут цілі phi = theta + (alpha, beta), де theta -- кут камери в
момент зйомки. Перерахунок лінійний (FOV / ширина), без atan -- так само,
як у регуляторі (на краю кадру похибка кілька відсотків).

DEG_PER_PX_* читаються з config на кожному виклику: симуляція змінює їх
(settings.apply_camera_config) після імпорту.
"""

import math

from . import config


def pan_scale(tilt):
    """Скільки градусів pan треба на 1° зсуву цілі в кадрі по горизонталі, зі знаком.

    Поворот pan на Δ зсуває картинку на Δ·cos(нахилу), де нахил -- кут
    камери від горизонту: tilt − TILT_LEVEL_DEG. Біля зеніту pan майже не
    зсуває картинку, а за зенітом (камера дивиться назад «догори ногами»)
    зсуває її у протилежний бік. Тому зміщення в кадрі ділиться на
    cos(нахилу); |cos| обмежено знизу PAN_TILT_COS_MIN (біля зеніту --
    сингулярність).
    """
    c = math.cos(math.radians(tilt - config.TILT_LEVEL_DEG))
    if abs(c) < config.PAN_TILT_COS_MIN:
        c = math.copysign(config.PAN_TILT_COS_MIN, c)
    return 1.0 / c


def _center(frame_size):
    w, h = frame_size or (config.FRAME_WIDTH, config.FRAME_HEIGHT)
    return w / 2, h / 2


def pixel_offset_to_angles(dx, dy, tilt):
    """Зміщення від центру кадру (px) -> (alpha, beta), ° у шкалі серво."""
    alpha = config.PAN_DIR * dx * config.DEG_PER_PX_X * pan_scale(tilt)
    beta = config.TILT_DIR * dy * config.DEG_PER_PX_Y
    return alpha, beta


def pixel_to_angles(u, v, tilt, frame_size=None):
    """Точка кадру (u, v) -> (alpha, beta) відносно оптичної осі, °."""
    cx, cy = _center(frame_size)
    return pixel_offset_to_angles(u - cx, v - cy, tilt)


def angles_to_pixel(alpha, beta, tilt, frame_size=None):
    """Обернене до pixel_to_angles: (alpha, beta), ° -> точка кадру (u, v), px."""
    cx, cy = _center(frame_size)
    u = cx + alpha / (config.PAN_DIR * config.DEG_PER_PX_X * pan_scale(tilt))
    v = cy + beta / (config.TILT_DIR * config.DEG_PER_PX_Y)
    return u, v


def absolute_angles(u, v, theta, frame_size=None):
    """Абсолютний кут цілі phi = theta + (alpha, beta) за точкою кадру і кутом камери theta."""
    alpha, beta = pixel_to_angles(u, v, theta[1], frame_size)
    return theta[0] + alpha, theta[1] + beta


def absolute_to_pixel(phi, theta, frame_size=None):
    """Де в кадрі, знятому з кутом камери theta, видно напрям phi (обернене до absolute_angles)."""
    return angles_to_pixel(phi[0] - theta[0], phi[1] - theta[1], theta[1], frame_size)
