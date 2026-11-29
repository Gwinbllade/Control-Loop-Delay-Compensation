"""Віртуальна сцена: земля, будівлі, ялинки, стовпи, ціль-"дрон" і модель установки.

Осі світу -- див. tracker/sim/settings.py (x праворуч, y вперед, z вгору).
Установка стоїть у (0, 0); траєкторії цілі проходять перед нею (y > 0)
на відстані ~5–15 м, тому декорації розставлено далі (від ~25 м) або
збоку й позаду, щоб вони не затуляли ціль.

Кольори (BGR) обрано так, щоб жоден, навіть після затінення і змішування
на згладжених краях, не потрапив у червоний діапазон детектора
(config.RED_HSV_RANGES: H 0–10 і 170–180, S ≥ 120, V ≥ 70): у сцені лише
сіро-сині, зелені, бежеві і коричневий (H ≈ 15–16, тобто 30–32° за
звичайною шкалою) кольори. Червоний -- тільки корпус цілі.
"""

import math

import numpy as np

from .render import Ground, Mesh, basis
from . import settings

# ---- Кольори BGR ----
GROUND_COLOR = (118, 178, 160)  # світла оливково-зелена
GRID_COLOR = (92, 146, 128)  # темніша сітка
BUILDING_COLORS = [(150, 136, 122), (168, 152, 136), (140, 130, 120), (178, 162, 146), (158, 140, 120)]
TREE_COLORS = [(60, 120, 50), (70, 135, 60), (55, 110, 48)]
TRUNK_COLOR = (50, 80, 110)  # коричневий: H = 15 (OpenCV), поза діапазоном 0–10
POLE_COLOR = (170, 200, 215)  # бежевий
TARGET_RED = (40, 40, 220)
# Корпуси відволікачів (trajectory.DistractorSpec.shade). Усі в RED_HSV_RANGES, і після
# затінення ×0.55 теж (V ≥ 88): red -- як у цілі (H = 0), crimson -- BGR (70, 25, 200):
# H ≈ 172, S ≈ 223; scarlet -- (30, 60, 230): H ≈ 4; maroon -- темніший (40, 30, 165): H ≈ 178.
DISTRACTOR_COLORS = {"red": TARGET_RED, "crimson": (70, 25, 200), "scarlet": (30, 60, 230),
                     "maroon": (40, 30, 165)}
PROP_WHITE = (245, 245, 245)
ARM_GRAY = (70, 70, 70)
RIG_DARK = (55, 52, 50)
RIG_GRAY = (120, 118, 115)
RIG_BODY = (80, 78, 75)
RIG_BLUE = (215, 130, 40)


# ---- Примітиви (опуклі тіла, нормалі орієнтує Mesh) ----
def box(lo, hi, color):
    """Осьовий брус між кутами lo і hi."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    return Mesh(v, faces, [color])


def box_c(size, color, center=(0.0, 0.0, 0.0)):
    sx, sy, sz = (s / 2 for s in size)
    cx, cy, cz = center
    return box((cx - sx, cy - sy, cz - sz), (cx + sx, cy + sy, cz + sz), color)


def prism(center, radius, height, n, color, cap_color=None):
    """Правильна n-кутна призма (циліндр), center -- центр нижньої основи."""
    cx, cy, cz = center
    ang = [2 * math.pi * i / n for i in range(n)]
    v = [(cx + radius * math.cos(a), cy + radius * math.sin(a), cz) for a in ang]
    v += [(cx + radius * math.cos(a), cy + radius * math.sin(a), cz + height) for a in ang]
    faces = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    faces += [list(range(n)), list(range(n, 2 * n))]
    cap = color if cap_color is None else cap_color
    return Mesh(v, faces, [color] * n + [cap, cap])


def cone(center, radius, height, n, color):
    cx, cy, cz = center
    ang = [2 * math.pi * i / n for i in range(n)]
    v = [(cx + radius * math.cos(a), cy + radius * math.sin(a), cz) for a in ang]
    v.append((cx, cy, cz + height))
    faces = [[i, (i + 1) % n, n] for i in range(n)] + [list(range(n))]
    return Mesh(v, faces, [color])


def disc(center, radius, n, color):
    """Тонкий горизонтальний диск, видимий з обох боків."""
    cx, cy, cz = center
    v = [(cx + radius * math.cos(2 * math.pi * i / n), cy + radius * math.sin(2 * math.pi * i / n), cz)
         for i in range(n)]
    return Mesh(v, [list(range(n))], [color], two_sided=True)


def rot_z(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def camera_rotation(yaw, pitch):
    """Локальні осі тіла (x праворуч, y вперед, z вгору) -> світ для орієнтації (yaw, pitch)."""
    r, u, d = basis(yaw, pitch)
    return np.stack([r, d, u], axis=1)


def tree(x, y, height, radius, color):
    trunk_h = height * 0.25
    return [prism((x, y, 0.0), radius * 0.15, trunk_h, 6, TRUNK_COLOR),
            cone((x, y, trunk_h), radius, height - trunk_h, 10, color)]


def pole(x, y, height):
    return box((x - 0.1, y - 0.1, 0.0), (x + 0.1, y + 0.1, height), POLE_COLOR)


# ---- Декорації ----
_BUILDINGS = [  # (x0, y0, x1, y1, висота)
    (-42, 55, -26, 70, 18), (-18, 72, -4, 84, 28), (4, 62, 20, 76, 14), (28, 50, 44, 63, 22),
    (56, 18, 70, 34, 12), (-72, 14, -56, 30, 16), (-10, -62, 10, -46, 20), (30, -42, 46, -30, 10),
    (-48, -40, -34, -26, 13), (60, 70, 78, 86, 32),
]
_TREES = [  # (x, y, висота, радіус)
    (-30, 38, 7.0, 2.2), (-18, 42, 6.0, 1.8), (-6, 45, 8.0, 2.4), (8, 40, 6.5, 2.0), (20, 44, 7.5, 2.3),
    (34, 36, 6.0, 1.9), (-44, 30, 7.0, 2.1), (46, 26, 8.0, 2.5),
    (-16, 2, 5.0, 1.6), (17, -3, 5.5, 1.7), (-14, -12, 6.0, 1.9), (12, -16, 4.5, 1.5), (0, -22, 6.5, 2.0),
]
_POLES = [(-9, 27, 6.0), (11, 31, 6.0), (24, 22, 5.0), (-23, 18, 5.0), (-30, -8, 6.0), (28, 4, 5.5)]


class Scene:
    """Статична частина сцени (злита в один набір масивів) і земля."""

    def __init__(self):
        meshes = []
        for i, (x0, y0, x1, y1, h) in enumerate(_BUILDINGS):
            meshes.append(box((x0, y0, 0.0), (x1, y1, h), BUILDING_COLORS[i % len(BUILDING_COLORS)]))
        for i, (x, y, h, r) in enumerate(_TREES):
            meshes.extend(tree(x, y, h, r, TREE_COLORS[i % len(TREE_COLORS)]))
        for x, y, h in _POLES:
            meshes.append(pole(x, y, h))
        self.static = Mesh.merge(meshes)
        self.ground = Ground(GROUND_COLOR, GRID_COLOR)


def drone_mesh(size, body=TARGET_RED):
    """Ціль: червоний корпус, темні промені, білі пропелери. size -- розмах, м.

    body -- колір корпусу BGR (відволікачі можуть мати інший відтінок червоного).

    Локальні осі -- як світові; центр корпусу в (0, 0, 0).
    """
    s = float(size)
    parts = [box_c((0.45 * s, 0.45 * s, 0.30 * s), body),
             box_c((0.30 * s, 0.30 * s, 0.10 * s), body, (0, 0, 0.19 * s))]
    arm = 0.36 * s  # відстань від центру до осі пропелера
    for k in range(4):
        rot = rot_z(45 + 90 * k)
        parts.append(box_c((0.06 * s, arm, 0.05 * s), ARM_GRAY, (0, arm / 2, 0.05 * s)).transformed(rot))
        a = math.radians(45 + 90 * k)
        px, py = -arm * math.sin(a), arm * math.cos(a)
        parts.append(prism((px, py, 0.04 * s), 0.04 * s, 0.07 * s, 6, ARM_GRAY))
        parts.append(disc((px, py, 0.12 * s), 0.15 * s, 12, PROP_WHITE))
    return parts


def rig_meshes(yaw, pitch, scale=1.6):
    """Установка для оглядової сцени: основа, стійка, корпус камери з синім акцентом.

    Корпус повернуто на (yaw, pitch) навколо центру обертання. scale --
    збільшення головки й основи лише для наочності (центр обертання на місці).
    """
    h = settings.PIVOT_HEIGHT_M
    parts = [prism((0, 0, 0), 0.38 * scale, 0.07, 24, RIG_DARK),
             prism((0, 0, 0.07), 0.05 * scale, h - 0.07 - 0.1 * scale, 8, RIG_GRAY)]
    pan_rot = camera_rotation(yaw, 0.0) * scale
    head = [box_c((0.18, 0.10, 0.06), RIG_DARK, (0, 0, -0.08)),
            box_c((0.03, 0.08, 0.16), RIG_DARK, (-0.11, 0, 0.0)),
            box_c((0.03, 0.08, 0.16), RIG_DARK, (0.11, 0, 0.0))]
    pivot = np.array(settings.pivot_position())
    parts += [m.transformed(pan_rot, pivot) for m in head]
    cam_rot = camera_rotation(yaw, pitch) * scale
    body = [box_c((0.16, 0.24, 0.13), RIG_BODY),
            box_c((0.17, 0.05, 0.14), RIG_BLUE, (0, -0.04, 0)),
            box_c((0.165, 0.10, 0.02), RIG_BLUE, (0, 0.02, 0.07)),
            box_c((0.10, 0.03, 0.10), RIG_BLUE, (0, 0.135, 0)),
            box_c((0.06, 0.012, 0.06), (40, 30, 25), (0, 0.155, 0))]
    parts += [m.transformed(cam_rot, pivot) for m in body]
    return parts
