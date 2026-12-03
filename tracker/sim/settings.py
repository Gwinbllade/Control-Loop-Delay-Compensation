"""Налаштування симуляції (віртуальна сцена і віртуальні серво).

Конвенція осей світу (права трійка, метри):
    x -- праворуч, y -- вперед (від установки в бік сцени), z -- вгору.
    Установка стоїть у початку координат, центр обертання камери --
    на висоті PIVOT_HEIGHT_M над землею. Оптичний центр камери збігається
    з центром обертання (зміщення об'єктива не моделюється).

Орієнтація камери -- два кути (у градусах):
    yaw   -- курс, 0 = вздовж +y, додатний -- поворот ліворуч (проти
             годинникової стрілки, якщо дивитися згори);
    pitch -- нахил, 0 = горизонт, додатний -- вгору.

Відображення "кут серво -> орієнтація камери" (map_servo_to_camera):
    yaw   = -PAN_DIR  * (pan  - PAN_FORWARD_DEG)
    pitch = -TILT_DIR * (tilt - TILT_LEVEL_DEG)
Знаки обрано так, щоб замкнений контур збігався: регулятор зсуває pan на
off_pan = PAN_DIR·(x − cx)·DEG_PER_PX_X, і саме такий зсув повертає камеру
до цілі (ціль праворуч від центру -> камера повертає праворуч). Те саме
для tilt (y кадру росте донизу: ціль нижче центру -> камера опускається).
Якщо змінити знак PAN_DIR чи TILT_DIR у config.py, відображення
зміниться разом із ним.
"""

import math

from .. import config

# ---- Відображення кутів серво ----
# Беруться з config.py (там їх використовує і регулятор):
# PAN_FORWARD_DEG -- pan, при якому камера дивиться вздовж +y;
# TILT_LEVEL_DEG -- tilt, при якому камера дивиться на горизонт. Як на реальній
# установці: 180° -- прямо вперед, 90° -- у зеніт, 0° -- назад (кут меншає --
# камера піднімається). Нижче горизонту камера не опускається: TILT_MAX = 180.
PAN_FORWARD_DEG = config.PAN_FORWARD_DEG
TILT_LEVEL_DEG = config.TILT_LEVEL_DEG
# Домашня позиція в симуляції: прямо вперед на горизонт.
SIM_HOME = (PAN_FORWARD_DEG, TILT_LEVEL_DEG)

# ---- Геометрія установки ----
PIVOT_HEIGHT_M = 1.2  # висота центру обертання камери над землею

# ---- Значення за замовчуванням (CLI і GUI) ----
DEFAULT_FPS = 30.0
DEFAULT_RES = (640, 480)
DEFAULT_HFOV_DEG = 60.0
DEFAULT_DISTANCE_M = 8.0  # середня відстань від установки до цілі
DEFAULT_SPEED_M_S = 2.0  # середня лінійна швидкість цілі, м/с (C1 її не використовує)
DEFAULT_HEIGHT_M = 3.0  # висота центру траєкторії над землею
DEFAULT_TARGET_SIZE_M = 0.6  # розмах "дрона" (від пропелера до пропелера)
DEFAULT_LATENCY_S = config.CAMERA_DELAY_S  # імітована затримка камери
# Межі динамічної затримки камери (SimParams.latency_profile != "const", tracker/sim/latency.py):
# як у справжньої USB-камери за живими прогонами (docs/REAL_CAMERA.md), центр -- SimParams.latency_s.
DYN_LATENCY_MIN_S = 0.13
DYN_LATENCY_MAX_S = 0.24
DEFAULT_SCENARIO = "complex"
SCENARIOS = ("complex", "complex_front", "C1", "C2", "C3", "C4", "C5", "sweep", "overhead", "dome", "random")

# ---- Віртуальні серво (VirtualServoDriver) ----
VSERVO_RATE_HZ = 100.0  # частота моделювання і вимірювань
VSERVO_DELAY_S = 0.03  # транспортна затримка команди (USB + MCU)
VSERVO_MAX_SPEED_DEG_S = 250.0  # як у скетчі: 1° кожні 4 мс
VSERVO_PARK_SPEED_DEG_S = 50.0  # повільний рух (park), як PARK_DELAY_MS = 20
VSERVO_TAU_S = 0.05  # стала часу інерції першого порядку
VSERVO_NOISE_DEG = 0.3  # СКВ шуму вимірювання кута


def vfov_from_hfov(hfov_deg, width, height):
    """Вертикальний кут огляду пінхол-камери з тією ж фокусною відстанню."""
    return math.degrees(2 * math.atan(math.tan(math.radians(hfov_deg) / 2) * height / width))


# Значення з config.py, щоб повернути їх для реальної камери (GUI може
# запускати то симуляцію, то реальну камеру в одному процесі).
_CAMERA_DEFAULTS = {name: getattr(config, name) for name in (
    "FRAME_WIDTH", "FRAME_HEIGHT", "CAMERA_HFOV_DEG", "CAMERA_VFOV_DEG", "DEG_PER_PX_X", "DEG_PER_PX_Y")}


def restore_camera_config():
    """Повертає в tracker.config параметри камери, задані в config.py."""
    for name, value in _CAMERA_DEFAULTS.items():
        setattr(config, name, value)


def apply_camera_config(width, height, hfov_deg):
    """Записує роздільність і кут огляду віртуальної камери в tracker.config.

    Викликати ДО створення детектора, контролера та інших компонентів:
    PanTiltController читає DEG_PER_PX_X/Y з config під час кожного кроку,
    а значення за замовчуванням у конструкторах (frame_size) зчитуються ще
    при імпорті -- тому frame_size контролеру треба передавати явно.
    VFOV рахується з пропорції кадру (пінхол), а не задається окремо.
    """
    config.FRAME_WIDTH = int(width)
    config.FRAME_HEIGHT = int(height)
    config.CAMERA_HFOV_DEG = float(hfov_deg)
    config.CAMERA_VFOV_DEG = vfov_from_hfov(hfov_deg, width, height)
    config.DEG_PER_PX_X = config.CAMERA_HFOV_DEG / config.FRAME_WIDTH
    config.DEG_PER_PX_Y = config.CAMERA_VFOV_DEG / config.FRAME_HEIGHT


def map_servo_to_camera(pan, tilt):
    """Кути серво (шкала 0–180°) -> (yaw, pitch) камери, градуси."""
    yaw = -config.PAN_DIR * (pan - PAN_FORWARD_DEG)
    pitch = -config.TILT_DIR * (tilt - TILT_LEVEL_DEG)
    return yaw, pitch


def map_camera_to_servo(yaw, pitch):
    """Обернене до map_servo_to_camera: (yaw, pitch) -> (pan, tilt)."""
    pan = PAN_FORWARD_DEG - config.PAN_DIR * yaw
    tilt = TILT_LEVEL_DEG - config.TILT_DIR * pitch
    return pan, tilt


def pivot_position():
    return (0.0, 0.0, PIVOT_HEIGHT_M)


def direction_to_yaw_pitch(dx, dy, dz):
    """Напрям (світові осі) -> (yaw, pitch) у градусах; atan2, без особливостей."""
    yaw = math.degrees(math.atan2(-dx, dy))
    pitch = math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return yaw, pitch
