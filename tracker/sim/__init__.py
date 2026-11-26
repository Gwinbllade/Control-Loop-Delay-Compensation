"""Симуляція відеопотоку для перевірки трекера без камери (і, за бажанням, без серво).

Віртуальна 3D-сцена рендериться програмно (numpy + cv2) з орієнтацією,
яку задають кути серво. SimCamera підміняє USB-камеру в звичайному
конвеєрі; VirtualServoDriver -- модель серво з потенціометрами.
Конвенція осей і відображення кутів -- tracker/sim/settings.py.
"""

from . import settings
from .render import Mesh, PinholeCamera, Renderer
from .scene import Scene
from .sim_camera import SimCamera, SimParams
from .trajectory import make_trajectory, reference_angles
from .virtual_driver import VirtualServoDriver

__all__ = ["settings", "Mesh", "PinholeCamera", "Renderer", "Scene", "SimCamera", "SimParams",
           "make_trajectory", "reference_angles", "VirtualServoDriver"]
