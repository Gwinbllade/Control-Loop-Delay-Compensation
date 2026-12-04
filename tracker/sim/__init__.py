"""Video stream simulation for testing the tracker without a camera (and, optionally, without servos).

A virtual 3D scene is rendered in software (numpy + cv2) with the orientation
given by the servo angles. SimCamera replaces the USB camera in the regular
pipeline; VirtualServoDriver -- a servo model with potentiometers.
Axis convention and angle mapping -- tracker/sim/settings.py.
"""

from . import settings
from .render import Mesh, PinholeCamera, Renderer
from .scene import Scene
from .sim_camera import SimCamera, SimParams
from .trajectory import make_trajectory, reference_angles
from .virtual_driver import VirtualServoDriver

__all__ = ["settings", "Mesh", "PinholeCamera", "Renderer", "Scene", "SimCamera", "SimParams",
           "make_trajectory", "reference_angles", "VirtualServoDriver"]
