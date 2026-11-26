"""Регулятор pan-tilt: положення цілі в кадрі -> кути сервоприводів."""

import time
from typing import Optional

from .. import config
from ..models import Target
from .driver import ServoDriver


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def apply_deadzone(err, deadzone):
    """М'яка мертва зона: без стрибка керування на її межі."""
    if abs(err) <= deadzone:
        return 0.0
    return err - deadzone if err > 0 else err + deadzone


class PanTiltController:
    """Тягне камеру так, щоб ціль опинилася в центрі кадру.

    Нічого не знає про детекцію і прогноз -- отримує лише Target.
    """

    def __init__(self, driver: ServoDriver,
                 frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT),
                 home=(config.HOME_PAN, config.HOME_TILT)):
        self._driver = driver
        self._center_x = frame_size[0] / 2
        self._center_y = frame_size[1] / 2
        self._home = home
        self.pan, self.tilt = float(home[0]), float(home[1])
        self._last_time = None

    def home(self, wait=config.HOME_SETTLE_S):
        """Скидання в домашню позицію: щоразу стартуємо з того самого місця."""
        self.pan, self.tilt = float(self._home[0]), float(self._home[1])
        self._driver.move_to(self.pan, self.tilt, force=True)
        if wait:
            time.sleep(wait)
        self._last_time = None

    def update(self, target: Optional[Target], now: float):
        """Один крок регулятора. target=None -- тримаємо поточну позицію."""
        dt = 0.0 if self._last_time is None else min(now - self._last_time, config.MAX_DT_S)
        self._last_time = now

        if target is not None:
            err_x = apply_deadzone(target.x - self._center_x, config.DEADZONE_PX)
            err_y = apply_deadzone(target.y - self._center_y, config.DEADZONE_PX)

            # Похибка в градусах -> швидкість повороту (град/с) -> крок за dt.
            # Залежить від реального часу, а не від кількості кадрів.
            pan_speed = clamp(config.PAN_DIR * config.TRACK_GAIN * err_x * config.DEG_PER_PX_X,
                              -config.MAX_SPEED_DEG_S, config.MAX_SPEED_DEG_S)
            tilt_speed = clamp(config.TILT_DIR * config.TRACK_GAIN * err_y * config.DEG_PER_PX_Y,
                               -config.MAX_SPEED_DEG_S, config.MAX_SPEED_DEG_S)
            self.pan = clamp(self.pan + pan_speed * dt, config.PAN_MIN, config.PAN_MAX)
            self.tilt = clamp(self.tilt + tilt_speed * dt, config.TILT_MIN, config.TILT_MAX)

        self._driver.move_to(self.pan, self.tilt)
        return self.pan, self.tilt
