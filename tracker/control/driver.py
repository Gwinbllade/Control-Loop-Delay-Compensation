"""Драйвери сервоприводів: як фізично передати кути на pan-tilt."""

import time
from abc import ABC, abstractmethod

import serial

from .. import config


class ServoDriver(ABC):
    """Інтерфейс виконавчого механізму: отримує абсолютні кути в градусах."""

    @abstractmethod
    def move_to(self, pan: float, tilt: float, force: bool = False) -> None:
        """force=True -- відправити одразу, ігноруючи обмеження частоти."""

    @abstractmethod
    def close(self) -> None:
        ...


class SerialServoDriver(ServoDriver):
    """Arduino з pan_tilt_control.ino: рядки "<pan>,<tilt>\\n" по Serial."""

    def __init__(self, port, baud=config.SERIAL_BAUD, send_interval=config.SEND_INTERVAL_S):
        self._ser = serial.Serial(port, baud, timeout=1)
        time.sleep(config.SERIAL_BOOT_S)
        self._ser.reset_input_buffer()
        self._send_interval = send_interval
        self._last_send = 0.0
        self._last_sent = None  # останні відправлені кути, щоб не слати дублікати

    def move_to(self, pan, tilt, force=False):
        cmd = (round(pan), round(tilt))
        now = time.time()
        if not force and (cmd == self._last_sent or now - self._last_send < self._send_interval):
            return
        self._ser.write(f"{cmd[0]},{cmd[1]}\n".encode("ascii"))
        self._last_send = now
        self._last_sent = cmd

    def close(self):
        self._ser.flush()
        self._ser.close()
