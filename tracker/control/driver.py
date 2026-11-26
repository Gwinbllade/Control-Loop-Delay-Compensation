"""Драйвери сервоприводів: як фізично передати кути на pan-tilt."""

import math
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from typing import Optional, Tuple

import serial

from .. import config


class ServoDriver(ABC):
    """Інтерфейс виконавчого механізму: отримує абсолютні кути в градусах."""

    @abstractmethod
    def move_to(self, pan: float, tilt: float, force: bool = False) -> None:
        """force=True -- відправити одразу, ігноруючи обмеження частоти."""

    def park(self, pan: float, tilt: float) -> None:
        """Повільний рух у задане положення (домашня позиція, вихід).

        Драйвер, який не вміє рухатися повільно, просто надсилає кути одразу.
        """
        self.move_to(pan, tilt, force=True)

    def angles_at(self, t: float) -> Optional[Tuple[float, float]]:
        """Виміряні кути (pan, tilt) на момент t (час time.time()).

        None -- зворотного зв'язку немає, тоді контролер вважає, що серво
        вже в заданих кутах. Драйвер без датчиків цей метод не перевизначає.
        """
        return None

    @abstractmethod
    def close(self) -> None:
        ...


class SerialServoDriver(ServoDriver):
    """Arduino з pan_tilt_control.ino: рядки "<pan>,<tilt>\\n" по Serial.

    У фоновому потоці читає з Arduino виміряні кути ("A <pan>,<tilt>")
    і тримає їх історію за останні FEEDBACK_HISTORY_S секунд.
    """

    def __init__(self, port, baud=config.SERIAL_BAUD, send_interval=config.SEND_INTERVAL_S,
                 feedback=config.FEEDBACK_ENABLED):
        self._ser = serial.Serial(port, baud, timeout=0.05)
        self._send_interval = send_interval
        self._last_send = 0.0
        self._last_sent = None  # останні відправлені кути, щоб не слати дублікати

        self._lock = threading.Lock()
        self._history = deque()  # (час отримання, pan, tilt)
        self._ready = threading.Event()
        self._cal_done = threading.Event()
        self.calibrated = False  # чи є на Arduino калібрування потенціометрів

        self._running = True
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        # Відкриття порту перезавантажує Arduino -- чекаємо, поки скетч стартує.
        if not self._ready.wait(config.SERIAL_BOOT_TIMEOUT_S):
            print("Arduino не надіслала READY: перевірте, що залито pan_tilt_control.ino.")
        if feedback:
            self._send_line("F1")

    def move_to(self, pan, tilt, force=False):
        cmd = (round(pan), round(tilt))
        now = time.time()
        if not force and (cmd == self._last_sent or now - self._last_send < self._send_interval):
            return
        self._send_line(f"{cmd[0]},{cmd[1]}")
        self._last_send = now
        self._last_sent = cmd

    def park(self, pan, tilt):
        cmd = (round(pan), round(tilt))
        self._send_line(f"P{cmd[0]},{cmd[1]}")
        # Ті самі кути звичайною командою не надсилаємо: вона перемкнула б
        # Arduino на швидкий рух посеред паркування.
        self._last_send = time.time()
        self._last_sent = cmd

    def calibrate(self, timeout=config.CALIBRATION_TIMEOUT_S):
        """Калібрування потенціометрів на Arduino. Серво по черзі проходять свої межі.

        Повертає True, якщо калібрування вдалося і збережене в EEPROM.
        """
        self._cal_done.clear()
        self._send_line("K")
        if not self._cal_done.wait(timeout):
            raise RuntimeError("Arduino не завершила калібрування.")
        # Після калібрування Arduino сама їде додому -- наступну команду треба надіслати.
        self._last_sent = None
        return self.calibrated

    def angles_at(self, t):
        with self._lock:
            samples = list(self._history)
        if not samples or time.time() - samples[-1][0] > config.FEEDBACK_TIMEOUT_S:
            return None
        if t >= samples[-1][0]:
            return samples[-1][1], samples[-1][2]
        if t <= samples[0][0]:
            return samples[0][1], samples[0][2]
        # Лінійна інтерполяція між двома сусідніми вимірюваннями.
        for i in range(len(samples) - 1, 0, -1):
            t0, pan0, tilt0 = samples[i - 1]
            if t0 <= t:
                t1, pan1, tilt1 = samples[i]
                k = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
                return pan0 + k * (pan1 - pan0), tilt0 + k * (tilt1 - tilt0)
        return None

    def close(self):
        self._running = False
        self._reader.join(timeout=1.0)
        self._ser.flush()
        self._ser.close()

    @staticmethod
    def _check_limits(line):
        """Порівнює межі кутів зі скетча (рядок READY) з config.py."""
        expected = {"PAN": (config.PAN_MIN, config.PAN_MAX),
                    "TILT": (config.TILT_MIN, config.TILT_MAX)}
        for token in line.split()[1:]:
            name, _, value = token.partition("=")
            if name not in expected:
                continue
            try:
                lo, hi = (int(v) for v in value.split("-"))
            except ValueError:
                continue
            if (lo, hi) != expected[name]:
                print(f"Увага: межі {name} у скетчі {lo}..{hi}°, а в config.py "
                      f"{expected[name][0]}..{expected[name][1]}°. Зробіть їх однаковими.")

    def _send_line(self, line):
        self._ser.write(f"{line}\n".encode("ascii"))

    def _read_loop(self):
        buf = b""
        while self._running:
            try:
                data = self._ser.read(self._ser.in_waiting or 1)
            except serial.SerialException:
                break
            if not data:
                continue
            now = time.time()
            *lines, buf = (buf + data).split(b"\n")
            if len(buf) > 1024:  # сміття без кінця рядка
                buf = b""
            for raw in lines:
                self._handle_line(raw.decode("utf-8", "replace").strip(), now)

    def _handle_line(self, line, now):
        if line.startswith("A "):
            try:
                pan, tilt = (float(v) for v in line[2:].split(","))
            except ValueError:
                return  # спотворений рядок
            if not (math.isfinite(pan) and math.isfinite(tilt)):
                return
            with self._lock:
                self._history.append((now, pan, tilt))
                while now - self._history[0][0] > config.FEEDBACK_HISTORY_S:
                    self._history.popleft()
            return

        if line:
            print(f"[Arduino] {line}")
        if line.startswith("READY"):
            self.calibrated = "CAL=1" in line.split()
            self._check_limits(line)
            self._ready.set()
        elif line in ("CAL OK", "CAL FAIL"):
            self.calibrated = line == "CAL OK"
            self._cal_done.set()
