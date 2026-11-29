"""Драйвери сервоприводів: як фізично передати кути на pan-tilt."""

import math
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from typing import Optional, Tuple

import serial

from .. import clock, config
from .clocksync import ClockSync
from .glitch import AngleGate


class ServoDriver(ABC):
    """Інтерфейс виконавчого механізму: отримує абсолютні кути в градусах.

    Необов'язкові атрибути для логування (див. tracker/runlog):
      sample_listener(dict) -- кожне вимірювання кутів (рядок servo.csv);
      echo_listener(cmd_id, t_mcu_us, t_cmd_mcu) -- команда дійшла до МК;
      event_listener(type, details) -- події драйвера (serial_timeout).
    Слухачі викликаються з фонового потоку драйвера.
    """

    sample_listener = None
    echo_listener = None
    event_listener = None

    @abstractmethod
    def move_to(self, pan: float, tilt: float, force: bool = False):
        """force=True -- відправити одразу, ігноруючи обмеження частоти.

        Може повернути (sent, t_sent, cmd_id): чи команду надіслано, коли
        (clock.now()) і її номер для echo. None -- драйвер цього не повідомляє.
        """

    def park(self, pan: float, tilt: float) -> None:
        """Повільний рух у задане положення (домашня позиція, вихід).

        Драйвер, який не вміє рухатися повільно, просто надсилає кути одразу.
        """
        self.move_to(pan, tilt, force=True)

    def angles_at(self, t: float) -> Optional[Tuple[float, float]]:
        """Виміряні кути (pan, tilt) на момент t (час clock.now()).

        None -- зворотного зв'язку немає, тоді контролер вважає, що серво
        вже в заданих кутах. Драйвер без датчиків цей метод не перевизначає.
        """
        return None

    @abstractmethod
    def close(self) -> None:
        ...


def _notify(listener, *args):
    """Виклик слухача логування: його помилка не повинна зупинити драйвер."""
    if listener is None:
        return
    try:
        listener(*args)
    except Exception as exc:  # noqa: BLE001 -- лог не важливіший за керування
        print(f"Помилка слухача драйвера: {exc}")


def _float(text):
    value = float(text)
    return value if math.isfinite(value) else None


class SerialServoDriver(ServoDriver):
    """Arduino з pan_tilt_control.ino: рядки "<pan>,<tilt>#<id>\\n" по Serial.

    У фоновому потоці читає з Arduino вимірювання ("A ...") і тримає
    історію виміряних кутів за останні FEEDBACK_HISTORY_S секунд, а також
    синхронізує годинник Arduino з годинником ПК (запити "T").
    """

    def __init__(self, port, baud=config.SERIAL_BAUD, send_interval=config.SEND_INTERVAL_S,
                 feedback=config.FEEDBACK_ENABLED):
        self._ser = serial.Serial(port, baud, timeout=0.05)
        self._send_interval = send_interval
        self._last_send = 0.0
        self._last_sent = None  # останні відправлені кути, щоб не слати дублікати
        self._cmd_id = 0

        self._lock = threading.Lock()
        self._write_lock = threading.Lock()  # пишуть і основний потік, і потік читання (T)
        self._history = deque()  # (час отримання, pan, tilt)
        self._ready = threading.Event()
        self._cal_done = threading.Event()
        self.calibrated = False  # чи є на Arduino калібрування потенціометрів
        # Домашня позиція зі скетча (HOME_PAN/HOME_TILT, поле HOME= рядка READY) або
        # None (стара прошивка) -- тоді build_pipeline бере config.HOME_PAN/HOME_TILT.
        self.home = None
        # Фільтр глітчів потенціометрів (glitch.py): історія для angles_at -- з відфільтрованих кутів.
        self._gates = (AngleGate(), AngleGate()) if config.FEEDBACK_GLITCH_FILTER else None

        self.sync = ClockSync(baud)
        self._sync_seq = 0
        self._sync_pending = {}  # seq -> (час надсилання, довжина запиту, байт)
        self._last_sync = 0.0
        self._last_sample = None  # час останнього рядка A (для події serial_timeout)
        self._timed_out = False

        self._running = True
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        # Відкриття порту перезавантажує Arduino -- чекаємо, поки скетч стартує.
        if not self._ready.wait(config.SERIAL_BOOT_TIMEOUT_S):
            print("Arduino не надіслала READY: перевірте, що залито pan_tilt_control.ino.")
        self._initial_sync()
        if feedback:
            self._send_line("F1")

    def _initial_sync(self):
        """Серія запитів часу на старті: дає зсув одразу, а дрейф -- з періодичних запитів."""
        for _ in range(config.CLOCK_SYNC_INITIAL):
            self._request_time()
            time.sleep(0.01)
        time.sleep(0.1)
        if not self.sync.ready:
            print("Arduino не відповіла на запит часу (T): мабуть, старий скетч. "
                  "Час МК у servo.csv не буде переведено в час ПК.")

    def _next_id(self):
        self._cmd_id = (self._cmd_id + 1) % 100000
        return self._cmd_id

    def move_to(self, pan, tilt, force=False):
        cmd = (round(pan), round(tilt))
        now = clock.now()
        if not force and (cmd == self._last_sent or now - self._last_send < self._send_interval):
            return False, None, None
        cmd_id = self._next_id()
        t_sent = self._send_line(f"{cmd[0]},{cmd[1]}#{cmd_id}")
        self._last_send = now
        self._last_sent = cmd
        return True, t_sent, cmd_id

    def park(self, pan, tilt):
        cmd = (round(pan), round(tilt))
        self._send_line(f"P{cmd[0]},{cmd[1]}#{self._next_id()}")
        # Ті самі кути звичайною командою не надсилаємо: вона перемкнула б
        # Arduino на швидкий рух посеред паркування.
        self._last_send = clock.now()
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
        if not samples or clock.now() - samples[-1][0] > config.FEEDBACK_TIMEOUT_S:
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

    @staticmethod
    def _parse_home(line):
        """HOME=<pan>,<tilt> з рядка READY -> (pan, tilt) або None, якщо поля немає чи воно спотворене."""
        for token in line.split()[1:]:
            name, _, value = token.partition("=")
            if name != "HOME":
                continue
            try:
                pan, tilt = (int(v) for v in value.split(","))
            except ValueError:
                return None
            if not (config.PAN_MIN <= pan <= config.PAN_MAX and config.TILT_MIN <= tilt <= config.TILT_MAX):
                print(f"Увага: домашня позиція скетча {pan}/{tilt}° поза межами config.py -- не використовую.")
                return None
            return pan, tilt
        return None

    def _send_line(self, line):
        """Надсилає рядок і повертає clock.now() після передачі в порт."""
        data = f"{line}\n".encode("ascii")
        with self._write_lock:
            self._ser.write(data)
            return clock.now()

    def _request_time(self):
        self._sync_seq = (self._sync_seq + 1) % 1000
        line = f"T{self._sync_seq}"
        # Час надсилання беремо перед write: запит іде одразу за ним.
        with self._write_lock:
            t_send = clock.now()
            self._ser.write(f"{line}\n".encode("ascii"))
        if len(self._sync_pending) > 50:  # відповіді, що не прийшли (старий скетч)
            self._sync_pending.clear()
        self._sync_pending[self._sync_seq] = (t_send, len(line) + 1)
        self._last_sync = t_send

    def _read_loop(self):
        buf = b""
        while self._running:
            try:
                data = self._ser.read(self._ser.in_waiting or 1)
            except serial.SerialException:
                break
            now = clock.now()
            self._periodic(now)
            if not data:
                continue
            *lines, buf = (buf + data).split(b"\n")
            if len(buf) > 1024:  # сміття без кінця рядка
                buf = b""
            for raw in lines:
                self._handle_line(raw.decode("utf-8", "replace").strip(), now, len(raw) + 1)

    def _periodic(self, now):
        """Періодична синхронізація часу і перевірка, чи йдуть вимірювання."""
        if self._ready.is_set() and now - self._last_sync > config.CLOCK_SYNC_PERIOD_S:
            try:
                self._request_time()
            except serial.SerialException:
                pass
        if self._last_sample is not None:
            stale = now - self._last_sample > config.FEEDBACK_TIMEOUT_S
            if stale and not self._timed_out:
                self._timed_out = True
                _notify(self.event_listener, "serial_timeout",
                        f"немає вимірювань {now - self._last_sample:.3f} с")
            elif not stale and self._timed_out:
                self._timed_out = False
                _notify(self.event_listener, "serial_timeout", "вимірювання відновлено")

    def _handle_line(self, line, now, n_bytes):
        if line.startswith("A "):
            self._handle_sample(line[2:], now)
            return
        if line.startswith("T "):
            parts = line.split()
            try:
                seq, t_mcu = int(parts[1]), int(parts[2])
            except (IndexError, ValueError):
                return
            pending = self._sync_pending.pop(seq, None)
            if pending is not None:
                self.sync.add(pending[0], now, t_mcu, pending[1], n_bytes)
            return
        if line.startswith("E "):
            parts = line.split()
            try:
                cmd_id, t_mcu = int(parts[1]), int(parts[2])
            except (IndexError, ValueError):
                return
            _notify(self.echo_listener, cmd_id, t_mcu, self.sync.to_pc(t_mcu))
            return

        if line:
            print(f"[Arduino] {line}")
        if line.startswith("READY"):
            self.calibrated = "CAL=1" in line.split()
            self._check_limits(line)
            self.home = self._parse_home(line)
            self._ready.set()
        elif line in ("CAL OK", "CAL FAIL"):
            self.calibrated = line == "CAL OK"
            self._cal_done.set()

    def _handle_sample(self, body, now):
        """Рядок вимірювання: новий формат (7 полів) або старий "pan,tilt"."""
        fields = body.split(",")
        try:
            if len(fields) == 7:
                t_mcu = int(fields[0])
                adc_p, adc_t = _float(fields[1]), _float(fields[2])
                cmd_p, cmd_t = int(fields[3]), int(fields[4])
                pan, tilt = _float(fields[5]), _float(fields[6])
            elif len(fields) == 2:
                t_mcu = adc_p = adc_t = cmd_p = cmd_t = None
                pan, tilt = _float(fields[0]), _float(fields[1])
            else:
                return  # спотворений рядок
        except ValueError:
            return

        self._last_sample = now
        pan_f, tilt_f = pan, tilt
        if self._gates is not None and pan is not None and tilt is not None:
            pan_f = self._gates[0].update(pan, cmd_p, now)
            tilt_f = self._gates[1].update(tilt, cmd_t, now)
        if pan_f is not None and tilt_f is not None:
            with self._lock:
                self._history.append((now, pan_f, tilt_f))
                while now - self._history[0][0] > config.FEEDBACK_HISTORY_S:
                    self._history.popleft()

        if self.sample_listener is not None:
            _notify(self.sample_listener, {
                "t_mcu": t_mcu,
                "t_pc_recv": now,
                "t_mcu_pc": None if t_mcu is None else self.sync.to_pc(t_mcu),
                "theta_p_cmd": cmd_p, "theta_t_cmd": cmd_t,
                "adc_p": adc_p, "adc_t": adc_t,
                "theta_p_meas": pan, "theta_t_meas": tilt,  # сирі, як надіслав скетч
                "theta_p_filt": pan_f, "theta_t_filt": tilt_f,  # після фільтра глітчів (їх бачить регулятор)
            })
