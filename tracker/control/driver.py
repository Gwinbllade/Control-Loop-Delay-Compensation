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
from .stall import StallDetector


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
        # Відкриття порту перезавантажує Arduino, а все, що лежить у буфері, -- зі старої
        # сесії (напр. потік "A" після іншого процесу). Скетч стартує через ~1 с, тож
        # очищення одразу після відкриття нічого нового не викидає.
        try:
            self._ser.reset_input_buffer()
        except (serial.SerialException, AttributeError):
            pass
        self._feedback = feedback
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
        # Зависання серво (stall.py): події servo_stall / servo_stall_end, лічильник для серії тесту.
        self._stalls = (StallDetector("pan"), StallDetector("tilt"))
        self.stall_count = 0  # скільки разів якась вісь зависала (з відкриття порту)

        self.sync = ClockSync(baud, reset_s=config.CLOCK_SYNC_RESET_S)
        self._sync_seq = 0
        self._sync_pending = {}  # seq -> (час надсилання, довжина запиту, байт)
        self._last_sync = 0.0
        # Періодичні запити часу: вмикаються наприкінці конструктора (після _initial_sync),
        # а НЕ за рядком READY. Раніше вони залежали від READY, і коли READY на старті
        # прийшов спотвореним, нахил лишався 0 на всю серію (дрейф ~2.5 мс/с у логах).
        self._sync_active = False
        self._sync_started = None  # clock.now(), коли ввімкнено періодичні запити
        self._sync_stale = False  # попередження "немає відповідей T" вже видано
        self._last_sync_log = 0.0
        self._last_sample = None  # час останнього рядка A (для події serial_timeout)
        self._timed_out = False

        self._running = True
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        # Відкриття порту перезавантажує Arduino -- чекаємо, поки скетч стартує.
        if not self._ready.wait(config.SERIAL_BOOT_TIMEOUT_S):
            print("Arduino не надіслала READY: перевірте, що залито pan_tilt_control.ino. "
                  "Синхронізація часу і зворотний зв'язок все одно вмикаються.")
        self._initial_sync()
        self._sync_started = clock.now()
        self._sync_active = True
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
        # F0: інакше Arduino і далі шле потік "A" в закритий порт, і наступний процес
        # отримує на старті хвости старих рядків.
        try:
            self._send_line("F0")
        except serial.SerialException:
            pass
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
        if self._sync_active:
            if now - self._last_sync > config.CLOCK_SYNC_PERIOD_S:
                try:
                    self._request_time()
                except serial.SerialException:
                    pass
            self._watch_sync(now)
        if self._last_sample is not None:
            stale = now - self._last_sample > config.FEEDBACK_TIMEOUT_S
            if stale and not self._timed_out:
                self._timed_out = True
                _notify(self.event_listener, "serial_timeout",
                        f"немає вимірювань {now - self._last_sample:.3f} с")
            elif not stale and self._timed_out:
                self._timed_out = False
                _notify(self.event_listener, "serial_timeout", "вимірювання відновлено")

    def _sync_details(self, now, prefix=""):
        s = self.sync.stats(now)
        text = " ".join(f"{k}={v}" for k, v in s.items())
        return f"{prefix} {text}".strip()

    def _watch_sync(self, now):
        """Сторож синхронізації: попередження, якщо відповіді T не приходять; стан -- подією раз на CLOCK_SYNC_LOG_S."""
        last = self.sync.last_update
        age = now - (last if last is not None else self._sync_started)
        stale = age > config.CLOCK_SYNC_STALE_S
        if stale and not self._sync_stale:
            self._sync_stale = True
            print(f"Увага: Arduino не відповідає на запити часу (T) {age:.1f} с -- "
                  "час МК у servo.csv/cmds.csv дрейфуватиме (виправлення: tools/resync_servo_time.py).")
            _notify(self.event_listener, "clock_sync", self._sync_details(now, "немає відповідей T:"))
        elif not stale and self._sync_stale:
            self._sync_stale = False
            _notify(self.event_listener, "clock_sync", self._sync_details(now, "відповіді T відновлено:"))
        if now - self._last_sync_log >= config.CLOCK_SYNC_LOG_S:
            self._last_sync_log = now
            _notify(self.event_listener, "clock_sync", self._sync_details(now))

    def _on_mcu_reset(self, now, reason):
        """Arduino перезавантажилась посеред роботи: скетч стартує з вимкненим потоком A і їде додому."""
        print(f"Увага: Arduino перезавантажилась ({reason}). Синхронізація часу заново.")
        self.sync.reset()
        self._sync_pending.clear()
        self._last_sent = None  # наступну команду кутів треба надіслати, навіть якщо вона та сама
        _notify(self.event_listener, "mcu_reset", reason)
        if self._feedback:
            try:
                self._send_line("F1")
            except serial.SerialException:
                pass

    @staticmethod
    def _ready_part(line):
        """Частина рядка, що є повідомленням READY, або None.

        На старті рядок READY буває спотворений: Arduino перезапускається кілька разів
        і обриває вітальний рядок, напр. "…controller rY CAL=1 PAN=0-180 TILT=15-180"
        (серія GUI 01.12.2026). Тоді READY впізнається за полями CAL= і PAN=.
        """
        pos = line.find("READY")
        if pos >= 0:
            return line[pos:]
        tokens = line.split()
        for i, token in enumerate(tokens):
            if token in ("CAL=0", "CAL=1") and any(t.startswith("PAN=") for t in tokens[i + 1:]):
                return "READY " + " ".join(tokens[i:])
        return None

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
            if pending is not None and self.sync.add(pending[0], now, t_mcu, pending[1], n_bytes):
                # Зсув стрибнув (ClockSync уже скинувся): micros() почався з нуля. Якщо READY
                # загубився, це єдина ознака перезавантаження -- потік A треба ввімкнути знову.
                print("Увага: стрибок часу Arduino -- синхронізація заново (перезавантаження?).")
                _notify(self.event_listener, "clock_sync", self._sync_details(now, "скинуто, стрибок часу МК:"))
                if self._sync_active and self._feedback:
                    try:
                        self._send_line("F1")
                    except serial.SerialException:
                        pass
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
        ready = self._ready_part(line)
        if ready is not None:
            if not line.startswith("READY"):
                print("Рядок READY спотворений -- розпізнано за полями CAL=/PAN=.")
            self.calibrated = "CAL=1" in ready.split()
            self._check_limits(ready)
            self.home = self._parse_home(ready)
            if self._sync_active:  # конструктор уже завершився -- це перезавантаження
                self._on_mcu_reset(now, "READY посеред роботи")
            self._ready.set()
        elif line in ("CAL OK", "CAL FAIL"):
            self.calibrated = line == "CAL OK"
            self._cal_done.set()

    @property
    def stalled(self):
        """Чи висить зараз якась вісь (зависання могло початися ще до поточного прогону)."""
        return any(d.stalled for d in self._stalls)

    def _check_stall(self, det, cmd, meas, now):
        """Зависання осі: подія і попередження на початку, подія з тривалістю наприкінці."""
        res = det.update(now, cmd, meas)
        if res == "start":
            self.stall_count += 1
            msg = (f"{det.axis}: команда {cmd}°, виміряно {meas:.1f}°, вал стоїть "
                   f"{now - det.t_start:.1f} с")
            print(f"Увага: серво {det.axis} не рухається ({msg}). Перевірте механіку і живлення серво.")
            _notify(self.event_listener, "servo_stall", msg)
        elif res == "end":
            t0, t1, c, m = det.last
            _notify(self.event_listener, "servo_stall_end",
                    f"{det.axis}: тривало {t1 - t0:.1f} с, команда {c}°, виміряно {m:.1f}°")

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
        if pan is not None and tilt is not None and not self.calibrated:
            # Без калібрування скетч шле nan; числа -- калібрування є (READY міг загубитися).
            self.calibrated = True
        pan_f, tilt_f = pan, tilt
        if self._gates is not None and pan is not None and tilt is not None:
            pan_f = self._gates[0].update(pan, cmd_p, now)
            tilt_f = self._gates[1].update(tilt, cmd_t, now)
        if pan_f is not None and tilt_f is not None:
            with self._lock:
                self._history.append((now, pan_f, tilt_f))
                while now - self._history[0][0] > config.FEEDBACK_HISTORY_S:
                    self._history.popleft()
        for det, cmd, meas in ((self._stalls[0], cmd_p, pan_f), (self._stalls[1], cmd_t, tilt_f)):
            self._check_stall(det, cmd, meas, now)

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
