"""Регулятор pan-tilt: положення цілі в кадрі -> кути сервоприводів."""

import time
from typing import Optional

from .. import clock, config
from ..geometry import pan_scale  # noqa: F401 -- реекспорт: раніше функція була тут
from ..models import Target
from .driver import ServoDriver
from .search import RadarSearch


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def apply_deadzone(err, deadzone):
    """М'яка мертва зона: без стрибка керування на її межі."""
    if abs(err) <= deadzone:
        return 0.0
    return err - deadzone if err > 0 else err + deadzone


def feedforward(target):
    """Доданок прямого зв'язку (feedforward) за швидкістю цілі: (pan, tilt), °/с.

    Предиктор передає кутову швидкість цілі ω у Target.omega_p/omega_t (шкала
    серво) і, за бажанням, свій коефіцієнт Target.ff_gain; інакше -- config.FF_GAIN
    (за замовчуванням 0). Швидкість повороту стає K·похибка + k_ff·ω: для цілі
    зі сталою швидкістю зникає стале запізнення ω/K пропорційного регулятора.
    Доданок не залежить від кута камери, тож у замкнений контур не входить
    (стійкість -- docs/LATENCY_COMPENSATION.md, розділ 4.6).
    """
    gain = target.ff_gain if target.ff_gain is not None else config.FF_GAIN
    if not gain:
        return 0.0, 0.0
    return (gain * target.omega_p if target.omega_p is not None else 0.0,
            gain * target.omega_t if target.omega_t is not None else 0.0)


class _OffsetEstimator:
    """Статична різниця "виміряний - заданий кут" однієї осі.

    Під час руху серво відстає від команди, і ця різниця не статична,
    тому оцінка оновлюється лише тоді, коли серво стоїть.
    """

    def __init__(self):
        self.value = 0.0
        self._anchor = None  # команда, від якої відлічуємо час нерухомості
        self._since = 0.0

    def update(self, command, measured_now, measured_before, now):
        if self._anchor is None or abs(command - self._anchor) > config.OFFSET_MOTION_DEG:
            self._anchor, self._since = command, now
            return
        if (now - self._since < config.OFFSET_SETTLE_S
                or abs(measured_now - measured_before) > config.OFFSET_MOTION_DEG):
            return
        self.value = clamp(self.value + config.OFFSET_ALPHA * (measured_now - command - self.value),
                           -config.OFFSET_MAX_DEG, config.OFFSET_MAX_DEG)


class PanTiltController:
    """Тягне камеру так, щоб ціль опинилася в центрі кадру.

    Нічого не знає про детекцію і прогноз -- отримує лише Target.

    Якщо драйвер повертає виміряні кути (angles_at), похибка рахується
    від реального положення камери в момент зйомки кадру. Інакше --
    від заданого кута, тобто вважається, що серво вже доїхало.

    Пошук (search, config.SEARCH_*): якщо ціль, яку вже бачили, не повертається довше
    SEARCH_DELAY_S, камера оглядає передню півсферу змійкою (search.RadarSearch), поки
    предиктор знову не дасть Target. Події search_start / search_found -- через event_listener.
    """

    event_listener = None  # (type, details) -> events.csv; виставляє start_run_logging

    def __init__(self, driver: ServoDriver,
                 frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT),
                 home=(config.HOME_PAN, config.HOME_TILT), search=None):
        self._driver = driver
        self._center_x = frame_size[0] / 2
        self._center_y = frame_size[1] / 2
        self._home = home
        self.pan, self.tilt = float(home[0]), float(home[1])
        self.measured = None  # виміряні (pan, tilt) на момент останнього кадру або None
        self._pan_offset = _OffsetEstimator()
        self._tilt_offset = _OffsetEstimator()
        self._feedback_ok = True  # False -- зворотний зв'язок визнано хибним
        self._fault_since = None
        self._last_time = None
        # Для логування: коли команду пораховано і що повернув драйвер (sent, t_sent, cmd_id).
        self.t_cmd_ready = None
        self.last_send = None
        # Пошук втраченої цілі; search=None -- як config.SEARCH_ENABLED.
        enabled = config.SEARCH_ENABLED if search is None else bool(search)
        self._search = RadarSearch() if enabled else None
        self.searching = False  # True -- камера зараз шукає ціль (frames.csv: searching)
        self._lost_since = None  # коли ціль зникла (None -- видно або ще не бачили)
        self._seen = False  # чи бачили ціль хоч раз (до першої появи пошуку немає)
        self._last_dir = 0  # +1/−1: у який бік pan ціль рухалась / де була в кадрі востаннє

    def home(self, wait=True):
        """Повільно веде камеру в домашню позицію; wait -- дочекатися, поки доїде."""
        self.pan, self.tilt = float(self._home[0]), float(self._home[1])
        self._driver.park(self.pan, self.tilt)
        if wait:
            self._wait_settled()
        self._last_time = None
        self.searching = False
        self._lost_since = None
        self._seen = False

    def _wait_settled(self):
        """Чекає, поки серво доїдуть у задані кути, але не довше HOME_TIMEOUT_S.

        Без зворотного зв'язку просто чекає HOME_SETTLE_S.
        """
        # Одразу після старту перше вимірювання може ще не надійти.
        start = clock.now()
        while self._measured_now(clock.now()) is None:
            if clock.now() - start > config.FEEDBACK_TIMEOUT_S:
                time.sleep(config.HOME_SETTLE_S)
                return
            time.sleep(0.02)
        deadline = clock.now() + config.HOME_TIMEOUT_S
        while clock.now() < deadline:
            measured = self._measured_now(clock.now())
            if (measured is not None
                    and abs(measured[0] - self.pan) <= config.HOME_TOLERANCE_DEG
                    and abs(measured[1] - self.tilt) <= config.HOME_TOLERANCE_DEG):
                return
            time.sleep(0.02)
        print("Серво не доїхали в домашню позицію за HOME_TIMEOUT_S.")

    def _measured_now(self, t):
        return self._driver.angles_at(t) if self._feedback_ok else None

    def _check_feedback(self, now):
        """Оновлює статичну різницю і перевіряє, чи зворотному зв'язку можна вірити."""
        measured_now = self._driver.angles_at(now)
        measured_before = self._driver.angles_at(now - 0.1)
        if measured_now is None or measured_before is None:
            return
        self._pan_offset.update(self.pan, measured_now[0], measured_before[0], now)
        self._tilt_offset.update(self.tilt, measured_now[1], measured_before[1], now)

        # Несправність: серво довго не там, куди його послали, або статична
        # різниця вперлася в OFFSET_MAX_DEG (стоїть не там, навіть коли не рухається).
        pan_gap = measured_now[0] - self._pan_offset.value - self.pan
        tilt_gap = measured_now[1] - self._tilt_offset.value - self.tilt
        saturated = max(abs(self._pan_offset.value), abs(self._tilt_offset.value)) >= config.OFFSET_MAX_DEG
        if max(abs(pan_gap), abs(tilt_gap)) <= config.FEEDBACK_FAULT_DEG:
            self._fault_since = None
        elif self._fault_since is None:
            self._fault_since = now
        lagging = self._fault_since is not None and now - self._fault_since > config.FEEDBACK_FAULT_S
        if saturated or lagging:
            self._feedback_ok = False
            msg = (f"виміряні кути {measured_now[0]:.0f}/{measured_now[1]:.0f}° не відповідають заданим "
                   f"{self.pan:.0f}/{self.tilt:.0f}°" + (" (статичний зсув на межі)" if saturated else ""))
            print(f"Зворотний зв'язок вимкнено: {msg}. Перевірте проводи A0/A1 і перекалібруйте (--calibrate).")
            # У events.csv -- щоб прогін можна було визнати зіпсованим (analysis/validity.py).
            self._event("feedback_fault", msg)

    def update(self, target: Optional[Target], now: float):
        """Один крок регулятора. target=None -- тримаємо поточну позицію."""
        dt = 0.0 if self._last_time is None else min(now - self._last_time, config.MAX_DT_S)
        self._last_time = now
        self.measured = None

        if target is None:
            self._search_step(now, dt)
        else:
            self._target_seen(target, now)
            err_x = apply_deadzone(target.x - self._center_x, config.DEADZONE_PX)
            err_y = apply_deadzone(target.y - self._center_y, config.DEADZONE_PX)
            # Зміщення цілі від центру кадру в градусах повороту серво.
            # pan_scale: поправка на нахил камери (біля зеніту і за ним).
            off_pan = config.PAN_DIR * err_x * config.DEG_PER_PX_X * pan_scale(self.tilt)
            off_tilt = config.TILT_DIR * err_y * config.DEG_PER_PX_Y

            self.measured = self._measured_now(target.timestamp - config.CAMERA_DELAY_S)
            if self.measured is not None:
                self._check_feedback(now)
                if not self._feedback_ok:
                    self.measured = None
            if self.measured is None:
                # Без зворотного зв'язку: похибка -- це зміщення в кадрі. Вона
                # надходить із затримкою, тому підсилення мусить бути малим.
                gain = config.TRACK_GAIN
                pan_err, tilt_err = off_pan, off_tilt
            else:
                # Зі зворотним зв'язком: кут цілі = кут камери в момент зйомки
                # + зміщення в кадрі. Похибка -- скільки до нього лишилося від
                # заданого кута; рух, який серво ще не завершило, вже враховано.
                # Виміряний кут переводимо в шкалу команд, віднявши статичну різницю.
                gain = config.FB_TRACK_GAIN
                pan_err = self.measured[0] - self._pan_offset.value + off_pan - self.pan
                tilt_err = self.measured[1] - self._tilt_offset.value + off_tilt - self.tilt

            # Похибка в градусах -> швидкість повороту (град/с) -> крок за dt.
            # Залежить від реального часу, а не від кількості кадрів.
            # Ціль у мертвій зоні -- вісь стоїть, навіть якщо серво ще не доїхало
            # (рухає її лише прямий зв'язок, якщо він є).
            ff_pan, ff_tilt = feedforward(target)
            if err_x or ff_pan:
                pan_fb = gain * pan_err if err_x else 0.0
                pan_speed = clamp(pan_fb + ff_pan, -config.MAX_SPEED_DEG_S, config.MAX_SPEED_DEG_S)
                self.pan = clamp(self.pan + pan_speed * dt, config.PAN_MIN, config.PAN_MAX)
            if err_y or ff_tilt:
                tilt_fb = gain * tilt_err if err_y else 0.0
                tilt_speed = clamp(tilt_fb + ff_tilt, -config.MAX_SPEED_DEG_S, config.MAX_SPEED_DEG_S)
                self.tilt = clamp(self.tilt + tilt_speed * dt, config.TILT_MIN, config.TILT_MAX)

        self.t_cmd_ready = clock.now()
        self.last_send = self._driver.move_to(self.pan, self.tilt)
        return self.pan, self.tilt

    # ---- пошук втраченої цілі ----
    def _event(self, type_, details=""):
        if self.event_listener is not None:
            try:
                self.event_listener(type_, details)
            except Exception as exc:  # noqa: BLE001 -- лог не важливіший за керування
                print(f"Помилка слухача регулятора: {exc}")

    def _target_seen(self, target, now):
        """Ціль є: закінчити пошук і запам'ятати, куди вона рухалась (звідти почнеться наступний пошук)."""
        if self.searching:
            self.searching = False
            started = self._search.started_at
            lost = 0.0 if self._lost_since is None else now - self._lost_since
            self._event("search_found", f"шукали {now - started:.2f} с, ціль не було {lost:.2f} с, "
                                        f"pan={self.pan:.0f} tilt={self.tilt:.0f}")
        self._lost_since = None
        self._seen = True
        # Бік: за швидкістю цілі в шкалі серво (TA-IMM-FF), інакше -- де вона в кадрі.
        omega = getattr(target, "omega_p", None)
        if omega is not None and abs(omega) > 5.0:
            self._last_dir = 1 if omega > 0 else -1
        else:
            off = config.PAN_DIR * (target.x - self._center_x)
            if abs(target.x - self._center_x) > config.DEADZONE_PX:
                self._last_dir = 1 if off > 0 else -1

    def _search_step(self, now, dt):
        """Цілі немає: стояти SEARCH_DELAY_S, далі -- огляд передньої півсфери змійкою."""
        if self._search is None or not self._seen:
            return
        if self._lost_since is None:
            self._lost_since = now
            return
        if not self.searching:
            if now - self._lost_since < config.SEARCH_DELAY_S:
                return
            self.searching = True
            self._search.start(self.pan, self.tilt, self._last_dir, now)
            rows = ", ".join(f"{r:.0f}" for r in self._search.rows)
            self._event("search_start", f"ціль не видно {now - self._lost_since:.2f} с; pan={self.pan:.0f} "
                                        f"tilt={self.tilt:.0f}, напрямок {self._last_dir:+d}, пояси tilt {rows}")
        pan, tilt = self._search.step(dt)
        self.pan = clamp(pan, config.PAN_MIN, config.PAN_MAX)
        self.tilt = clamp(tilt, config.TILT_MIN, config.TILT_MAX)
