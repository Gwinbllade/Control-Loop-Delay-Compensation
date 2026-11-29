"""Режими прогнозу pred_img і pred_ang: фільтр стану (filters/) у різних просторах.

Предиктор режиму прогнозу = простір, у якому оцінюється рух цілі (режим),
× фільтр стану (tracker/prediction/filters). Кожна пара реєструється в
PREDICTORS автоматично під іменем <режим>_<фільтр> (pred_img_kalman,
pred_ang_ab, ...) з meta mode, filter, title, tip -- тому новий файл у
filters/ одразу дає нові пункти в main.py (--mode/--filter), GUI і
experiments.py. Новий режим -- нащадок FilteredPredictor з методами
_measure і _output і виклик register_mode(...) у його модулі.

Часова прив'язка. Кадр отримано в t_cap, а знято раніше на
CAMERA_DELAY_S; кут камери ctx.theta теж узято на t_cap − CAMERA_DELAY_S.
Тому вимірювання подається фільтру з моментом t_meas = t_cap − CAMERA_DELAY_S,
а прогноз робиться на t_cap + h, де h = ctx.horizon_s. Отже, при h = 0
предиктор компенсує лише затримку камери, а h -- решту затримки контуру
від отримання кадру до відпрацювання серво. Так само прогноз оцінює метрика
pred_err_rms: φ_pred(t_cap) порівнюється з φ_ref(t_cap + h).
"""

from typing import Optional

from .. import config
from ..geometry import absolute_angles, absolute_to_pixel, pan_scale
from ..models import Target
from .base import PREDICTORS, Predictor
from .filters import FILTERS
from .measure import HoldStage, TargetMeasure


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


class _Frame:
    """Що треба режиму з FrameContext, з запасними значеннями, якщо ctx немає."""

    __slots__ = ("size", "angles", "horizon", "cmd", "theta_at")

    def __init__(self, ctx):
        if ctx is None:
            self.size = (config.FRAME_WIDTH, config.FRAME_HEIGHT)
            self.angles, self.horizon, self.cmd, self.theta_at = None, 0.0, None, None
        else:
            self.size = ctx.frame_size or (config.FRAME_WIDTH, config.FRAME_HEIGHT)
            self.angles, self.horizon = ctx.angles, ctx.horizon_s or 0.0
            self.cmd, self.theta_at = ctx.cmd, ctx.theta_at
        if self.angles is None:
            # Орієнтація камери невідома: вважаємо, що вона дивиться вперед на горизонт.
            self.angles = (config.PAN_FORWARD_DEG, config.TILT_LEVEL_DEG)


class FilteredPredictor(Predictor):
    """Спільна логіка режимів прогнозу: фільтр, ведення наосліп, стробування, обмеження.

    Параметри конструктора (решта -- параметри фільтра, напр. q=, r=, alpha=):
      max_missed     -- скільки кадрів поспіль без детекції вести ціль за
                        прогнозом (coast); далі стан скидається, повертається None;
      max_coast_s    -- те саме, але в секундах (PRED_MAX_COAST_S): при низькій частоті
                        кадрів max_missed кадрів -- це надто довго їхати наосліп;
      max_horizon_s  -- горизонт більший за цей обрізається;
      max_shift_deg  -- |прогноз − поточна оцінка| по кожній осі не більше, °;
      gate_deg       -- вимірювання далі за стільки від прогнозу перезапускає фільтр;
      camera_delay_s -- на скільки кадр знято раніше за t_cap (за замовч. CAMERA_DELAY_S);
      people         -- вимірювальний фронтенд для людини/обличчя (measure.TargetMeasure):
                        "auto" (для label person/face), "on", "off" (центр рамки, як раніше);
      hold           -- утримання людини, що стоїть (measure.HoldStage; None -- BOX_HOLD);
      sigma_tau      -- невизначеність моменту зйомки для фронтенду, с (BOX_SIGMA_TAU_S);
      meas_r_rel     -- шум краю рамки фронтенду, частка розміру (None -- BOX_R_REL = 0.04).
    Для дрона (label None) фронтенд і утримання не діють -- поведінка як раніше.

    Після кожного update() виставлено атрибути для логування (frames.csv):
    omega = (ω_p, ω_t), °/с і phi_pred = (φ_p, φ_t), ° у шкалі серво
    (або None, якщо цілі немає).
    """

    MODE = None  # ім'я режиму в PREDICTORS (meta mode)
    FILTER = None  # ім'я фільтра в FILTERS; задає згенерований підклас
    event_listener = None  # callable(type, details) -- події в events.csv (start_run_logging)

    def __init__(self, max_missed=config.PRED_MAX_MISSED, max_horizon_s=config.PRED_MAX_HORIZON_S,
                 max_shift_deg=config.PRED_MAX_SHIFT_DEG, gate_deg=config.PRED_GATE_DEG,
                 camera_delay_s=None, max_coast_s=config.PRED_MAX_COAST_S, people="auto", hold=None,
                 sigma_tau=None, meas_r_rel=None, **filter_params):
        self.filter = FILTERS.create(self.FILTER, **filter_params)
        self.meas = TargetMeasure(people, sigma_tau=sigma_tau, r_rel=meas_r_rel)
        self.hold = HoldStage(hold)
        self._last_meas = None  # останнє AimMeasurement (розмір цілі для утримання)
        self.max_missed = max_missed
        self.max_coast_s = float(max_coast_s)
        self._t_det = None  # остання детекція (для max_coast_s)
        self.max_horizon_s = max_horizon_s
        self.max_shift_deg = max_shift_deg
        self.gate_deg = gate_deg
        self.camera_delay_s = config.CAMERA_DELAY_S if camera_delay_s is None else camera_delay_s
        self._missed = 0
        self._track_id = None
        self.omega = None
        self.phi_pred = None

    # ---- те, що визначає режим ----

    def _measure(self, detection, fr, t_meas, rate):
        """Detection -> (z, r_scale): вимірювання в просторі фільтра (z[i] = None -- по осі немає)."""
        raise NotImplementedError

    def _fill(self, z, fr):
        """Перше вимірювання треку без однієї осі: її значення -- напрям камери."""
        return z

    def _r_ref(self):
        """Базова дисперсія вимірювання фільтра, °² (додаткова дисперсія фронтенду -- у її частках)."""
        return getattr(self.filter, "r", None) or config.PRED_KALMAN_R

    @staticmethod
    def _theta_rate(fr, t_meas):
        """|θ̇| камери на момент зйомки кадру, °/с (для шуму σ_τ·θ̇ фронтенду)."""
        if fr.theta_at is None:
            return 0.0, 0.0
        a, b = fr.theta_at(t_meas - 0.03), fr.theta_at(t_meas + 0.03)
        if a is None or b is None:
            return 0.0, 0.0
        return abs(b[0] - a[0]) / 0.06, abs(b[1] - a[1]) / 0.06

    def _output(self, z_pred, velocity, fr, timestamp):
        """Прогноз у просторі фільтра -> (Target, phi_pred, omega)."""
        raise NotImplementedError

    def _limit(self, z_pred, fr):
        """Обмеження прогнозу межами простору (кути серво / кадр)."""
        return z_pred

    # ---- спільне ----

    def update(self, detection, timestamp, ctx=None) -> Optional[Target]:
        fr = _Frame(ctx)
        t_meas = timestamp - self.camera_delay_s
        flt = self.filter

        if detection is None:
            if not flt.initialized:
                return self._none()
            self._missed += 1
            blind = None if self._t_det is None else timestamp - self._t_det
            if self._missed > self.max_missed or (blind is not None and blind > self.max_coast_s):
                self._event("pred_reset", f"ціль не знайдено {self._missed} кадрів поспіль ({blind or 0:.2f} с)")
                self.reset()
                return self._none()
            flt.coast(t_meas)  # ведення наосліп: стан переноситься за моделлю руху
        else:
            if (detection.track_id is not None and self._track_id is not None
                    and detection.track_id != self._track_id and flt.initialized):
                self._event("pred_reset", f"track_id {self._track_id} -> {detection.track_id}")
                flt.reset()
            self._track_id = detection.track_id
            z, r_scale = self._measure(detection, fr, t_meas, self._theta_rate(fr, t_meas))
            if flt.initialized and self.gate_deg:
                zp = flt.predict(t_meas)
                jump = max((abs(z[i] - zp[i]) for i in (0, 1) if z[i] is not None), default=0.0)
                if jump > self.gate_deg:
                    self._event("pred_reset", f"стробування: стрибок {jump:.1f}° > {self.gate_deg:g}°")
                    flt.reset()
            if not flt.initialized:
                z = self._fill(z, fr)
            flt.update(z, t_meas, r_scale)
            self._missed = 0
            self._t_det = timestamp

        h = _clamp(fr.horizon, 0.0, self.max_horizon_s)
        z_now = flt.position
        z_pred = flt.predict(timestamp + h)
        m = self.max_shift_deg
        z_pred = (z_now[0] + _clamp(z_pred[0] - z_now[0], -m, m),
                  z_now[1] + _clamp(z_pred[1] - z_now[1], -m, m))
        z_pred = self._limit(z_pred, fr)
        target, self.phi_pred, self.omega = self._output(z_pred, flt.velocity, fr, timestamp)
        m = self._last_meas
        if m is not None and m.people and fr.angles is not None:
            # Людина, що стоїть: камера не смикається за тремтінням рамки (measure.HoldStage).
            target = self.hold.apply_target(target, fr.angles, fr.cmd or fr.angles, m.size,
                                            self.omega, fr.size)
        return target

    def _none(self):
        self.omega = self.phi_pred = None
        return None

    def _event(self, type_, details):
        if self.event_listener is not None:
            self.event_listener(type_, details)

    def reset(self):
        self.filter.reset()
        self.hold.reset()
        self._last_meas = None
        self._missed = 0
        self._t_det = None
        self._track_id = None
        self.omega = self.phi_pred = None


class PredAngPredictor(FilteredPredictor):
    """pred_ang: фільтр в абсолютних кутах цілі φ = θ + (α, β).

    θ -- виміряний кут камери на момент зйомки (ctx.theta; без зворотного
    зв'язку -- задані кути ctx.cmd). φ не залежить від повороту самої
    камери, тому швидкість цілі оцінюється без домішки руху камери.
    Прогноз φ(t_cap + h) переводиться назад у пікселі ЦЬОГО кадру відносно θ
    (geometry.absolute_to_pixel) -- регулятор наводить на нього без змін.
    """

    MODE = "pred_ang"

    def _measure(self, detection, fr, t_meas, rate):
        m = self.meas.measure(detection, fr.angles, fr.size, t_meas, rate)
        self._last_meas = m
        # Шум α у шкалі серво зростає як pan_scale(tilt) (біля зеніту pan «розтягнуто»).
        base = (pan_scale(fr.angles[1]) ** 2, 1.0)
        if not m.people:
            return m.phi, base
        r = self._r_ref()
        return m.phi, (base[0] + m.var[0] / r, base[1] + m.var[1] / r)

    def _fill(self, z, fr):
        return tuple(fr.angles[i] if z[i] is None else z[i] for i in (0, 1))

    def _limit(self, z_pred, fr):
        return (_clamp(z_pred[0], config.PAN_MIN, config.PAN_MAX),
                _clamp(z_pred[1], config.TILT_MIN, config.TILT_MAX))

    def _output(self, z_pred, velocity, fr, timestamp):
        u, v = absolute_to_pixel(z_pred, fr.angles, fr.size)
        tilt = fr.angles[1]
        vx = velocity[0] / (config.PAN_DIR * config.DEG_PER_PX_X * pan_scale(tilt))
        vy = velocity[1] / (config.TILT_DIR * config.DEG_PER_PX_Y)
        return Target(u, v, timestamp, vx, vy), tuple(z_pred), tuple(velocity)


class PredImgPredictor(FilteredPredictor):
    """pred_img: фільтр у координатах точки кадру (наївний підхід).

    Фільтрується зміщення центру рамки від центру кадру, перераховане в
    кутові одиниці лінійним множником: z = ((u − W/2)·DEG_PER_PX_X,
    (v − H/2)·DEG_PER_PX_Y). Це ті самі пікселі в інших одиницях (щоб
    параметри фільтрів були спільні з pred_ang), без θ: рух камери
    сприймається як рух цілі. Прогноз обмежено межами кадру.
    Для логування phi_pred = θ + (α, β) прогнозованої точки, omega --
    швидкість у кадрі в шкалі серво (зі знаками PAN_DIR/TILT_DIR і pan_scale).
    """

    MODE = "pred_img"

    def _measure(self, detection, fr, t_meas, rate):
        w, h = fr.size
        m = self.meas.measure(detection, fr.angles, fr.size, t_meas, rate)
        self._last_meas = m
        if not m.people:
            u, v = detection.center
            return ((u - w / 2) * config.DEG_PER_PX_X, (v - h / 2) * config.DEG_PER_PX_Y), None
        # Точка наведення фронтенду -> пікселі цього кадру -> ті самі одиниці, що й раніше.
        phi = tuple(fr.angles[i] if m.phi[i] is None else m.phi[i] for i in (0, 1))
        u, v = absolute_to_pixel(phi, fr.angles, fr.size)
        z = (None if m.phi[0] is None else (u - w / 2) * config.DEG_PER_PX_X,
             None if m.phi[1] is None else (v - h / 2) * config.DEG_PER_PX_Y)
        r = self._r_ref()
        ps2 = pan_scale(fr.angles[1]) ** 2
        return z, (1.0 + m.var[0] / ps2 / r, 1.0 + m.var[1] / r)

    def _fill(self, z, fr):
        return tuple(0.0 if z[i] is None else z[i] for i in (0, 1))

    def _limit(self, z_pred, fr):
        hx = fr.size[0] / 2 * config.DEG_PER_PX_X
        hy = fr.size[1] / 2 * config.DEG_PER_PX_Y
        return _clamp(z_pred[0], -hx, hx), _clamp(z_pred[1], -hy, hy)

    def _output(self, z_pred, velocity, fr, timestamp):
        w, h = fr.size
        u = w / 2 + z_pred[0] / config.DEG_PER_PX_X
        v = h / 2 + z_pred[1] / config.DEG_PER_PX_Y
        phi = absolute_angles(u, v, fr.angles, fr.size)
        omega = (config.PAN_DIR * velocity[0] * pan_scale(fr.angles[1]), config.TILT_DIR * velocity[1])
        target = Target(u, v, timestamp, velocity[0] / config.DEG_PER_PX_X, velocity[1] / config.DEG_PER_PX_Y)
        return target, phi, omega


# ---- Автоматична реєстрація пар (режим, фільтр) ----

MODES = {}  # режим -> (базовий клас, назва для GUI, підказка)


def _class_name(base, filter_name):
    stem = base.__name__[:-len("Predictor")] if base.__name__.endswith("Predictor") else base.__name__
    return stem + "".join(p.capitalize() for p in filter_name.split("_")) + "Predictor"


def register_mode(mode, base, title, tip):
    """Реєструє в PREDICTORS режим mode з кожним фільтром з FILTERS: <mode>_<фільтр>."""
    MODES[mode] = (base, title, tip)
    order = sorted(FILTERS.names(), key=lambda n: FILTERS.meta(n).get("order", 100))
    for flt in order:
        name = f"{mode}_{flt}"
        if name in PREDICTORS:
            continue
        fmeta = FILTERS.meta(flt)
        doc = f"{title}, фільтр {fmeta['title']}."
        cls = type(_class_name(base, flt), (base,), {"FILTER": flt, "__doc__": doc,
                                                     "__module__": base.__module__})
        PREDICTORS.add(name, cls, mode=mode, filter=flt, title=f"{title}: {fmeta['title']}",
                       tip=f"{tip} Фільтр: {fmeta['tip']}")


register_mode("pred_img", PredImgPredictor, "Прогноз у кадрі",
              "Наївний прогноз у пікселях кадру: рух камери сприймається як рух цілі.")
register_mode("pred_ang", PredAngPredictor, "Прогноз у кутах",
              "Прогноз в абсолютних кутах цілі φ = θ + (α, β), не залежних від повороту камери.")
