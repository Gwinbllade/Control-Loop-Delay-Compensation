from .. import config
from ..geometry import absolute_to_pixel
from ..models import Target
from .base import PREDICTORS, Predictor
from .measure import HoldStage, TargetMeasure


@PREDICTORS.register("ema", mode="reactive", filter="ema", title="Без прогнозу (EMA)",
                     tip="Реактивний режим: лише експоненційне згладжування центру рамки, без прогнозу. "
                         "Для людини/обличчя -- та сама точка наведення й утримання, що в режимах прогнозу.")
class EmaPredictor(Predictor):
    """Без прогнозу: лише згладжує положення цілі (EMA).

    Короткі пропуски детекції (до max_missed кадрів) не скидають фільтр.
    Для людини й обличчя (label person/face, people="auto") точка, яку згладжує EMA, --
    не центр рамки, а точка наведення вимірювального фронтенду (measure.TargetMeasure:
    обрізані краї, розмір цілі, груди/центр обличчя), а на виході -- утримання людини,
    що стоїть (measure.HoldStage). Так реактивна базова лінія для людей відрізняється від
    режимів прогнозу лише відсутністю прогнозу (порівняння в експериментах чесне).
    Для дрона -- як раніше.
    """

    def __init__(self, alpha=config.POS_SMOOTHING_ALPHA, max_missed=config.MAX_MISSED_FRAMES, people="auto",
                 hold=None, camera_delay_s=None, meas_r_rel=None):
        self._alpha = alpha
        self._max_missed = max_missed
        self._x = None
        self._y = None
        self._missed = 0
        self.meas = TargetMeasure(people, r_rel=meas_r_rel)
        self.hold = HoldStage(hold)
        self.camera_delay_s = config.CAMERA_DELAY_S if camera_delay_s is None else camera_delay_s
        self._last_meas = None

    def update(self, detection, timestamp, ctx=None):
        if detection is None:
            self._missed += 1
            if self._missed > self._max_missed:
                # Ціль дійсно втрачено (не просто моргнула детекція) --
                # скидаємо фільтр, щоб наступне знаходження не тягнуло стару позицію.
                self.reset()
            return None

        self._missed = 0
        cx, cy = detection.center
        theta = ctx.angles if ctx is not None else None
        if theta is not None and self.meas.active(detection):
            size = ctx.frame_size
            t_meas = timestamp - self.camera_delay_s
            rate = (0.0, 0.0)
            if ctx.theta_at is not None:
                a, b = ctx.theta_at(t_meas - 0.03), ctx.theta_at(t_meas + 0.03)
                if a is not None and b is not None:
                    rate = (abs(b[0] - a[0]) / 0.06, abs(b[1] - a[1]) / 0.06)
            m = self.meas.measure(detection, theta, size, t_meas, rate)
            self._last_meas = m
            phi = tuple(theta[i] if m.phi[i] is None else m.phi[i] for i in (0, 1))
            px, py = absolute_to_pixel(phi, theta, size)
            # Вісь без інформації (ціль більша за кадр) -- попереднє значення або центр кадру.
            cx = px if m.phi[0] is not None else (self._x if self._x is not None else size[0] / 2)
            cy = py if m.phi[1] is not None else (self._y if self._y is not None else size[1] / 2)
        if self._x is None:
            self._x, self._y = cx, cy
        else:
            self._x += self._alpha * (cx - self._x)
            self._y += self._alpha * (cy - self._y)
        target = Target(self._x, self._y, detection.timestamp)
        m = self._last_meas
        if theta is not None and m is not None and m.people:
            target = self.hold.apply_target(target, theta, ctx.cmd or theta, m.size, None, ctx.frame_size)
        return target

    def reset(self):
        self._x, self._y = None, None
        self._missed = 0
        self._last_meas = None
        self.hold.reset()
