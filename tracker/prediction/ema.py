from .. import config
from ..models import Target
from .base import PREDICTORS, Predictor


@PREDICTORS.register("ema", mode="reactive", filter="ema", title="Без прогнозу (EMA)",
                     tip="Реактивний режим: лише експоненційне згладжування центру рамки, без прогнозу.")
class EmaPredictor(Predictor):
    """Без прогнозу: лише згладжує положення цілі (EMA).

    Короткі пропуски детекції (до max_missed кадрів) не скидають фільтр.
    """

    def __init__(self, alpha=config.POS_SMOOTHING_ALPHA, max_missed=config.MAX_MISSED_FRAMES):
        self._alpha = alpha
        self._max_missed = max_missed
        self._x = None
        self._y = None
        self._missed = 0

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
        if self._x is None:
            self._x, self._y = cx, cy
        else:
            self._x += self._alpha * (cx - self._x)
            self._y += self._alpha * (cy - self._y)
        return Target(self._x, self._y, detection.timestamp)

    def reset(self):
        self._x, self._y = None, None
        self._missed = 0
