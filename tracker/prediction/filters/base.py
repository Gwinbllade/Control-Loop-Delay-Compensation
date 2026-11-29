"""Інтерфейс фільтра стану двовимірної величини і його реєстр.

Фільтр нічого не знає про кадри, камеру чи серво: він оцінює положення і
швидкість величини z = (z1, z2) за зашумленими вимірюваннями в моменти t
(с, clock.now()) і прогнозує її на довільний момент. Одиниці z задає
режим-обгортка (tracker/prediction/modes.py): у pred_ang -- абсолютні кути
серво, °; у pred_img -- координати точки в кадрі, перераховані в кутові
одиниці лінійним множником DEG_PER_PX. Тому параметри фільтрів (q, r, ...)
в обох режимах задаються в градусах.

Новий фільтр -- новий файл у цьому пакеті з декоратором
@FILTERS.register("назва", title=..., tip=...). Режими прогнозу
(pred_img, pred_ang) автоматично отримують з ним нові предиктори
pred_img_<назва>, pred_ang_<назва> у tracker.prediction.PREDICTORS.
"""

from abc import ABC, abstractmethod

from ...registry import Registry

FILTERS = Registry("фільтр")


class StateFilter(ABC):
    """Оцінка стану двовимірної величини z = (z1, z2): положення і швидкість.

    Цикл використання:
        update(z, t)        -- нове вимірювання в момент t;
        coast(t)            -- крок без вимірювання (ціль не знайдено):
                               стан переноситься на момент t за моделлю руху;
        predict(t_future)   -- прогноз положення на момент t_future
                               (стан не змінюється);
        velocity            -- оцінка швидкості (v1, v2), одиниці z за секунду;
        position            -- оцінка положення на момент останнього кроку;
        reset()             -- забути все; наступне update() ініціалізує фільтр.

    r_scale в update() -- множники дисперсії шуму вимірювання по осях
    (напр. у pred_ang шум кута pan зростає як pan_scale² біля зеніту).
    Фільтр, що не моделює шум явно, може його ігнорувати.
    z[i] = None -- по осі i вимірювання немає (напр. людина більша за кадр по цій осі,
    tracker/prediction/measure.py): вісь лише переноситься за моделлю руху, як у coast().
    Першим update() після reset() передають повне вимірювання.
    """

    def __init__(self):
        self.t = None  # момент, до якого віднесено поточну оцінку

    @property
    def initialized(self):
        return self.t is not None

    @abstractmethod
    def update(self, z, t, r_scale=None) -> None:
        ...

    @abstractmethod
    def coast(self, t) -> None:
        ...

    @property
    @abstractmethod
    def position(self):
        ...

    @property
    @abstractmethod
    def velocity(self):
        ...

    def predict(self, t_future):
        """Прогноз за моделлю сталої швидкості: z(t) + v·(t_future − t)."""
        (z1, z2), (v1, v2) = self.position, self.velocity
        dt = t_future - self.t
        return z1 + v1 * dt, z2 + v2 * dt

    @abstractmethod
    def reset(self) -> None:
        ...
