from abc import ABC, abstractmethod
from typing import Optional

from ..models import Detection, FrameContext, Target
from ..registry import Registry

# Реєстр предикторів. Кожен запис має meta mode (режим наведення з ТЗ:
# reactive / pred_img / pred_ang або новий) і filter (ema / ab / kalman або
# новий). Пара (--mode, --filter) у main.py обирає запис predictor_for().
# Новий підхід -- новий файл у tracker/prediction/ з декоратором
# @PREDICTORS.register("назва", mode=..., filter=..., title=..., tip=...).
PREDICTORS = Registry("предиктор")


class Predictor(ABC):
    """Інтерфейс предиктора: історія детекцій -> куди має дивитися камера.

    Викликається на кожному кадрі. detection=None означає, що на цьому
    кадрі ціль не знайдено; предиктор може повернути прогноз (якщо вміє
    "вести" ціль наосліп) або None -- тоді контролер тримає поточну позицію.

    ctx (tracker.models.FrameContext) -- виміряний кут камери на момент
    зйомки (ctx.theta), задані кути, розмір кадру і горизонт прогнозу.
    Предиктор в абсолютних кутах рахує phi = theta + (alpha, beta)
    (tracker.geometry.absolute_angles), прогнозує phi на горизонт і
    повертає Target у пікселях ЦЬОГО кадру (geometry.absolute_to_pixel
    відносно ctx.theta) -- регулятор тоді наводить камеру на прогноз без змін.

    Для логування (frames.csv) предиктор з прогнозом виставляє атрибути
    omega = (ω_p, ω_t), °/с і phi_pred = (φ_p, φ_t), ° після update().
    """

    @abstractmethod
    def update(self, detection: Optional[Detection], timestamp: float,
               ctx: Optional[FrameContext] = None) -> Optional[Target]:
        ...

    @abstractmethod
    def reset(self) -> None:
        ...
