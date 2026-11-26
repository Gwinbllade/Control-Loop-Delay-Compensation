from abc import ABC, abstractmethod
from typing import Optional

from ..models import Detection, Target


class Predictor(ABC):
    """Інтерфейс предиктора: історія детекцій -> куди має дивитися камера.

    Викликається на кожному кадрі. detection=None означає, що на цьому
    кадрі ціль не знайдено; предиктор може повернути прогноз (якщо вміє
    "вести" ціль наосліп) або None -- тоді контролер тримає поточну позицію.

    Щоб компенсувати затримку, нащадок повертає Target, зміщений
    на час затримки вперед за оціненим вектором руху.
    """

    @abstractmethod
    def update(self, detection: Optional[Detection], timestamp: float) -> Optional[Target]:
        ...

    @abstractmethod
    def reset(self) -> None:
        ...
