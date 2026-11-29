from abc import ABC, abstractmethod
from typing import List, Optional

from ..models import Detection
from ..registry import Registry

# Реєстр детекторів: новий детектор -- новий файл у tracker/detection/ з
# декоратором @DETECTORS.register("назва", title=..., tip=..., sim_ok=...).
DETECTORS = Registry("детектор")


class Detector(ABC):
    """Інтерфейс детектора: кадр -> список УСІХ знайдених об'єктів.

    Один об'єкт обирає селектор цілі (tracker.selection), тому детектор
    не відкидає «зайві» об'єкти. Важкі залежності (torch тощо) імпортуйте
    в конструкторі, а не на рівні модуля: інакше без них не запуститься
    нічого (реєстр лише попередить, але детектора не буде в списку).
    """

    @abstractmethod
    def detect(self, frame, timestamp: float) -> List[Detection]:
        ...


def pick_primary(detections: List[Detection]) -> Optional[Detection]:
    """Обирає одну ціль для стеження: найвпевненішу, при рівності -- найбільшу."""
    if not detections:
        return None
    return max(detections, key=lambda d: (d.confidence, d.area))
