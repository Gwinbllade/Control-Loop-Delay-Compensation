from abc import ABC, abstractmethod
from typing import List, Optional

from ..models import Detection


class Detector(ABC):
    """Інтерфейс детектора: кадр -> список знайдених об'єктів.

    Щоб додати YOLO, створіть клас-нащадок з методом detect().
    """

    @abstractmethod
    def detect(self, frame, timestamp: float) -> List[Detection]:
        ...


def pick_primary(detections: List[Detection]) -> Optional[Detection]:
    """Обирає одну ціль для стеження: найвпевненішу, при рівності -- найбільшу."""
    if not detections:
        return None
    return max(detections, key=lambda d: (d.confidence, d.area))
