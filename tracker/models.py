"""Структури даних, якими обмінюються компоненти системи."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Detection:
    """Один знайдений об'єкт на кадрі (вихід детектора)."""

    x: int  # bounding box у пікселях
    y: int
    w: int
    h: int
    timestamp: float  # час захоплення кадру, с (time.time())
    confidence: float = 1.0
    label: Optional[str] = None  # клас об'єкта (для YOLO)

    @property
    def center(self):
        return self.x + self.w / 2, self.y + self.h / 2

    @property
    def area(self):
        return self.w * self.h


@dataclass(frozen=True)
class Target:
    """Оцінка положення цілі (вихід предиктора, вхід контролера).

    x, y -- точка в пікселях кадру, куди має дивитися камера
    (для прогнозуючого предиктора -- вже зміщена на час затримки).
    vx, vy -- оцінка швидкості в пікселях/с, якщо предиктор її рахує.
    """

    x: float
    y: float
    timestamp: float
    vx: float = 0.0
    vy: float = 0.0
