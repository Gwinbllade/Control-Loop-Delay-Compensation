from abc import ABC, abstractmethod
from typing import List, Optional

from ..models import Detection, FrameContext
from ..registry import Registry

# Реєстр селекторів цілі: новий спосіб вибору -- новий файл у tracker/selection/
# з декоратором @SELECTORS.register("назва", title=..., tip=...).
SELECTORS = Registry("селектор цілі")


class TargetSelector(ABC):
    """Інтерфейс вибору цілі: усі детекції кадру -> одна, за якою стежить камера.

    Стоїть у конвеєрі між детектором і предиктором. Отримує кадр (щоб
    запам'ятати вигляд об'єкта) і FrameContext (кут камери на момент
    зйомки -- для положення об'єкта в абсолютних кутах).
    Повертає Detection (може виставити track_id через dataclasses.replace)
    або None -- цілі на цьому кадрі немає.

    Атрибут event_listener(type, details) виставляє логування прогону
    (start_run_logging); None -- події нікуди не пишуться. Викликайте його
    через self._event(...).
    """

    event_listener = None

    @abstractmethod
    def select(self, detections: List[Detection], frame, timestamp: float,
               ctx: Optional[FrameContext] = None) -> Optional[Detection]:
        ...

    def reset(self) -> None:
        """Забути стан (напр. після повернення додому)."""

    def _event(self, type_, details=""):
        if self.event_listener is not None:
            try:
                self.event_listener(type_, details)
            except Exception as exc:  # noqa: BLE001 -- логування не має ламати конвеєр
                print(f"Помилка запису події {type_}: {exc}")
