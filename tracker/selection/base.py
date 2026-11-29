from abc import ABC, abstractmethod
from typing import List, Optional

from .. import config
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
    _weak_ref = None  # (остання обрана детекція, час останньої СИЛЬНОЇ) -- для _filter_weak

    @abstractmethod
    def select(self, detections: List[Detection], frame, timestamp: float,
               ctx: Optional[FrameContext] = None) -> Optional[Detection]:
        ...

    def reset(self) -> None:
        """Забути стан (напр. після повернення додому)."""

    # ---- слабкі детекції (Detection.weak, config.DET_CONF_LOW) ----
    def _filter_weak(self, detections, timestamp):
        """Лишає сильні детекції і щонайбільше одну слабку -- продовження останньої цілі.

        Слабка проходить, якщо: ціль була обрана не довше DET_WEAK_KEEP_S тому (рахується від
        останньої сильної -- ланцюжок слабких не тягнеться довго), жодна сильна не перекриває
        останню ціль, а слабка перекриває (IoU ≥ DET_WEAK_IOU або центр у межах половини її
        розміру). Так низька впевненість (зміна світла, розмиття) не губить людину, але
        слабка рамка ніколи не стає новою ціллю.
        """
        if not any(d.weak for d in detections):
            return detections
        strong = [d for d in detections if not d.weak]
        ref = self._weak_ref
        if ref is None or timestamp - ref[1] > config.DET_WEAK_KEEP_S:
            return strong
        last = ref[0]
        if any(_near(d, last) for d in strong):
            return strong
        weak = [d for d in detections if d.weak and _near(d, last)]
        if not weak:
            return strong
        return strong + [max(weak, key=lambda d: (_iou(d, last), d.confidence))]

    def _remember(self, chosen, timestamp):
        """Запам'ятати обрану детекцію для _filter_weak (викликати наприкінці select)."""
        if chosen is None:
            return
        if not chosen.weak or self._weak_ref is None:
            self._weak_ref = (chosen, timestamp)
        else:
            self._weak_ref = (chosen, self._weak_ref[1])

    def _event(self, type_, details=""):
        if self.event_listener is not None:
            try:
                self.event_listener(type_, details)
            except Exception as exc:  # noqa: BLE001 -- логування не має ламати конвеєр
                print(f"Помилка запису події {type_}: {exc}")


def _iou(a, b):
    ix = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def _near(d, last):
    """Рамка d -- те саме місце, що last: IoU ≥ DET_WEAK_IOU або центр у межах половини розміру last."""
    if _iou(d, last) >= config.DET_WEAK_IOU:
        return True
    (cx, cy), (lx, ly) = d.center, last.center
    return abs(cx - lx) <= 0.5 * max(last.w, 1) and abs(cy - ly) <= 0.5 * max(last.h, 1)
