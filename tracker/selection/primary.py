from ..detection.base import pick_primary
from .base import SELECTORS, TargetSelector


@SELECTORS.register("primary", title="Найбільший / найвпевненіший",
                    tip="На кожному кадрі окремо: об'єкт з найбільшою впевненістю, при рівності — "
                        "найбільший. Пам'яті немає: якщо об'єктів кілька, камера може перескакувати.")
class PrimarySelector(TargetSelector):
    """Без пам'яті: pick_primary на кожному кадрі (поведінка до появи селекторів)."""

    def select(self, detections, frame, timestamp, ctx=None):
        return pick_primary(detections)
