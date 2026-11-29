from ..detection.base import pick_primary
from .base import SELECTORS, TargetSelector


@SELECTORS.register("primary", title="Найбільший / найвпевненіший",
                    tip="На кожному кадрі окремо: об'єкт з найбільшою впевненістю, при рівності — "
                        "найбільший. Пам'яті немає: якщо об'єктів кілька, камера може перескакувати.")
class PrimarySelector(TargetSelector):
    """Без пам'яті: pick_primary на кожному кадрі (поведінка до появи селекторів).

    Слабка детекція (Detection.weak) -- лише якщо сильних немає і вона на місці останньої
    цілі (TargetSelector._filter_weak).
    """

    def select(self, detections, frame, timestamp, ctx=None):
        detections = self._filter_weak(detections, timestamp)
        chosen = pick_primary([d for d in detections if not d.weak]) or pick_primary(detections)
        self._remember(chosen, timestamp)
        return chosen

    def reset(self):
        self._weak_ref = None
