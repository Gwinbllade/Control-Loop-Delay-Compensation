"""Структури даних, якими обмінюються компоненти системи."""

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple


@dataclass(frozen=True)
class Detection:
    """Один знайдений об'єкт на кадрі (вихід детектора)."""

    x: int  # bounding box у пікселях
    y: int
    w: int
    h: int
    timestamp: float  # час захоплення кадру, с (clock.now())
    confidence: float = 1.0
    label: Optional[str] = None  # клас об'єкта (для YOLO)
    track_id: Optional[int] = None  # номер супроводжуваного об'єкта (виставляє селектор цілі)
    # Слабка детекція: conf_low ≤ confidence < поріг детектора (config.DET_CONF_LOW). Селектор
    # бере її лише як продовження наявної цілі (tracker/selection/base.py, _filter_weak).
    weak: bool = False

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
    omega_p, omega_t -- кутова швидкість цілі, °/с у шкалі серво, для прямого
             зв'язку (feedforward) у регуляторі; None -- прямого зв'язку немає.
    ff_gain -- коефіцієнт прямого зв'язку, який просить предиктор; None --
             config.FF_GAIN (за замовчуванням 0, тобто вимкнено).
    """

    x: float
    y: float
    timestamp: float
    vx: float = 0.0
    vy: float = 0.0
    omega_p: Optional[float] = None
    omega_t: Optional[float] = None
    ff_gain: Optional[float] = None


@dataclass(frozen=True)
class FrameContext:
    """Що відомо про кадр, крім самого зображення (рахує TrackingPipeline).

    theta -- виміряні потенціометрами кути серво (pan, tilt), ° на момент
             зйомки кадру: driver.angles_at(t_cap - CAMERA_DELAY_S); None --
             зворотного зв'язку немає. Дає абсолютний кут цілі
             phi = theta + (alpha, beta) (tracker.geometry), не залежний від
             повороту самої камери.
    cmd   -- задані регулятором кути (pan, tilt) на момент перед цим кадром.
    frame_size -- (ширина, висота) кадру, px.
    horizon_s  -- горизонт прогнозу, с (--horizon).
    theta_at   -- driver.angles_at: виміряні кути на довільний момент (історія
                  ~FEEDBACK_HISTORY_S) або None; потрібна предикторам, що самі
                  уточнюють момент зйомки (tracker/prediction/taimm).
    luma       -- середня яскравість кадру 0–255 (tracker.lighting.frame_luma) або None.
    light_t    -- момент останньої різкої зміни освітлення (LightMonitor) або None.
    light_changed -- на цьому кадрі почалася нова зміна освітлення (подія light_change).
    """

    t_cap: float
    frame_size: Tuple[int, int]
    theta: Optional[Tuple[float, float]] = None
    cmd: Optional[Tuple[float, float]] = None
    horizon_s: float = 0.0
    theta_at: Optional[Callable[[float], Optional[Tuple[float, float]]]] = field(
        default=None, repr=False, compare=False)
    luma: Optional[float] = None
    light_t: Optional[float] = None
    light_changed: bool = False

    def light_recent(self, t=None, window=None):
        """Чи була різка зміна освітлення за останні window секунд (за замовч. LIGHT_HOLD_S)."""
        if self.light_t is None:
            return False
        from . import config
        t = self.t_cap if t is None else t
        return t - self.light_t <= (config.LIGHT_HOLD_S if window is None else window)

    @property
    def angles(self):
        """Найкраща відома орієнтація камери: виміряна, інакше задана."""
        return self.theta if self.theta is not None else self.cmd
