"""Пошук втраченої цілі: камера оглядає передню півсферу, як радар.

Коли ціль не видно довше SEARCH_DELAY_S, регулятор перестає стояти на місці і веде
камеру змійкою: pan проходить від краю до краю (SEARCH_PAN_MIN..MAX) на одному «поясі»
tilt, потім камера зсувається на сусідній пояс і йде назад. Пояси рівномірно покривають
передню півсферу від горизонту до SEARCH_TILT_MIN з перекриттям поля зору по вертикалі
(SEARCH_ROW_OVERLAP · VFOV між поясами), тож ціль, що висить нерухомо, точно потрапить
у кадр за один прохід. Після крайнього пояса напрямок по поясах змінюється (туди-назад).

Пошук починається з пояса, найближчого до поточного нахилу камери, і спершу йде в той бік,
куди ціль рухалась або де вона була в кадрі востаннє (там вона найімовірніше). Швидкість
SEARCH_SPEED_DEG_S -- така, щоб ціль пробула в кадрі десятки кадрів і детектор встиг її
побачити (60° поля зору при 40 °/с -- 1.5 с, ~45 кадрів).

Модуль лише рахує задані кути; рух дає регулятор (PanTiltController), який передає їх драйверу.
"""

import math

from .. import config


def search_rows(vfov_deg=None):
    """Кути tilt поясів пошуку, від горизонту вгору (спадають: TILT_LEVEL = 180° -- горизонт)."""
    vfov = config.CAMERA_VFOV_DEG if vfov_deg is None else vfov_deg
    # Верхній пояс (за шкалою tilt) -- нижній край кадру трохи нижче горизонту.
    top = min(config.TILT_MAX, config.SEARCH_TILT_MAX) - config.SEARCH_EDGE_FRAC * vfov
    bottom = max(config.TILT_MIN, config.SEARCH_TILT_MIN)
    top = max(top, bottom)
    step = max(1.0, config.SEARCH_ROW_OVERLAP * vfov)
    n = max(1, math.ceil((top - bottom) / step - 1e-9) + 1) if top > bottom else 1
    if n == 1:
        return [top]
    return [top - (top - bottom) * i / (n - 1) for i in range(n)]


class RadarSearch:
    """Змійка по поясах передньої півсфери. start() -- почати з поточних кутів, step(dt) -- наступні кути."""

    def __init__(self, speed_deg_s=None):
        self.speed = config.SEARCH_SPEED_DEG_S if speed_deg_s is None else speed_deg_s
        self.pan = self.tilt = 0.0
        self.rows = []
        self._row = 0
        self._row_step = 1
        self._dir = 1
        self._shifting = False  # True -- переходимо на сусідній пояс, False -- проходимо пояс по pan
        self.started_at = None

    def _pan_limits(self):
        return (max(config.PAN_MIN, config.SEARCH_PAN_MIN), min(config.PAN_MAX, config.SEARCH_PAN_MAX))

    def start(self, pan, tilt, direction=0, now=None):
        """Почати пошук з кутів (pan, tilt). direction -- +1/−1: у який бік pan іти спершу (0 -- у дальший)."""
        self.pan, self.tilt = float(pan), float(tilt)
        self.rows = search_rows()
        self._row = min(range(len(self.rows)), key=lambda i: abs(self.rows[i] - tilt))
        # Від горизонту (індекс 0) -- вгору; з верхнього пояса -- назад до горизонту.
        self._row_step = 1 if self._row < len(self.rows) - 1 else -1
        lo, hi = self._pan_limits()
        if direction == 0:
            direction = 1 if hi - self.pan >= self.pan - lo else -1
        self._dir = 1 if direction > 0 else -1
        self._shifting = False
        self.started_at = now

    def _waypoint(self):
        lo, hi = self._pan_limits()
        if self._shifting:
            return self.pan, self.rows[self._row]
        return (hi if self._dir > 0 else lo), self.rows[self._row]

    def _advance(self):
        """Точку досягнуто: кінець пояса -- перейти на сусідній; новий пояс -- пройти його в інший бік."""
        if self._shifting:
            self._shifting = False
            return
        self._dir = -self._dir
        if len(self.rows) > 1:
            nxt = self._row + self._row_step
            if not 0 <= nxt < len(self.rows):
                self._row_step = -self._row_step
                nxt = self._row + self._row_step
            self._row = nxt
            self._shifting = True

    def step(self, dt):
        """Зсунути задані кути на dt секунд уздовж маршруту зі швидкістю speed. Повертає (pan, tilt)."""
        budget = self.speed * max(0.0, dt)
        for _ in range(8):  # кілька точок маршруту за один крок -- лише при великому dt
            wp_pan, wp_tilt = self._waypoint()
            dp, dtl = wp_pan - self.pan, wp_tilt - self.tilt
            dist = math.hypot(dp, dtl)
            if dist <= budget or dist < 1e-6:
                self.pan, self.tilt = wp_pan, wp_tilt
                budget -= dist
                self._advance()
                if budget <= 1e-9:
                    break
            else:
                self.pan += dp / dist * budget
                self.tilt += dtl / dist * budget
                break
        return self.pan, self.tilt
