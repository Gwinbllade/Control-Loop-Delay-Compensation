"""Синхронізація годинника Arduino (micros()) з годинником ПК (clock.now()).

ПК надсилає "T<seq>", Arduino одразу відповідає "T <seq> <micros>".
Момент, коли Arduino зчитала micros(), лежить між надсиланням запиту і
отриманням відповіді на ПК; береться середина (половина RTT), поправлена
на час передавання самих рядків по UART. Зсув "ПК − МК" дрейфує: Uno
тактується керамічним резонатором (похибка до ~0.5 %, тобто до 5 мс за
секунду), тому зсув апроксимується прямою за часом МК: з кожного
інтервалу в 1 с береться запит з найменшим RTT (у нього найменша
невизначеність середини), по цих точках -- МНК.
"""

import threading
from collections import deque

import numpy as np

WRAP_US = 1 << 32  # micros() переповнюється раз на ~71.6 хв


class ClockSync:
    def __init__(self, baud, bin_s=1.0, n_bins=60):
        self._byte_s = 10.0 / baud  # старт + 8 біт + стоп
        self._bin_s = bin_s
        # Для кожного інтервалу bin_s (за часом МК) -- запит з найменшим RTT:
        # {номер інтервалу: (t_mcu_s, offset, rtt)}. Останні n_bins інтервалів.
        self._bins = {}
        self._n_bins = n_bins
        self._lock = threading.Lock()
        self._ref_us = None  # останній розгорнутий micros(), для обробки переповнення
        self._fit = None  # (a, b, t0): offset = a + b·(t_mcu_s − t0)

    def unwrap(self, t_us):
        """micros() (32 біти) -> монотонні мікросекунди з урахуванням переповнень."""
        with self._lock:
            return self._unwrap(t_us)

    def _unwrap(self, t_us):
        if self._ref_us is None:
            self._ref_us = t_us
            return t_us
        # Обираємо кількість переповнень так, щоб значення було найближче до попереднього:
        # рядки приходять майже по порядку, різниця завжди набагато менша за 35 хв.
        k = round((self._ref_us - t_us) / WRAP_US)
        value = t_us + k * WRAP_US
        if value > self._ref_us:
            self._ref_us = value
        return value

    def add(self, t_send, t_recv, t_mcu_us, req_bytes, resp_bytes):
        """Одна пара запит-відповідь. t_send/t_recv -- clock.now() на ПК."""
        rtt = t_recv - t_send
        # Arduino читає micros() після прийому всього запиту і до передавання відповіді.
        mid = ((t_send + req_bytes * self._byte_s) + (t_recv - resp_bytes * self._byte_s)) / 2
        with self._lock:
            t_mcu_s = self._unwrap(t_mcu_us) * 1e-6
            key = int(t_mcu_s // self._bin_s)
            best = self._bins.get(key)
            if best is None or rtt < best[2]:
                self._bins[key] = (t_mcu_s, mid - t_mcu_s, rtt)
            while len(self._bins) > self._n_bins:
                del self._bins[min(self._bins)]
            self._refit()

    def _refit(self):
        s = np.array(list(self._bins.values()))
        t0 = s[:, 0].mean()
        if len(s) >= 2 and s[:, 0].max() - s[:, 0].min() > self._bin_s:
            b, a = np.polyfit(s[:, 0] - t0, s[:, 1], 1)
        else:
            a, b = s[:, 1].mean(), 0.0
        self._fit = (a, b, t0)

    @property
    def ready(self):
        return self._fit is not None

    @property
    def rtt_min(self):
        with self._lock:
            return min((v[2] for v in self._bins.values()), default=None)

    @property
    def drift_ppm(self):
        """На скільки годинник МК іде швидше за ПК, мільйонні частки."""
        return None if self._fit is None else -self._fit[1] * 1e6

    def to_pc(self, t_mcu_us):
        """micros() Arduino -> час clock.now() ПК, с. None, якщо синхронізації ще немає."""
        with self._lock:
            if self._fit is None:
                return None
            t_mcu_s = self._unwrap(t_mcu_us) * 1e-6
            a, b, t0 = self._fit
            return t_mcu_s + a + b * (t_mcu_s - t0)
