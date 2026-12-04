"""Synchronization of the Arduino clock (micros()) with the PC clock (clock.now()).

The PC sends "T<seq>", the Arduino immediately replies "T <seq> <micros>".
The moment the Arduino read micros() lies between sending the request and
receiving the reply on the PC; the midpoint is taken (half the RTT), corrected
for the UART transfer time of the lines themselves. The "PC − MCU" offset drifts: the Uno
is clocked by a ceramic resonator (error up to ~0.5 %, i.e. up to 5 ms per
second; ≈2.47 ms/s measured on the rig), so the offset is approximated by
a line over MCU time: from each 1 s interval the request with the smallest
RTT is taken (its midpoint has the smallest uncertainty), over these points -- least squares
over the last n_bins intervals.

If a new point disagrees with the line by more than reset_s (the Arduino
rebooted and micros() started from zero, or the port buffer held
a reply from an old session), the state is reset and the synchronization starts
over (counter n_resets).
"""

import threading

import numpy as np

WRAP_US = 1 << 32  # micros() overflows once every ~71.6 min


class ClockSync:
    def __init__(self, baud, bin_s=1.0, n_bins=60, reset_s=1.0):
        self._byte_s = 10.0 / baud  # start + 8 bits + stop
        self._bin_s = bin_s
        # For each bin_s interval (by MCU time) -- the request with the smallest RTT:
        # {interval number: (t_mcu_s, offset, rtt)}. The last n_bins intervals.
        self._bins = {}
        self._n_bins = n_bins
        self._reset_s = reset_s
        self._lock = threading.Lock()
        self._ref_us = None  # last unwrapped micros(), for handling the overflow
        self._fit = None  # (a, b, t0): offset = a + b·(t_mcu_s − t0)
        self.n_updates = 0  # accepted T replies
        self.n_resets = 0  # resets due to an MCU time jump
        self.last_update = None  # clock.now() of the last accepted T reply

    def reset(self):
        """Forget everything (the Arduino rebooted): the next T reply starts the synchronization over."""
        with self._lock:
            self._reset_locked()

    def _reset_locked(self):
        self._bins.clear()
        self._ref_us = None
        self._fit = None

    def unwrap(self, t_us):
        """micros() (32 bits) -> monotonic microseconds taking overflows into account."""
        with self._lock:
            return self._unwrap(t_us)

    def _unwrap(self, t_us):
        if self._ref_us is None:
            self._ref_us = t_us
            return t_us
        # Choose the number of overflows so that the value is closest to the previous one:
        # lines arrive almost in order, the difference is always much less than 35 min.
        k = round((self._ref_us - t_us) / WRAP_US)
        value = t_us + k * WRAP_US
        if value > self._ref_us:
            self._ref_us = value
        return value

    def add(self, t_send, t_recv, t_mcu_us, req_bytes, resp_bytes):
        """One request-reply pair. t_send/t_recv -- clock.now() on the PC.

        Returns True if the point disagreed with the previous ones and the state was reset
        (most likely the Arduino rebooted).
        """
        rtt = t_recv - t_send
        # The Arduino reads micros() after receiving the whole request and before transmitting the reply.
        mid = ((t_send + req_bytes * self._byte_s) + (t_recv - resp_bytes * self._byte_s)) / 2
        with self._lock:
            t_mcu_s = self._unwrap(t_mcu_us) * 1e-6
            jumped = False
            if self._fit is not None and abs(mid - t_mcu_s - self._predict(t_mcu_s)) > self._reset_s:
                # Offset jump: micros() started from zero (reboot) or a point from
                # an old session. The old line and bins no longer describe the MCU clock.
                self._reset_locked()
                self.n_resets += 1
                jumped = True
                t_mcu_s = self._unwrap(t_mcu_us) * 1e-6
            key = int(t_mcu_s // self._bin_s)
            best = self._bins.get(key)
            if best is None or rtt < best[2]:
                self._bins[key] = (t_mcu_s, mid - t_mcu_s, rtt)
            # Keep the n_bins last intervals relative to the newest one. (Previously the
            # smallest key was removed: a point from the far "future" was then never removed.)
            newest = max(self._bins)
            for old in [k for k in self._bins if k <= newest - self._n_bins]:
                del self._bins[old]
            self._refit()
            self.n_updates += 1
            self.last_update = t_recv
            return jumped

    def _predict(self, t_mcu_s):
        a, b, t0 = self._fit
        return a + b * (t_mcu_s - t0)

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
        """How much faster the MCU clock runs than the PC, parts per million."""
        fit = self._fit
        return None if fit is None else -fit[1] * 1e6

    def stats(self, now=None):
        """Synchronization state for runtime.json and the clock_sync event (dict, values -- numbers or None)."""
        with self._lock:
            bins = list(self._bins.values())
            fit = self._fit
        span = (max(v[0] for v in bins) - min(v[0] for v in bins)) if bins else None
        return {
            "drift_ppm": None if fit is None else round(float(-fit[1]) * 1e6, 1),
            "n_bins": len(bins),
            "span_s": None if span is None else round(span, 1),
            "rtt_min_s": min((float(v[2]) for v in bins), default=None),
            "n_updates": self.n_updates,
            "n_resets": self.n_resets,
            "last_update_age_s": (None if now is None or self.last_update is None
                                  else round(now - self.last_update, 3)),
        }

    def to_pc(self, t_mcu_us):
        """Arduino micros() -> PC clock.now() time, s. None if there is no synchronization yet."""
        with self._lock:
            if self._fit is None:
                return None
            t_mcu_s = self._unwrap(t_mcu_us) * 1e-6
            return t_mcu_s + self._predict(t_mcu_s)
