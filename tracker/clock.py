"""The single clock of the system.

All timestamps on the PC (frame, angle measurement, command, log) are taken
from clock.now(): monotonic perf_counter, seconds (float). Arduino time
(micros()) is converted to this scale via synchronization (ClockSync).

All waiting goes through clock.sleep(), so the whole pipeline can also run in simulated
time (VirtualClock, the offline servo twin): sleeping then just moves the clock.
"""

import time

now = time.perf_counter
sleep = time.sleep


class VirtualClock:
    """Simulated time: nothing waits, sleep() and advance() move the clock. Single-threaded use only."""

    def __init__(self, start=1000.0):
        self.t = float(start)

    def now(self):
        return self.t

    def advance(self, dt):
        if dt > 0:
            self.t += dt

    sleep = advance


def install(virtual):
    """Replaces the system clock with a VirtualClock for the whole process (undo -- restore())."""
    global now, sleep
    now, sleep = virtual.now, virtual.sleep


def restore():
    global now, sleep
    now, sleep = time.perf_counter, time.sleep
