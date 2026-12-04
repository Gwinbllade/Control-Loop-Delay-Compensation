"""The single clock of the system.

All timestamps on the PC (frame, angle measurement, command, log) are taken
from clock.now(): monotonic perf_counter, seconds (float). Arduino time
(micros()) is converted to this scale via synchronization (ClockSync).
"""

import time

now = time.perf_counter
