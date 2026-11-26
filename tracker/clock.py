"""Єдиний годинник системи.

Усі мітки часу на ПК (кадр, вимірювання кута, команда, лог) беруться
з clock.now(): монотонний perf_counter, секунди (float). Час Arduino
(micros()) переводиться в цю шкалу через синхронізацію (ClockSync).
"""

import time

now = time.perf_counter
