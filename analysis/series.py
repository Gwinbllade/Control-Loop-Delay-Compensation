"""Зведення серії тесту (GUI «🧪 Тест…», tools/run_series.py): summary.csv, справність, повтори.

Без Qt: користуються gui_testmode.SeriesWorker, tools/run_series.py і analyze.py summary.
Рядок summary.csv = параметри прогону з плану (TestPlan.runs) + метрики SUMMARY_METRICS
(analysis.metrics.run_metrics) + справність VALIDITY_COLUMNS (analysis/validity.py).
Зіпсовані прогони (valid = False) у зведенні лишаються, але середні за групами їх не беруть
(group_means, вікно результатів).
"""

import os
import time

import pandas as pd

from tracker import clock, config

from .io import load_run
from .metrics import run_metrics
from .validity import run_validity

# Колонки зведення: ключ run_metrics -> (підпис, формат, «більше -- краще»). У вікні результатів
# показуються лише колонки з даними (напр. ω_max -- лише C1, перерегулювання -- лише за зупинок цілі).
SUMMARY_METRICS = [
    ("e_mean_abs", "Похибка, °", "{:.2f}", False),
    ("e_p95", "p95, °", "{:.2f}", False),
    ("fov_ratio", "Ціль у кадрі", "{:.0%}", True),
    ("center_ratio", "У центрі", "{:.0%}", True),
    ("n_losses", "Втрат", "{:.1f}", False),
    ("detect_ratio", "Детекція", "{:.0%}", True),
    ("e_rms", "СКЗ похибки, °", "{:.2f}", False),
    ("pred_err_rms", "Похибка прогнозу, °", "{:.2f}", False),
    ("omega_max", "ω_max, °/с", "{:.0f}", True),
    ("omega_max_lf", "ω_max (≤5 % без цілі), °/с", "{:.0f}", True),
    ("lost_frac_fast", "Без цілі на 80–90 °/с", "{:.0%}", False),
    ("overshoot_deg", "Перерегулювання, °", "{:.2f}", False),
    ("settle_s", "Встановлення ±1°, с", "{:.2f}", False),
    ("t_reacq_mean", "Тривалість втрати, с", "{:.2f}", False),
    ("t_reappear_detect_mean", "Виявлення після появи, с", "{:.2f}", False),
]
# Справність прогону: не метрики якості, а ознака, чи брати прогін у порівняння.
VALIDITY_COLUMNS = ["valid", "invalid_reason", "stall_s", "frame_loss_ratio", "cpu_load"]


def summary_row(path, r):
    """Рядок summary.csv: параметри прогону r (dict з плану) + метрики + справність.

    Ключ r["_invalid_reason"] (серія зупинила прогін через зависання серво) робить прогін
    зіпсованим, навіть якщо офлайн-перевірка цього не бачить (короткий прогін).
    """
    res = run_metrics(load_run(path))
    s = res[0] if isinstance(res, tuple) else res
    row = {"run": os.path.basename(path), **{k: v for k, v in r.items() if not k.startswith("_")}}
    row.update({k: s.get(k) for k, *_ in SUMMARY_METRICS})
    row.update({k: s.get(k) for k in VALIDITY_COLUMNS})
    if r.get("_invalid_reason") and row.get("valid") is not False:
        row.update(valid=False, invalid_reason=r["_invalid_reason"])
    return row


def summarize_series(series_dir, done_runs):
    """Метрики кожного прогону [(шлях, параметри)] -> summary.csv у папці серії; повертає DataFrame."""
    df = pd.DataFrame([summary_row(path, r) for path, r in done_runs])
    df.to_csv(os.path.join(series_dir, "summary.csv"), index=False, encoding="utf-8-sig")
    return df


def check_run(path):
    """Справність щойно записаного прогону (для повтору в серії): dict run_validity."""
    return run_validity(load_run(path))


def retire_invalid(path, attempt):
    """Перейменовує зіпсовану спробу на <назва>__invalid<k>; повертає новий шлях.

    Папка лишається (переглядач її бачить як прогін), але в зведення серії не йде.
    """
    new = f"{path}__invalid{attempt}"
    k = attempt
    while os.path.exists(new):
        k += 1
        new = f"{path}__invalid{k}"
    os.replace(path, new)
    return new


class StallGuard:
    """Обгортка on_frame для pipeline.run: кінець прогону, щойно серво зависло (SERIES_STOP_ON_STALL).

    Драйвер рахує зависання з відкриття порту (stall_count) і знає, чи висить вісь зараз (stalled):
    зависання могло початися ще між прогонами, під час повернення додому, як 02.12.2026.
    tripped -- прогін зупинено через зависання (тоді він зіпсований незалежно від офлайн-перевірки:
    за короткий прогін вікна StallDetector може не набратися).
    """

    def __init__(self, driver, on_frame=None):
        self.driver = driver
        self.on_frame = on_frame
        self.start_count = getattr(driver, "stall_count", 0)
        self.tripped = False

    def __call__(self, state):
        if self.on_frame is not None and self.on_frame(state) is False:
            return False
        if not config.SERIES_STOP_ON_STALL:
            return None
        if getattr(self.driver, "stall_count", 0) > self.start_count or getattr(self.driver, "stalled", False):
            self.tripped = True
            return False
        return None


def run_verdict(path, guard=None):
    """Справність записаного прогону з урахуванням дострокової зупинки через зависання."""
    v = check_run(path)
    if guard is not None and guard.tripped:
        v.update(valid=False, invalid_reason="; ".join(
            ["серво зависло, прогін зупинено"] + [r for r in v["invalid_reason"].split("; ")
                                                  if r and not r.startswith("stall")]))
    return v


def wait_servo_ready(driver, home, timeout=None, stop=None):
    """Паркує серво додому і чекає, поки обидві осі доїдуть і не висять; True -- готово.

    Між повторами зіпсованого прогону: дає серво охолонути/звільнитися і не починає новий
    прогін, поки вал не відповідає командам (інакше повтор зіпсувався б так само).
    """
    timeout = config.SERIES_RETRY_PAUSE_S if timeout is None else timeout
    try:
        driver.park(*home)
    except Exception:  # noqa: BLE001 -- драйвер міг закритися; тоді й чекати нічого
        return False
    t_end = clock.now() + timeout
    while clock.now() < t_end:
        if stop is not None and stop.is_set():
            return False
        m = driver.angles_at(clock.now())
        if m is not None and not getattr(driver, "stalled", False) and \
                max(abs(m[0] - home[0]), abs(m[1] - home[1])) <= config.HOME_TOLERANCE_DEG:
            return True
        time.sleep(0.1)
    return False


def valid_only(df):
    """Лише справні прогони (без колонки valid -- усі: серії до 02.12.2026)."""
    if "valid" not in df:
        return df
    ok = df["valid"].map(lambda v: str(v).strip().lower() not in ("false", "0", "0.0"))
    return df[ok]


__all__ = ["SUMMARY_METRICS", "VALIDITY_COLUMNS", "summary_row", "summarize_series", "check_run",
           "retire_invalid", "StallGuard", "run_verdict", "wait_servo_ready", "valid_only"]
