"""Серія тесту без GUI: той самий цикл, що «🧪 Тест…» (SeriesWorker у gui_testmode.py), зі справжніми серво.

Кожен предиктор -- окрема серія (ітерація) у папці групи: <група>/<NN>_<предиктор>/ з plan.json, прогонами
і summary.csv (run_metrics, як у GUI; вікно результатів і переглядач її відкривають). Предиктори
проганяються по черзі; драйвер серво відкривається один раз на запуск.

Прогони одного предиктора: швидкості × повтори без зміни швидкості (speed_var = 0), плюс
--accel-var > 0 -- по --accel-repeats прогонів на кожну швидкість зі зміною швидкості ±accel-var %
(ціль розганяється і гальмує, SpeedProfile). Порядок: повтор -> швидкість (як у GUI), потім розгін.

  python tools/run_series.py --port COM3 --scenario complex_front --predictors ema taimm \\
      --speeds 2 6 --repeats 5 --duration 60 --accel-var 50 --group runs/front60_20261202
  python tools/run_series.py ... --predictors pred_ang_ab --index 6   # одна ітерація з номером 06
  python tools/run_series.py ... --predictors taimm --predictor-param sigma_tau=0.05 --tag old   # -> NN_taimm_old
  python tools/run_series.py ... --latencies 100 200 --known-delay --tag known   # затримку камери задано правильно

Зіпсований прогін (зависання серво -- прогін зупиняється одразу, втрата кадрів, mcu_reset,
feedback_fault; analysis/validity.py) повторюється до config.SERIES_MAX_RETRIES разів, спроби лишаються
з суфіксом __invalid<k>.

Запускати з кореня проєкту. COM3 не має бути зайнятий GUI чи іншим процесом.
"""

import argparse
import json
import os
import sys
import threading
import traceback
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.series import (StallGuard, retire_invalid, run_verdict, summarize_series,  # noqa: E402
                             wait_servo_ready)
from gui_testmode import run_name  # noqa: E402
from tracker import config  # noqa: E402
from tracker.pipeline import PipelineOptions, build_pipeline  # noqa: E402
from tracker.prediction import PREDICTORS  # noqa: E402
from tracker.registry import parse_params  # noqa: E402
from tracker.runlog import finish_run_logging, run_config, start_run_logging  # noqa: E402
from tracker.sim import SimParams, settings  # noqa: E402

# Предиктори, які порівнюються в GUI (без box -- він для людей, gui.HIDDEN_PREDICTORS).
DEFAULT_PREDICTORS = ["ema", "pred_img_ema", "pred_img_ab", "pred_img_kalman", "pred_ang_ema", "pred_ang_ab",
                      "pred_ang_kalman", "taimm"]
SUMMARY_COLUMNS = ["run", "speed", "speed_var", "latency_ms", "known_delay", "repeat", "e_mean_abs", "e_p95", "fov_ratio", "center_ratio",
                   "n_losses", "valid", "invalid_reason"]


def plan_runs(args, predictor):
    """Прогони одного предиктора: dict як у TestPlan.runs()."""
    base = {"scenario": args.scenario, "predictor": predictor, "distance": args.distance, "height": args.height,
            "horizon_ms": int(round(args.horizon * 1000))}
    runs = [dict(base, speed=v, speed_var=0, latency_ms=lat, repeat=rep)
            for rep in range(1, args.repeats + 1) for v in args.speeds for lat in args.latencies]
    if args.accel_var > 0:
        runs += [dict(base, speed=v, speed_var=args.accel_var, latency_ms=lat, repeat=rep)
                 for rep in range(1, args.accel_repeats + 1) for v in args.speeds for lat in args.latencies]
    for r in runs:
        # known_delay -- регулятор і предиктор знають справжню затримку камери (CAMERA_DELAY_S = latency),
        # інакше вважають CAMERA_DELAY_S симуляції (50 мс), як у серії тесту GUI.
        r["known_delay"] = bool(args.known_delay)
    return runs


def run_predictor(args, series_dir, predictor, driver, stop):
    """Одна ітерація: усі прогони предиктора в series_dir; повертає (driver, виконані прогони)."""
    runs = plan_runs(args, predictor)
    os.makedirs(series_dir, exist_ok=True)
    with open(os.path.join(series_dir, "plan.json"), "w", encoding="utf-8") as fh:
        json.dump({"scenarios": [args.scenario], "predictors": [predictor], "speeds": args.speeds,
                   "speed_vars": [0] + ([args.accel_var] if args.accel_var > 0 else []),
                   "distances": [args.distance], "heights": [args.height], "horizon_s": args.horizon,
                   "duration_s": args.duration, "repeats": args.repeats, "accel_repeats": args.accel_repeats,
                   "latencies_ms": args.latencies, "known_delay": bool(args.known_delay),
                   "predictor_params": args.params,
                   "tool": "tools/run_series.py", "runs": runs}, fh, ensure_ascii=False, indent=2)
    base_sim = SimParams(640, 480, 60.0, 30.0, args.distance, args.speeds[0], args.height,
                         settings.DEFAULT_TARGET_SIZE_M, args.latencies[0] / 1000.0, 0.0)
    meta = PREDICTORS.meta(predictor)
    done, pipe, logger = [], None, None
    try:
        for i, r in enumerate(runs, 1):
            if stop.is_set():
                break
            sim = base_sim.with_(speed_m_s=r["speed"], speed_var=r["speed_var"] / 100.0,
                                 latency_s=r["latency_ms"] / 1000.0)
            opts = PipelineOptions(source="sim", driver=args.driver, port=args.port, scenario=args.scenario,
                                   sim_params=sim, detector="red_blob", selector="primary", predictor=predictor,
                                   predictor_params=dict(args.params), horizon_s=args.horizon,
                                   camera_delay_s=r["latency_ms"] / 1000.0 if args.known_delay else None)
            # Зіпсований прогін (зависання серво, втрата кадрів, mcu_reset, feedback_fault) -- повтор,
            # як у серії тесту GUI (analysis/series.py).
            for attempt in range(1, config.SERIES_MAX_RETRIES + 2):
                pipe = build_pipeline(opts, log=lambda *a: None, driver=driver)
                driver = pipe.driver
                cfg = run_config(pipe, source="sim", driver=args.driver, mode=meta.get("mode", "reactive"),
                                 horizon_s=args.horizon, filter_name=meta.get("filter", "ema"),
                                 scenario=args.scenario, repeat=r["repeat"], sim_params=sim, port=args.port,
                                 duration_s=args.duration,
                                 note=f"test {os.path.basename(os.path.dirname(series_dir))}/{predictor}", opts=opts)
                cfg["test"] = dict(r, index=i, attempt=attempt,
                                   series=os.path.relpath(series_dir, os.path.dirname(args.group)))
                logger = start_run_logging(pipe, series_dir, cfg, run_name(i, r))
                pipe.home(details="старт")
                guard = StallGuard(driver)
                n = pipe.run(stop, on_frame=guard, duration=args.duration)
                finish_run_logging(pipe, logger)
                # Драйвер живе далі -- відв'язати від закритого запису до наступного прогону.
                driver.sample_listener = driver.echo_listener = driver.event_listener = None
                path = logger.path
                logger = None
                pipe.camera.close()
                pipe = None
                if stop.is_set():
                    break
                verdict = run_verdict(path, guard)
                if verdict["valid"] or attempt > config.SERIES_MAX_RETRIES:
                    extra = {} if verdict["valid"] else {"_invalid_reason": verdict["invalid_reason"]}
                    done.append((path, dict(r, attempt=attempt, **extra)))
                    bad = "" if verdict["valid"] else f" -- ЗІПСОВАНИЙ ({verdict['invalid_reason']})"
                    print(f"  {i}/{len(runs)} {run_name(i, r)}: {n} кадрів{bad}", flush=True)
                    break
                retired = retire_invalid(path, attempt)
                print(f"  {i}/{len(runs)} {run_name(i, r)}: зіпсований ({verdict['invalid_reason']}) -> "
                      f"{os.path.basename(retired)}, повтор {attempt}/{config.SERIES_MAX_RETRIES}", flush=True)
                if not wait_servo_ready(driver, settings.SIM_HOME, stop=stop):
                    print(f"     серво не доїхали додому за {config.SERIES_RETRY_PAUSE_S:.0f} с -- повтор однаково",
                          flush=True)
    finally:
        if pipe is not None:
            for action in (lambda: finish_run_logging(pipe, logger), pipe.camera.close):
                try:
                    action()
                except Exception:
                    traceback.print_exc()
    if done:
        df = summarize_series(series_dir, done)
        print(df[[c for c in SUMMARY_COLUMNS if c in df]].round(3).to_string(index=False), flush=True)
    return driver, done


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description="Серія тесту без GUI: предиктор за предиктором, справжні серво")
    p.add_argument("--port", default=None, help="COM-порт Arduino (обов'язковий для справжніх серво)")
    p.add_argument("--virtual", action="store_true",
                   help="Віртуальні серво замість Arduino -- лише для перевірки скрипта без обладнання")
    p.add_argument("--scenario", default="complex_front", choices=settings.SCENARIOS)
    p.add_argument("--predictors", nargs="+", default=DEFAULT_PREDICTORS,
                   help="Предиктори в порядку ітерацій (за замовч. 8 предикторів GUI)")
    p.add_argument("--index", type=int, default=1, help="Номер першої ітерації (NN у назві підпапки)")
    p.add_argument("--speeds", nargs="+", type=float, default=[2.0, 6.0], help="м/с")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--duration", type=float, default=60.0, help="с на прогін")
    p.add_argument("--accel-var", type=int, default=0,
                   help="Зміна швидкості ±%% для додаткових прогонів з розгоном (0 -- без них)")
    p.add_argument("--accel-repeats", type=int, default=1, help="Прогонів з розгоном на кожну швидкість")
    p.add_argument("--distance", type=float, default=12.0, help="м")
    p.add_argument("--height", type=float, default=3.0, help="м")
    p.add_argument("--horizon", type=float, default=0.274, help="Горизонт прогнозу, с")
    p.add_argument("--latency", type=float, default=0.05, help="Затримка віртуальної камери, с (одна)")
    p.add_argument("--latencies", nargs="+", type=int, default=None, metavar="МС",
                   help="Кілька затримок віртуальної камери, мс (фактор, як «Затримка камери» вікна тесту); "
                        "замінює --latency")
    p.add_argument("--known-delay", action="store_true",
                   help="Регулятор і предиктор знають справжню затримку камери (CAMERA_DELAY_S = затримка "
                        "прогону); без прапорця вважають 50 мс, як у серії тесту GUI (блок G)")
    p.add_argument("--group", default=None, help="Папка групи (за замовч. runs/series_<час>)")
    p.add_argument("--predictor-param", nargs="*", default=[], metavar="K=V",
                   help="Параметри конструктора предиктора, напр. sigma_tau=0.05 sigma_m=150 (як у main.py)")
    p.add_argument("--tag", default="", help="Суфікс назви ітерації: <NN>_<предиктор>_<tag>")
    args = p.parse_args(argv)
    args.params = parse_params(args.predictor_param)
    args.latencies = args.latencies or [int(round(args.latency * 1000))]
    args.driver = "virtual" if args.virtual else "serial"
    if not args.virtual and not args.port:
        p.error("потрібен --port (або --virtual для перевірки без обладнання)")
    args.group = args.group or os.path.join("runs", "series_" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    unknown = [x for x in args.predictors if x not in PREDICTORS.names()]
    if unknown:
        p.error(f"невідомі предиктори: {unknown}")

    stop, driver = threading.Event(), None
    try:
        for k, pred in enumerate(args.predictors, args.index):
            series_dir = os.path.join(args.group, f"{k:02d}_{pred}" + (f"_{args.tag}" if args.tag else ""))
            print(f"ітерація {k:02d}: {pred} -> {series_dir}", flush=True)
            driver, done = run_predictor(args, series_dir, pred, driver, stop)
            print(f"готово: {series_dir}, {len(done)} з {len(plan_runs(args, pred))} прогонів", flush=True)
    except KeyboardInterrupt:
        stop.set()
    finally:
        if driver is not None:
            try:
                driver.park(*settings.SIM_HOME)  # додому повільно, як pipeline.home(wait=False)
                driver.close()
            except Exception:
                traceback.print_exc()


if __name__ == "__main__":
    main()
