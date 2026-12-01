"""Матриця експериментів (п. 5 ТЗ): послідовно запускає main.py для кожної комбінації.

  python experiments.py --tau 0.25 --main-args "--port COM3" --dry-run   показати план
  python experiments.py --tau 0.25 --main-args "--port COM3"             виконати

Кожен прогін -- окремий процес main.py з --duration і --no-display у
runs/<серія>/<сценарій>_<режим>_h<горизонт>_<фільтр>_rNN. Вже завершені
прогони (є runtime.json) пропускаються, тож серію можна перервати й
продовжити. Пари (режим, фільтр), для яких немає предиктора в
tracker.prediction.PREDICTORS, пропускаються з попередженням. Після серії: python analyze.py all runs/<серія> --tau <τ>.
"""

import argparse
import os
import shlex
import subprocess
import sys

from tracker.prediction import implemented_filters, predictor_for

SCENARIOS = ["C1", "C2", "C3", "C4", "C5"]
MODES = ["reactive", "pred_img", "pred_ang"]
HORIZON_FACTORS = [0.0, 0.5, 1.0, 1.5]  # частки τ для pred_ang
# Для pred_ang з горизонтом τ: фільтри з ТЗ плюс усі інші, зареєстровані для pred_ang
# (власні методи з tracker/prediction/ потрапляють у матрицю автоматично).
FILTERS = list(dict.fromkeys(["ema", "ab", "kalman"] + implemented_filters("pred_ang")))
# C1: ступені ω по 5 с -- тривалість задає, до якої ω дійде сценарій.
DURATIONS = {"C1": 90.0, "C2": 60.0, "C3": 60.0, "C4": 60.0, "C5": 60.0, "complex": 60.0,
             "complex_front": 60.0}
LONG_RUN = {"scenario": "C2", "mode": "pred_ang", "duration": 30 * 60.0}
# Фільтр для pred_img, розгортки горизонту pred_ang і тривалого прогону (--pred-filter).
PRED_FILTER = "kalman"


def plan(tau, repeats, scenarios, long_run=True, default_filter=PRED_FILTER):
    """Список прогонів: dict(scenario, mode, horizon, filter, repeat, duration).

    reactive -- завжди з ema (базова лінія); pred_img і розгортка горизонту
    pred_ang -- з default_filter (фільтр зі швидкістю, інакше горизонт ні на що
    не впливає); решта фільтрів -- pred_ang з горизонтом τ.
    """
    runs = []
    for scenario in scenarios:
        combos = [("reactive", 0.0, "ema"), ("pred_img", tau, default_filter)]
        combos += [("pred_ang", round(k * tau, 4), default_filter) for k in HORIZON_FACTORS]
        combos += [("pred_ang", round(tau, 4), f) for f in FILTERS if f != default_filter]
        for rep in range(1, repeats + 1):
            for mode, h, flt in combos:
                runs.append({"scenario": scenario, "mode": mode, "horizon": h, "filter": flt,
                             "repeat": rep, "duration": DURATIONS.get(scenario, 60.0)})
    if long_run:
        runs.append({"scenario": LONG_RUN["scenario"], "mode": LONG_RUN["mode"], "horizon": round(tau, 4),
                     "filter": default_filter, "repeat": 1, "duration": LONG_RUN["duration"], "long": True})
    return runs


def run_id(r):
    prefix = "long_" if r.get("long") else ""
    return f"{prefix}{r['scenario']}_{r['mode']}_h{r['horizon']:g}_{r['filter']}_r{r['repeat']:02d}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Матриця експериментів")
    parser.add_argument("--tau", type=float, required=True, help="Сумарна затримка τ_Σ, с (analyze.py latency)")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--scenarios", nargs="+", default=SCENARIOS,
                        help="Сценарії симуляції (tracker/sim/settings.SCENARIOS: complex, complex_front, "
                             "C1–C5, sweep, overhead, dome, random); за замовч. C1–C5")
    parser.add_argument("--series", default="matrix", help="Назва серії (підпапка runs/)")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--main-args", default="", help='Додаткові аргументи main.py, напр. "--port COM3"')
    parser.add_argument("--duration", type=float, default=None, help="Перевизначити тривалість кожного прогону, с")
    parser.add_argument("--no-long", action="store_true", help="Без 30-хвилинного прогону")
    parser.add_argument("--dry-run", action="store_true", help="Лише показати план")
    parser.add_argument("--pred-filter", default=PRED_FILTER,
                        help=f"Фільтр pred_img і розгортки горизонту pred_ang (за замовч. {PRED_FILTER})")
    args = parser.parse_args(argv)

    series_dir = os.path.join(args.runs_dir, args.series)
    runs = plan(args.tau, args.repeats, args.scenarios, not args.no_long, args.pred_filter)
    todo, skipped = [], {}
    for r in runs:
        if predictor_for(r["mode"], r["filter"]) is None:
            key = f"{r['mode']}/{r['filter']}"
            skipped[key] = skipped.get(key, 0) + 1
            continue
        if args.duration is not None and not r.get("long"):
            r["duration"] = args.duration
        todo.append(r)
    for key, n in skipped.items():
        print(f"Пропущено {n} прогонів {key}: такого предиктора ще немає (tracker/prediction).")
    total_s = sum(r["duration"] + 8 for r in todo)  # + старт, home, закриття
    print(f"До виконання: {len(todo)} прогонів, ~{total_s / 3600:.1f} год. Серія: {series_dir}")

    for i, r in enumerate(todo, 1):
        rid = run_id(r)
        done = os.path.exists(os.path.join(series_dir, rid, "runtime.json"))
        cmd = [sys.executable, "main.py", *shlex.split(args.main_args),
               "--scenario", r["scenario"], "--mode", r["mode"], "--horizon", str(r["horizon"]),
               "--filter", r["filter"], "--repeat", str(r["repeat"]), "--duration", str(r["duration"]),
               "--no-display", "--runs-dir", series_dir, "--run-id", rid]
        if args.dry_run:
            print(f"[{i}/{len(todo)}] {'(готово) ' if done else ''}{' '.join(cmd[1:])}")
            continue
        if done:
            continue
        if os.path.exists(os.path.join(series_dir, rid)):
            print(f"[{i}/{len(todo)}] {rid}: незавершений прогін -- перейменуйте або видаліть папку, пропускаю.")
            continue
        print(f"[{i}/{len(todo)}] {rid}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"  main.py завершився з кодом {result.returncode} -- зупиняю серію.")
            return result.returncode
    if not args.dry_run:
        print(f"Готово. Аналіз: python analyze.py all {series_dir} --tau {args.tau}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
