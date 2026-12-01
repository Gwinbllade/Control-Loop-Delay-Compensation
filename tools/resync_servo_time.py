"""Офлайн-перерахунок часу Arduino в записаних прогонах (servo.csv: t_mcu_pc, cmds.csv: t_cmd_mcu).

    python tools/resync_servo_time.py runs/<прогін>              # один прогін
    python tools/resync_servo_time.py runs/test_<час>            # серія (усі прогони всередині)
    python tools/resync_servo_time.py runs/test_<час> --dry-run  # лише показати, що зміниться
    python tools/resync_servo_time.py runs/<...> --all           # перерахувати й справні прогони

Навіщо. Якщо ClockSync драйвера не оновлював нахил (до виправлення 02.12.2026 --
коли рядок READY на старті приходив спотвореним), t_mcu_pc відставав від часу ПК
на ~2.5 мс щосекунди, і метрики, що беруть кут серво за t_mcu_pc
(analysis/metrics.py, _servo_time), були хибні.

Метод. Рядок "A" приходить на ПК не раніше, ніж через сталий мінімальний час після
micros() на МК (передавання ~45 байт по UART ≈ 3.9 мс + USB). Тому нижня обвідна
зсуву t_pc_recv − t_mcu (мінімум у кожному інтервалі 1 с часу МК) лежить на прямій
a + k·t_mcu (дрейф резонатора лінійний). Пряма -- МНК по мінімумах інтервалів, далі
t_mcu_pc = t_mcu + a + k·t_mcu − lag, де lag = мінімальна затримка рядка A
(--lag-ms, за замовчуванням 4.6 мс -- виміряно в прогонах зі справною синхронізацією,
1.12.2026: 4.47–4.84 мс; залишок обвідної від прямої ~0.1 мс).

cmds.csv: якщо є сирий micros() echo (t_cmd_mcu_us, з 02.12.2026) -- через ту саму пряму;
інакше старий t_cmd_mcu переводиться назад у micros() за парами (старий t_mcu_pc, t_mcu)
з servo.csv (інтерполяцією) і далі через нову пряму.

Оригінали зберігаються як servo.orig.csv і cmds.orig.csv (лише першого разу); повторний
запуск рахує знову з оригіналів. Прогони, де новий час відрізняється від старого менше
ніж на --min-change-ms, не змінюються (синхронізація була справною), якщо немає --all.
Кешовані метрики (summary.json, _report серії, summary.csv тесту GUI) треба перерахувати:
analyze.py all / переглядач (він сам бачить, що servo.csv новіший за summary.json).
"""

import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

WRAP_US = 1 << 32
LAG_MS = 4.6
BIN_S = 1.0


def find_run_dirs(path):
    """Папки з servo.csv: сам шлях або всі вкладені (серія, серія серій)."""
    if os.path.isfile(os.path.join(path, "servo.csv")):
        return [path]
    out = []
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith("_"))
        if "servo.csv" in files:
            out.append(root)
    return out


def unwrap_segments(t_us):
    """micros() -> монотонні мкс і номер сегмента (новий сегмент -- перезавантаження Arduino).

    Переповнення: скачок назад майже на 2^32 з кінця діапазону. Інший скачок назад
    більше ніж на 1 с -- перезавантаження: для такого сегмента своя пряма.
    """
    t = np.asarray(t_us, dtype=np.int64)
    out = np.empty(len(t), dtype=np.float64)
    seg = np.zeros(len(t), dtype=np.int64)
    add, s = 0, 0
    for i in range(len(t)):
        if i:
            d = int(t[i]) - int(t[i - 1])
            if d < -(WRAP_US // 2):
                add += WRAP_US
            elif d < -1_000_000:
                s += 1
                add = 0
        out[i] = t[i] + add
        seg[i] = s
    return out, seg


def envelope_fit(t_s, t_recv):
    """(a, k): нижня обвідна t_recv − t_s ≈ a + k·t_s. Мінімум зсуву в кожному інтервалі BIN_S."""
    off = t_recv - t_s
    df = pd.DataFrame({"t": t_s, "o": off, "b": np.floor(t_s / BIN_S).astype(np.int64)})
    g = df.loc[df.groupby("b")["o"].idxmin()]
    if len(g) >= 3 and g["t"].max() - g["t"].min() > 2 * BIN_S:
        k, a = np.polyfit(g["t"].to_numpy(), g["o"].to_numpy(), 1)
        resid = g["o"].to_numpy() - (a + k * g["t"].to_numpy())
    else:  # коротко -- лише зсув
        k, a = 0.0, float(g["o"].min())
        resid = g["o"].to_numpy() - a
    return a, k, float(np.std(resid)), len(g)


def _name(path):
    try:
        return os.path.relpath(path)
    except ValueError:  # інший диск у Windows
        return os.path.basename(os.path.normpath(path))


def _ms(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 1e3:.1f}"


def resync_run(run_dir, lag_s, min_change_s, dry_run, force_all):
    servo_path = os.path.join(run_dir, "servo.csv")
    servo_orig = os.path.join(run_dir, "servo.orig.csv")
    src = servo_orig if os.path.exists(servo_orig) else servo_path
    sv = pd.read_csv(src)
    name = _name(run_dir)
    if "t_mcu" not in sv or sv["t_mcu"].isna().all():
        print(f"{name}: немає t_mcu (старий формат) -- пропущено")
        return False
    sv = sv[sv["t_mcu"].notna()].copy() if sv["t_mcu"].isna().any() else sv
    t_us, seg = unwrap_segments(sv["t_mcu"].to_numpy())
    t_s = t_us * 1e-6
    recv = sv["t_pc_recv"].to_numpy(float)
    old = sv["t_mcu_pc"].to_numpy(float) if "t_mcu_pc" in sv else np.full(len(sv), np.nan)

    new = np.empty(len(sv))
    fits = {}
    for s in np.unique(seg):
        m = seg == s
        a, k, resid, n = envelope_fit(t_s[m], recv[m])
        fits[s] = (a, k, t_s[m].min(), t_s[m].max(), recv[m].min(), recv[m].max())
        new[m] = t_s[m] + a + k * t_s[m] - lag_s
        drift = -k * 1e6
        print(f"{name}: сегмент {s}: {m.sum()} рядків, {n} інтервалів, дрейф МК {drift:+.0f} ppm, "
              f"залишок обвідної {resid * 1e3:.2f} мс")

    lag_old = recv - old
    lag_new = recv - new
    change = np.nanmax(np.abs(new - old)) if np.isfinite(old).any() else np.inf
    print(f"{name}: t_pc_recv − t_mcu_pc, мс (медіана/мін/макс): "
          f"було {_ms(np.nanmedian(lag_old))}/{_ms(np.nanmin(lag_old))}/{_ms(np.nanmax(lag_old))}, "
          f"стало {_ms(np.median(lag_new))}/{_ms(lag_new.min())}/{_ms(lag_new.max())}; "
          f"найбільша зміна t_mcu_pc {_ms(change)} мс")
    if not force_all and change < min_change_s:
        print(f"{name}: синхронізація була справною (зміна < {min_change_s * 1e3:.1f} мс) -- не змінюю")
        return False

    cmds_new = _resync_cmds(run_dir, sv, t_us, seg, old, fits, lag_s, name)
    if dry_run:
        return True
    if not os.path.exists(servo_orig):
        shutil.copy2(servo_path, servo_orig)
    full = pd.read_csv(src)
    full.loc[sv.index, "t_mcu_pc"] = new
    full.to_csv(servo_path, index=False, float_format="%.6f")
    if cmds_new is not None:
        cmds_path = os.path.join(run_dir, "cmds.csv")
        cmds_orig = os.path.join(run_dir, "cmds.orig.csv")
        if not os.path.exists(cmds_orig):
            shutil.copy2(cmds_path, cmds_orig)
        cmds_new.to_csv(cmds_path, index=False, float_format="%.6f")
    print(f"{name}: записано (оригінали -- servo.orig.csv"
          f"{', cmds.orig.csv' if cmds_new is not None else ''})")
    return True


def _segment_for(t_pc, fits):
    """Сегмент (перезавантаження Arduino), у проміжок часу ПК якого потрапляє t_pc."""
    best, dist = None, np.inf
    for s, (_, _, _, _, r0, r1) in fits.items():
        d = 0.0 if r0 <= t_pc <= r1 else min(abs(t_pc - r0), abs(t_pc - r1))
        if d < dist:
            best, dist = s, d
    return best


def _inverse_map(old_pc, t_s):
    """Старий t_mcu_pc -> час МК, с: інтерполяція в межах servo.csv, пряма МНК поза ними."""
    ok = np.isfinite(old_pc)
    if ok.sum() < 2:
        return lambda x: np.nan
    x, y = old_pc[ok], t_s[ok]
    order = np.argsort(x)
    x, y = x[order], y[order]
    k, b = np.polyfit(x - x[0], y, 1)

    def f(v):
        if x[0] <= v <= x[-1]:
            return float(np.interp(v, x, y))
        return float(b + k * (v - x[0]))
    return f


def _resync_cmds(run_dir, sv, t_us, seg, old_pc, fits, lag_s, name):
    cmds_path = os.path.join(run_dir, "cmds.csv")
    cmds_orig = os.path.join(run_dir, "cmds.orig.csv")
    src = cmds_orig if os.path.exists(cmds_orig) else cmds_path
    if not os.path.exists(src):
        return None
    cm = pd.read_csv(src)
    if "t_cmd_mcu" not in cm or cm["t_cmd_mcu"].isna().all():
        return None
    out = cm.copy()
    has_raw = "t_cmd_mcu_us" in cm and cm["t_cmd_mcu_us"].notna().any()
    inverse = {s: _inverse_map(old_pc[seg == s], t_us[seg == s] * 1e-6) for s in fits}
    new = np.full(len(cm), np.nan)
    for i, row in cm.iterrows():
        t_ref = row["t_cmd_sent"] if np.isfinite(row.get("t_cmd_sent", np.nan)) else row["t_cmd_mcu"]
        if not np.isfinite(t_ref):
            continue
        s = _segment_for(t_ref, fits)
        a, k, t_lo, t_hi, _, _ = fits[s]
        if has_raw and np.isfinite(row["t_cmd_mcu_us"]):
            raw = float(row["t_cmd_mcu_us"])
            # Розгортання відносно середини сегмента servo.csv (echo в межах того самого прогону).
            mid_us = 0.5 * (t_lo + t_hi) * 1e6
            raw += round((mid_us - raw) / WRAP_US) * WRAP_US
            t = raw * 1e-6
        elif np.isfinite(row["t_cmd_mcu"]):
            # Старий t_cmd_mcu = to_pc(micros) старої синхронізації: назад у micros()
            # за парами (старий t_mcu_pc, t_mcu) того самого сегмента.
            t = inverse[s](row["t_cmd_mcu"])
        else:
            continue
        new[i] = t + a + k * t
    # micros() echo -- та сама шкала, що й t_mcu рядків A, а пряма обвідної включає
    # затримку рядка A (lag) -- тому, як і для servo.csv, lag віднімається.
    new -= lag_s
    ok = np.isfinite(new)
    d = new[ok] - cm["t_cmd_mcu"].to_numpy(float)[ok]
    tx_old = (cm["t_cmd_mcu"] - cm["t_cmd_sent"]).to_numpy(float)[ok] if "t_cmd_sent" in cm else None
    tx_new = new[ok] - cm["t_cmd_sent"].to_numpy(float)[ok] if "t_cmd_sent" in cm else None
    src_txt = "сирий micros() echo" if has_raw else "інтерполяція через servo.csv"
    if tx_old is not None and len(tx_old):
        print(f"{name}: cmds.csv ({src_txt}): {ok.sum()} echo, t_cmd_mcu − t_cmd_sent, мс (медіана/мін/макс): "
              f"було {_ms(np.median(tx_old))}/{_ms(tx_old.min())}/{_ms(tx_old.max())}, "
              f"стало {_ms(np.median(tx_new))}/{_ms(tx_new.min())}/{_ms(tx_new.max())}; "
              f"найбільша зміна {_ms(np.abs(d).max())} мс")
    out.loc[ok, "t_cmd_mcu"] = new[ok]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="прогін або серія (папка з прогонами)")
    ap.add_argument("--dry-run", action="store_true", help="нічого не записувати")
    ap.add_argument("--all", action="store_true", help="перерахувати й прогони зі справною синхронізацією")
    ap.add_argument("--lag-ms", type=float, default=LAG_MS,
                    help=f"мінімальна затримка рядка A від micros() до ПК, мс (за замовч. {LAG_MS})")
    ap.add_argument("--min-change-ms", type=float, default=10.0,
                    help="не змінювати прогін, якщо час зміниться менше (за замовч. 10 мс; справна синхронізація відрізняється на ≤ 3 мс, зламана -- на десятки мс і більше)")
    args = ap.parse_args(argv)
    runs = [r for p in args.paths for r in find_run_dirs(p)]
    if not runs:
        print("Прогонів із servo.csv не знайдено.")
        return 1
    changed = 0
    for run in runs:
        try:
            changed += bool(resync_run(run, args.lag_ms * 1e-3, args.min_change_ms * 1e-3,
                                       args.dry_run, args.all))
        except Exception as exc:  # noqa: BLE001 -- один зіпсований прогін не зупиняє серію
            print(f"{_name(run)}: помилка: {exc}")
    verb = "змінилося б" if args.dry_run else "змінено"
    print(f"Прогонів: {len(runs)}, {verb}: {changed}. Перерахуйте метрики (analyze.py all / переглядач).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
