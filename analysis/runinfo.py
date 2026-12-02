"""Довідник метрик і колонок, пошук прогонів, кешовані метрики (для viewer.py і export.py).

Модуль без залежності від Qt. Формули метрик -- analysis/metrics.py, опис -- docs/METRICS.md.
Тут лише назви, одиниці й пояснення, щоб показувати й експортувати метрики зрозуміло.
"""

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .io import find_runs, load_run
from .latency import fit_actuation, flash_samples, stats
from .metrics import DEFAULT_CENTER_DEG, METRICS_VERSION, frame_errors, run_metrics

# ---------------------------------------------------------------- довідник метрик
# ключ summary.json -> (назва, одиниці, пояснення). Порядок -- порядок показу.
METRIC_INFO = {
    "e_rms": ("Похибка утримання, СКЗ", "°", "√mean(e²), e = ∠(напрям на ціль φ_ref, вісь камери θ) -- кутова відстань по сфері; головна метрика (2.1)"),
    "e_mean_abs": ("Середня похибка", "°", "mean(e)"),
    "e_p95": ("Похибка, 95-й перцентиль", "°", "95 % кадрів мають меншу похибку"),
    "e_max": ("Максимальна похибка", "°", "max(e)"),
    "e_rms_x": ("СКЗ похибки по горизонталі кадру", "°", "√mean(e_x²), e_x = atan2(ціль·r, ціль·d)"),
    "e_rms_y": ("СКЗ похибки по вертикалі кадру", "°", "√mean(e_y²), e_y = atan2(ціль·u, ціль·d)"),
    "e_mean_abs_x": ("Середня |e_x|", "°", "по горизонталі кадру"),
    "e_mean_abs_y": ("Середня |e_y|", "°", "по вертикалі кадру"),
    "e_p95_x": ("p95 |e_x|", "°", "по горизонталі кадру"),
    "e_p95_y": ("p95 |e_y|", "°", "по вертикалі кадру"),
    "e_max_x": ("max |e_x|", "°", "по горизонталі кадру"),
    "e_max_y": ("max |e_y|", "°", "по вертикалі кадру"),
    "center_deg": ("Поріг центральної зони", "°", "--center-deg (за замовч. 5°)"),
    "center_ratio": ("Частка кадрів у центрі", "0–1", "частка кадрів з e ≤ center_deg"),
    "fov_ratio": ("Частка кадрів з ціллю в кадрі", "0–1", "правда сцени: x_screen_px кадру є (truth.csv); без неї -- |e_x| ≤ HFOV/2 і |e_y| ≤ VFOV/2; лише кадри з видимою ціллю"),
    "fov_ratio_geom": ("Частка кадрів у полі зору (геометрія)", "0–1", "|e_x| ≤ HFOV/2 і |e_y| ≤ VFOV/2 за θ(t_cap); довідка, відрізняється від fov_ratio на латентність камери і глітчі θ"),
    "n_losses": ("Втрати цілі", "шт.", "епізоди: ціль поза FOV або не детектується > MAX_MISSED_FRAMES кадрів"),
    "t_reacq_mean": ("Середня тривалість втрати", "с", "від початку втрати до повторного захоплення"),
    "n_not_reacquired": ("Втрати без захоплення", "шт.", "епізоди, що тривали до кінця прогону"),
    "t_reappear_detect_mean": ("Час виявлення після появи", "с", "С5: від visible 0 → 1 до першої детекції"),
    "pred_err_rms": ("Похибка прогнозу, СКЗ", "°", "√mean(∠(φ_pred(t), φ_ref(t + horizon))²), кут по сфері"),
    "n_stops": ("Зупинки цілі", "шт.", "С4: ділянки segment = stop ≥ 0.5 с"),
    "overshoot_deg": ("Перерегулювання, середнє", "°", "після зупинок цілі"),
    "overshoot_max_deg": ("Перерегулювання, максимум", "°", "після зупинок цілі"),
    "settle_s": ("Час встановлення ±1°", "с", "середній, після зупинки цілі"),
    "settle_failed": ("Не встановилась", "шт.", "зупинки, на яких |e| не ввійшла в ±1°"),
    "n_osc": ("Коливання після зупинки", "шт.", "середня кількість змін знаку e (гістерезис 0.2°)"),
    "omega_max": ("Гранична кутова швидкість", "°/с", "С1: найбільша ступінь ω, до якої включно жодної втрати цілі (перший цикл C1)"),
    "omega_max_lf": ("Гранична ω (≤ 5 % без цілі)", "°/с", "С1: найбільша ступінь ω, до якої включно ціль поза кадром ≤ 5 % кадрів ступені (перший цикл)"),
    "lost_frac_fast": ("Без цілі на 80–90 °/с", "0–1", "С1: середня частка кадрів з втратою на ступенях 80 і 90 °/с"),
    "e_rms_drift_per_min": ("Дрейф e_rms", "°/хв", "нахил e_rms по хвилинах (прогони ≥ 2 хв)"),
    "e_img_rms": ("Похибка з детекції, СКЗ", "°", "e_img = √(α² + β²), без еталону"),
    "e_img_mean": ("Похибка з детекції, середня", "°", "mean(e_img)"),
    "e_img_p95": ("Похибка з детекції, p95", "°", "95-й перцентиль e_img"),
    "detect_ratio": ("Частка кадрів з детекцією", "0–1", "detected = 1"),
    "fps": ("Частота кадрів", "Гц", "(N − 1) / (t_cap,last − t_cap,first)"),
    "loop_hz": ("Пропускна здатність конвеєра", "Гц", "1 / mean(t_cmd_ready − t_det_start)"),
    "frame_drops": ("Пропуски кадрів", "шт.", "події frame_drop"),
    "serial_timeouts": ("Обриви потоку вимірювань", "шт.", "події serial_timeout"),
    "cmd_rate_hz": ("Частота команд", "Гц", "рядків cmds.csv / тривалість"),
    "servo_rate_hz": ("Частота вимірювань серво", "Гц", "рядків servo.csv за часом МК"),
    "cpu_load": ("Завантаження CPU", "частка ядра", "cpu_process_s / duration_s з runtime.json"),
    "valid": ("Прогін справний", "", "немає зависання серво, втрат кадрів > FRAME_LOSS_MAX, mcu_reset, feedback_fault (analysis/validity.py)"),
    "invalid_reason": ("Чому зіпсований", "", "stall <осі> <с>; frames <частка>; mcu_reset; feedback_fault"),
    "stall_s": ("Зависання серво", "с", "сумарна тривалість: |команда − кут| > STALL_GAP_DEG, вал стоїть (servo.csv)"),
    "n_stalls": ("Зависань серво", "шт.", "епізоди StallDetector по servo.csv"),
    "frame_loss_ratio": ("Втрачені кадри", "0–1", "за проміжками t_cap: проміжок у k періодів -- k − 1 втрачених"),
    "tau_det_mean": ("τ_det, середнє", "с", "t_det_end − t_det_start"),
    "tau_det_p95": ("τ_det, p95", "с", "детекція"),
    "tau_proc_mean": ("τ_proc, середнє", "с", "t_cmd_ready − t_det_end"),
    "tau_proc_p95": ("τ_proc, p95", "с", "оцінка стану і регулятор"),
    "tau_tx_mean": ("τ_tx, середнє", "с", "з echo: t_cmd_mcu − t_cmd_ready"),
    "tau_tx_p95": ("τ_tx, p95", "с", "передавання команди на МК"),
    "tau_cap_mean": ("τ_cap, середнє", "с", "identify flash: t_cap_seen − t_flash"),
    "tau_cap_median": ("τ_cap, медіана", "с", "identify flash"),
    "tau_cap_p95": ("τ_cap, p95", "с", "identify flash"),
    "tau_cap_std": ("τ_cap, std", "с", "identify flash"),
    "tau_cap_N": ("Спалахів", "шт.", "identify flash"),
    "act_pan_a": ("τ_act pan: стала a", "с", "identify step: t_end − t_cmd = a + b·|Δθ|"),
    "act_pan_b": ("τ_act pan: нахил b", "с/°", "обернена швидкість серво"),
    "act_pan_r2": ("τ_act pan: R²", "", "якість апроксимації"),
    "act_pan_dead_mean": ("Мертвий час pan", "с", "t_start − t_cmd, середнє"),
    "act_tilt_a": ("τ_act tilt: стала a", "с", "identify step: t_end − t_cmd = a + b·|Δθ|"),
    "act_tilt_b": ("τ_act tilt: нахил b", "с/°", "обернена швидкість серво"),
    "act_tilt_r2": ("τ_act tilt: R²", "", "якість апроксимації"),
    "act_tilt_dead_mean": ("Мертвий час tilt", "с", "t_start − t_cmd, середнє"),
    "n_steps": ("Кроків", "шт.", "identify step: рядків steps.csv"),
    "has_truth": ("Є еталон", "", "truth.csv (лише симуляція)"),
    "metrics_version": ("Версія формул метрик", "", "3 -- ω_max за першим циклом C1, omega_max_lf, справність прогону; 2 -- похибка по сфері, ціль у кадрі з truth.csv (02.12.2026); без ключа -- стара (різниця кутів серво)"),
    "n_frames": ("Кадрів", "шт.", "рядків frames.csv"),
    "duration_s": ("Тривалість", "с", "runtime.json або t_cap"),
}
# Службові ключі summary.json, що не є метриками.
KEY_FIELDS = ("run_id", "scenario", "mode", "horizon_s", "filter", "repeat")

# Формат числа в Excel за одиницями.
UNIT_FORMATS = {"°": "0.00", "°/с": "0.00", "°/хв": "0.000", "с": "0.000", "с/°": "0.00000", "0–1": "0.000",
                "Гц": "0.0", "шт.": "0", "частка ядра": "0.00"}


def metric_rows(summary):
    """Метрики прогону для таблиці: [(ключ, назва, значення, одиниці, пояснення)].

    Спершу відомі (у порядку METRIC_INFO), далі нові ключі, яких довідник ще не знає
    (їх додадуть інші гілки) -- з порожніми назвою й одиницями.
    """
    rows = []
    for key, (name, unit, note) in METRIC_INFO.items():
        if key in summary:
            rows.append((key, name, summary[key], unit, note))
    for key, value in summary.items():
        if key not in METRIC_INFO and key not in KEY_FIELDS:
            rows.append((key, "", value, "", ""))
    return rows


# ---------------------------------------------------------------- колонки CSV
def column_format(name):
    """Числовий формат Excel для колонки CSV: час -- 0.000, кути -- 0.00, решта -- None."""
    n = name.lower()
    if n == "t_mcu":
        return "0"  # micros() МК, ціле
    if n == "t_cmd_echo":
        return None  # ознака 1/0
    if n in ("t", "t_rel") or n.startswith(("t_", "tau_")) or n.endswith("_s"):
        return "0.000"
    if n.endswith(("_world",)):
        return "0.000"
    if n.startswith(("theta", "phi", "alpha", "beta", "omega", "e_", "cmd_p", "cmd_t", "amp")) \
            or n in ("e", "e_img") or n.endswith("_deg"):
        return "0.00"
    if n.endswith("_px") or n.startswith("adc_"):
        return "0.0"
    return None


# ---------------------------------------------------------------- параметри прогону
def _fmt_params(d):
    if not d:
        return ""
    return ", ".join(f"{k}={v}" for k, v in d.items())


def key_params(config):
    """Основні параметри з config.json: [(назва, значення)]. Відсутні ключі пропускаються."""
    c = config or {}
    flt = c.get("filter") if isinstance(c.get("filter"), dict) else {}
    det = c.get("detector") if isinstance(c.get("detector"), dict) else {}
    sel = c.get("selector") if isinstance(c.get("selector"), dict) else {}
    pred_cfg = c.get("predictor_cfg") if isinstance(c.get("predictor_cfg"), dict) else {}
    ctrl = c.get("controller") if isinstance(c.get("controller"), dict) else {}
    rows = [
        ("Прогін", c.get("run_id")),
        ("Старт", c.get("started")),
        ("Режим", c.get("mode")),
        ("Горизонт прогнозу, с", c.get("horizon_s")),
        ("Фільтр", flt.get("name")),
        ("Параметри фільтра", _fmt_params({k: v for k, v in flt.items() if k != "name" and v is not None})),
        ("Сценарій", c.get("scenario")),
        ("Повтор", c.get("repeat")),
        ("Детектор", " / ".join(str(x) for x in (det.get("key"), det.get("name")) if x)),
        ("Параметри детектора", _fmt_params(det.get("params"))),
        ("Вхід детектора, px", "×".join(str(x) for x in det.get("input_size", []) or [])),
        ("Селектор", " / ".join(str(x) for x in (sel.get("key"), sel.get("name")) if x)),
        ("Параметри селектора", _fmt_params(sel.get("params"))),
        ("Предиктор", " / ".join(str(x) for x in (pred_cfg.get("key"), c.get("predictor")) if x)),
        ("Параметри предиктора", _fmt_params(pred_cfg.get("params"))),
        ("Регулятор", _fmt_params(ctrl)),
        ("Джерело кадрів", c.get("source")),
        ("Драйвер серво", c.get("driver")),
        ("Порт", c.get("port")),
        ("Симуляція", _fmt_params(c.get("sim")) if isinstance(c.get("sim"), dict) else c.get("sim")),
        ("Тривалість (задана), с", c.get("duration_s")),
        ("Примітка", c.get("note")),
        ("Git", " ".join(str(x) for x in (c.get("git_branch"), (c.get("git_commit") or "")[:10],
                                         "(незакомічені зміни)" if c.get("git_dirty") else "") if x)),
        ("Python / ОС", " / ".join(str(x) for x in (c.get("python"), c.get("platform")) if x)),
    ]
    if "identify" in c:
        rows.append(("identify.py", json.dumps(c["identify"], ensure_ascii=False)))
    return [(k, v) for k, v in rows if v not in (None, "", [])]


def runtime_params(runtime):
    """Підсумок runtime.json: [(назва, значення)]."""
    r = runtime or {}
    rows = [("Тривалість, с", r.get("duration_s")), ("CPU процесу, с", r.get("cpu_process_s")),
            ("Завантаження CPU, частка ядра", r.get("cpu_load")), ("Ядер", r.get("cpu_count")),
            ("Кадрів", r.get("frames")), ("Медіана періоду кадрів, с", r.get("median_frame_period_s"))]
    if isinstance(r.get("rows"), dict):
        rows.append(("Рядків у файлах", _fmt_params(r["rows"])))
    if isinstance(r.get("clock_sync"), dict):
        rows.append(("Синхронізація годинників", _fmt_params(r["clock_sync"])))
    return [(k, v) for k, v in rows if v is not None]


def flatten(d, prefix=""):
    """Вкладений dict -> [(шлях.ключа, значення)]; списки -- JSON-рядком."""
    out = []
    for k, v in (d or {}).items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v:
            out.extend(flatten(v, key))
        elif isinstance(v, (list, tuple, dict)):
            out.append((key, json.dumps(v, ensure_ascii=False)))
        else:
            out.append((key, v))
    return out


# ---------------------------------------------------------------- метрики з кешем
@dataclass
class RunData:
    """Прогін разом з метриками і похибками по кадрах (для перегляду й експорту)."""

    run: object
    summary: dict = field(default_factory=dict)
    err: pd.DataFrame = None  # frame_errors(run) або None
    tables: dict = field(default_factory=dict)  # omega, drift
    source: str = ""  # звідки метрики: summary.json / пораховано / помилка
    errors: list = field(default_factory=list)  # повідомлення про м'які помилки

    @property
    def path(self):
        return self.run.path


def _newest_input(path):
    """Найпізніший час зміни вхідних файлів прогону (CSV від логера, config/runtime)."""
    names = ("config.json", "runtime.json", "frames.csv", "servo.csv", "truth.csv", "events.csv", "cmds.csv")
    times = [os.path.getmtime(os.path.join(path, n)) for n in names if os.path.exists(os.path.join(path, n))]
    return max(times) if times else 0.0


def cached_summary(path):
    """summary.json, якщо він є, не старший за файли прогону і тієї ж версії формул; інакше None."""
    p = os.path.join(path, "summary.json")
    if not os.path.exists(p) or os.path.getmtime(p) < _newest_input(path):
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    # Пораховано старими формулами (до METRICS_VERSION) -- перерахувати.
    if data.get("has_truth") and data.get("metrics_version") != METRICS_VERSION:
        return None
    return data


def identify_summary(run):
    """Підсумок прогону identify.py: τ_cap (flash.csv) і апроксимація τ_act (steps.csv)."""
    out = {}
    flash = run.extra.get("flash")
    if flash is not None and len(flash) and "tau_cap" in flash:
        st = stats(flash_samples(flash))
        out.update({f"tau_cap_{k}": st[k] for k in ("mean", "median", "p95", "std", "N")})
    steps = run.extra.get("steps")
    if steps is not None and len(steps) and {"axis", "amp", "t_cmd", "t_start", "t_end"} <= set(steps.columns):
        out["n_steps"] = int(len(steps))
        for axis, d in fit_actuation(steps).items():
            fit = d["fit"]
            out.update({f"act_{axis}_a": fit["a"], f"act_{axis}_b": fit["b"], f"act_{axis}_r2": fit["r2"],
                        f"act_{axis}_dead_mean": d["dead_time"]["mean"]})
    return out


def load_run_data(path, center_deg=DEFAULT_CENTER_DEG, use_cache=True):
    """Завантажує прогін і рахує метрики; помилки не прокидаються, а збираються в errors.

    Метрики беруться з summary.json, якщо він свіжий (і use_cache), інакше
    рахуються run_metrics (у файли нічого не пишеться -- переглядач лише читає).
    """
    run = load_run(path)
    data = RunData(run=run)
    if len(run.frames) == 0:
        data.summary = {"run_id": run.run_id}
        try:
            ident = identify_summary(run)
        except Exception as exc:
            ident = {}
            data.errors.append(f"identify: {type(exc).__name__}: {exc}")
        data.summary.update(ident)
        data.source = ("прогін identify.py (flash.csv / steps.csv)" if ident
                       else "немає кадрів (frames.csv порожній або відсутній)")
        return data
    cached = cached_summary(path) if use_cache else None
    if cached is not None:
        data.summary, data.source = cached, "summary.json"
        for name in ("omega", "drift"):
            p = os.path.join(path, f"{name}.csv")
            if os.path.exists(p) and os.path.getsize(p) > 0:
                data.tables[name] = pd.read_csv(p)
        try:
            data.err = frame_errors(run)
        except Exception as exc:  # нові колонки/формати -- не валимо переглядач
            data.errors.append(f"frame_errors: {type(exc).__name__}: {exc}")
        return data
    try:
        summary, tables = run_metrics(run, center_deg)
        data.summary, data.source = summary, "пораховано зараз (run_metrics)"
        data.err = tables.pop("frame_errors", None)
        data.tables = tables
    except Exception as exc:
        data.errors.append(f"run_metrics: {type(exc).__name__}: {exc}")
        data.summary, data.source = {"run_id": run.run_id}, "помилка розрахунку метрик"
        try:
            data.err = frame_errors(run)
        except Exception as exc2:
            data.errors.append(f"frame_errors: {type(exc2).__name__}: {exc2}")
    return data


def summaries_table(datas):
    """Таблиця метрик кількох прогонів: рядок на прогін, ключі групи спершу."""
    rows = []
    for d in datas:
        s = dict(d.summary)
        cfg = d.run.config
        for k in KEY_FIELDS:
            if s.get(k) is None:
                v = cfg.get(k) if k != "filter" else (cfg.get("filter") or {}).get("name")
                s[k] = v if k != "run_id" else d.run.run_id
        s["path"] = d.path
        rows.append(s)
    df = pd.DataFrame(rows)
    first = [c for c in KEY_FIELDS if c in df] + [c for c in METRIC_INFO if c in df]
    rest = [c for c in df.columns if c not in first and c != "path"]
    return df[first + rest + (["path"] if "path" in df else [])]


# ---------------------------------------------------------------- пошук прогонів
@dataclass
class RunNode:
    """Вузол дерева runs/: серія (папка з прогонами) або прогін (папка з config.json)."""

    path: str
    kind: str  # "series" | "run"
    info: dict = field(default_factory=dict)
    children: list = field(default_factory=list)

    @property
    def name(self):
        return os.path.basename(os.path.normpath(self.path))


def run_info(path):
    """Швидкі поля прогону для дерева (без читання CSV)."""
    cfg, rt = {}, {}
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        pass
    p = os.path.join(path, "runtime.json")
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as fh:
                rt = json.load(fh)
        except (OSError, ValueError):
            pass
    flt = cfg.get("filter")
    det = cfg.get("detector")
    kind = ""
    if "identify" in cfg:
        ident = cfg["identify"]
        sub = (ident.get("kind") or ident.get("mode") or "") if isinstance(ident, dict) else str(ident)
        kind = f"identify {sub}"
    return {
        "scenario": cfg.get("scenario") or "", "mode": cfg.get("mode") or kind.strip(),
        "filter": (flt or {}).get("name", "") if isinstance(flt, dict) else (flt or ""),
        "detector": (det or {}).get("key") or (det or {}).get("name", "") if isinstance(det, dict) else "",
        "horizon_s": cfg.get("horizon_s"), "repeat": cfg.get("repeat"),
        "started": cfg.get("started") or "", "frames": rt.get("frames"),
        "duration_s": rt.get("duration_s"), "complete": bool(rt), "identify": "identify" in cfg,
        "has_report": False,
    }


def scan_runs(root, max_depth=4):
    """Дерево прогонів у root: серії (папки без config.json, що містять прогони) і прогони.

    Службові папки (_report, _latency, figures) пропускаються. Повертає RunNode серії root.
    """
    def walk(path, depth):
        node = RunNode(path=path, kind="series",
                       info={"has_report": os.path.isdir(os.path.join(path, "_report"))})
        run_paths = set(find_runs(path)) if os.path.isdir(path) else set()
        try:
            names = sorted(os.listdir(path))
        except OSError:
            names = []
        for name in names:
            p = os.path.join(path, name)
            if p in run_paths:
                node.children.append(RunNode(path=p, kind="run", info=run_info(p)))
            elif (depth < max_depth and os.path.isdir(p) and not name.startswith((".", "_"))
                  and name not in ("figures",)):
                sub = walk(p, depth + 1)
                if sub.children:
                    node.children.append(sub)
        return node

    return walk(os.path.normpath(root), 0)


def iter_runs(node):
    """Усі прогони під вузлом (рекурсивно)."""
    if node.kind == "run":
        yield node
    for ch in node.children:
        yield from iter_runs(ch)


# ---------------------------------------------------------------- звіт серії
def read_report(series_dir):
    """Файли _report/ серії (після analyze.py all): dict таблиць, тексту й картинок."""
    rep = os.path.join(series_dir, "_report")
    out = {"dir": rep, "tables": {}, "markdown": None, "hypotheses": None, "latency": None, "figures": []}
    if not os.path.isdir(rep):
        return out
    for name in ("results", "groups", "comparisons"):
        p = os.path.join(rep, f"{name}.csv")
        if os.path.exists(p) and os.path.getsize(p) > 0:
            try:
                out["tables"][name] = pd.read_csv(p)
            except (OSError, ValueError, pd.errors.EmptyDataError):
                out["tables"][name] = pd.DataFrame()
    p = os.path.join(rep, "hypotheses.md")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            out["markdown"] = fh.read()
    for key, name in (("hypotheses", "hypotheses.json"), ("latency", "latency_runs.json")):
        p = os.path.join(rep, name)
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as fh:
                    out[key] = json.load(fh)
            except (OSError, ValueError):
                pass
    fig = os.path.join(rep, "figures")
    if os.path.isdir(fig):
        out["figures"] = [os.path.join(fig, n) for n in sorted(os.listdir(fig)) if n.lower().endswith(".png")]
    return out


def hypotheses_table(items):
    """hypotheses.json -> DataFrame: id, scenario, verdict і решта ключів (dict -- рядком)."""
    rows = []
    for it in items or []:
        row = {}
        for k, v in it.items():
            row[k] = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
        rows.append(row)
    df = pd.DataFrame(rows)
    first = [c for c in ("id", "scenario", "verdict") if c in df]
    return df[first + [c for c in df.columns if c not in first]] if len(df) else df


def finite(x):
    """True для скінченного числа (не None, не NaN)."""
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False
