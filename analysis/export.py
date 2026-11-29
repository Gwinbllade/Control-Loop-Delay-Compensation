"""Експорт прогону, серії або набору прогонів у .xlsx для звітів (openpyxl, без Qt).

  export_run(run_dir, out)        аркуші «Підсумок», «Конфігурація», «Діаграми», «Похибки»
                                  і кожен CSV прогону окремим аркушем
  export_series(series_dir, out)  results, groups, comparisons, hypotheses + метадані
  export_runs_summary(paths, out) зведена таблиця метрик обраних прогонів

Книга пишеться в режимі write_only (потоково, пам'ять не росте з розміром таблиць).
Формат аркушів -- docs/VIEWER.md, розділ «Формат xlsx».
"""

import datetime as _dt
import json
import math
import os
import re
import zipfile
from xml.sax.saxutils import escape as xml_escape
from xml.sax.saxutils import unescape as _xml_unescape

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .metrics import DEFAULT_CENTER_DEG
from .runinfo import (METRIC_INFO, UNIT_FORMATS, column_format, flatten, hypotheses_table, iter_runs,
                      key_params, load_run_data, metric_rows, read_report, runtime_params, scan_runs,
                      summaries_table)

EXCEL_MAX_ROWS = 1_048_576  # разом із заголовком
MAX_DATA_ROWS = EXCEL_MAX_ROWS - 1
CHART_MAX_POINTS = 4000  # точок на ряд діаграми (проріджування)
WIDTH_SAMPLE = 200  # скільки рядків дивитися для автоширини
MAX_COL_WIDTH = 60

_HEADER_FONT = Font(bold=True, color="FFFFFF")
_HEADER_FILL = PatternFill("solid", fgColor="2F5597")
_SECTION_FONT = Font(bold=True, color="2F5597")

# Порядок аркушів CSV прогону: відомі файли логера, далі решта CSV папки.
_RUN_CSV_ORDER = ("frames", "servo", "truth", "events", "cmds", "flash", "steps", "omega", "drift")


# ---------------------------------------------------------------- значення комірок
def _py(v):
    """Значення pandas/numpy -> тип, який openpyxl пише в комірку; NaN/None -> None."""
    if v is None:
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (pd.Timestamp, _dt.datetime)):
        return v.to_pydatetime() if isinstance(v, pd.Timestamp) else v
    if v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, str):
        return v[:32000]  # обмеження Excel на текст комірки -- 32 767
    return str(v)


def _safe_title(wb, title):
    """Назва аркуша: ≤ 31 символ, без []:*?/\\ і унікальна в книзі."""
    for ch in '[]:*?/\\':
        title = title.replace(ch, "_")
    title = title[:31] or "аркуш"
    base, k = title, 2
    existing = {ws.title for ws in wb.worksheets}
    while title in existing:
        suffix = f" ({k})"
        title = base[:31 - len(suffix)] + suffix
        k += 1
    return title


def _header_cells(ws, names):
    cells = []
    for name in names:
        c = WriteOnlyCell(ws, str(name))
        c.font = _HEADER_FONT
        c.fill = _HEADER_FILL
        c.alignment = Alignment(vertical="center")
        cells.append(c)
    return cells


def _width(values, header):
    n = len(str(header)) + 2
    for v in values:
        if v is None:
            continue
        s = f"{v:.3f}" if isinstance(v, float) else str(v)
        n = max(n, min(len(s), MAX_COL_WIDTH) + 2)
    return min(n, MAX_COL_WIDTH)


def write_table(wb, title, df, formats=None, progress=None, label=None):
    """DataFrame -> аркуш(і): заголовок заморожено, автофільтр, автоширина, числові формати.

    formats -- {колонка: формат}; за замовчуванням -- column_format(назва колонки).
    Понад MAX_DATA_ROWS рядків -- кілька аркушів «назва», «назва (2)»… Повертає назви аркушів.

    openpyxl пише лише заголовок і службовий рядок зі стилями колонок; самі дані
    дописує _save() напряму в XML аркуша (_FastRows) -- у десятки разів швидше, ніж
    комірка за коміркою через openpyxl (той дає ~20 тис. комірок/с).
    """
    df = df if df is not None else pd.DataFrame()
    cols = [str(c) for c in df.columns]
    fmts = [(formats or {}).get(c, column_format(c)) for c in cols]
    arrays = [df.iloc[:, i].to_numpy() for i in range(len(cols))]
    n = len(df)
    chunks = [(a, min(a + MAX_DATA_ROWS, n)) for a in range(0, n, MAX_DATA_ROWS)] or [(0, 0)]
    titles = []
    for k, (a, b) in enumerate(chunks):
        ws = wb.create_sheet(_safe_title(wb, title if k == 0 else f"{title} ({k + 1})"))
        titles.append(ws.title)
        sample = [[_py(x) for x in arr[a:min(b, a + WIDTH_SAMPLE)]] for arr in arrays]
        for i, c in enumerate(cols):
            ws.column_dimensions[get_column_letter(i + 1)].width = _width(sample[i], c)
        if not cols:
            ws.append(["немає даних"])
            continue
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{max(1, b - a + 1)}"
        ws.append(_header_cells(ws, cols))
        if b > a:
            # Службовий рядок 2: комірка з форматом у кожній колонці, щоб openpyxl зареєстрував
            # стилі; _save() замінить його справжніми даними з тими самими s="…".
            marker = []
            for f in fmts:
                c = WriteOnlyCell(ws, 0)
                if f:
                    c.number_format = f
                marker.append(c)
            ws.append(marker)
            _fast_sheets(wb).append(_FastRows(ws.title, [arr[a:b] for arr in arrays],
                                              progress, label or title))
    return titles


# ---------------------------------------------------------------- швидкий запис рядків
_ILLEGAL_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f]")
_BLOCK_ROWS = 5000


class _FastRows:
    """Дані аркуша, які _save() дописує прямо в XML (замість службового рядка 2)."""

    def __init__(self, title, arrays, progress, label):
        self.title, self.arrays, self.progress, self.label = title, arrays, progress, label

    @property
    def n_rows(self):
        return len(self.arrays[0]) if self.arrays else 0


def _fast_sheets(wb):
    if not hasattr(wb, "_viewer_fast"):
        wb._viewer_fast = []
    return wb._viewer_fast


def _xml_text(v):
    return xml_escape(_ILLEGAL_XML.sub("", v[:32000]))


def _column_cells(arr, letter, style, row0):
    """Рядки XML <c> однієї колонки для блоку рядків; порожні значення -- ''."""
    s_attr = f' s="{style}"' if style else ""
    kind = arr.dtype.kind
    if kind == "f":
        vals = arr.astype(float)
        fin = np.isfinite(vals).tolist()
        return [f'<c r="{letter}{row0 + i}"{s_attr}><v>{v!r}</v></c>' if ok else ""
                for i, (v, ok) in enumerate(zip(vals.tolist(), fin))]
    if kind in "iu":
        return [f'<c r="{letter}{row0 + i}"{s_attr}><v>{v}</v></c>' for i, v in enumerate(arr.tolist())]
    if kind == "b":
        return [f'<c r="{letter}{row0 + i}" t="b"{s_attr}><v>{int(v)}</v></c>' for i, v in enumerate(arr.tolist())]
    out = []
    for i, raw in enumerate(arr.tolist()):
        v = _py(raw)
        r = f"{letter}{row0 + i}"
        if v is None:
            out.append("")
        elif isinstance(v, bool):
            out.append(f'<c r="{r}" t="b"{s_attr}><v>{int(v)}</v></c>')
        elif isinstance(v, (int, float)):
            out.append(f'<c r="{r}"{s_attr}><v>{v!r}</v></c>')
        else:
            text = v.isoformat(sep=" ") if isinstance(v, _dt.datetime) else str(v)
            out.append(f'<c r="{r}" t="inlineStr"><is><t xml:space="preserve">{_xml_text(text)}</t></is></c>')
    return out


def _sheet_paths(zin):
    """Назва аркуша -> шлях XML у zip (за xl/workbook.xml і його зв'язками)."""
    wbx = zin.read("xl/workbook.xml").decode("utf-8")
    rels = zin.read("xl/_rels/workbook.xml.rels").decode("utf-8")
    targets = {}
    for tag in re.findall(r"<Relationship\b[^>]*>", rels):
        rid = re.search(r'\bId="([^"]+)"', tag)
        target = re.search(r'\bTarget="([^"]+)"', tag)
        if rid and target:
            targets[rid.group(1)] = target.group(1)
    out = {}
    for tag in re.findall(r"<sheet\b[^>]*>", wbx):
        name = re.search(r'\bname="([^"]*)"', tag)
        rid = re.search(r'\br:id="([^"]+)"', tag) or re.search(r':id="([^"]+)"', tag)
        if not (name and rid):
            continue
        t = targets.get(rid.group(1), "").lstrip("/")
        out[_xml_unescape(name.group(1), {"&quot;": '"', "&apos;": "'"})] = t if t.startswith("xl/") else f"xl/{t}"
    return out


def _write_fast_sheet(xml, fast, zout, name):
    """Замінює службовий рядок 2 аркуша даними fast і пише аркуш у zout."""
    start = xml.index('<row r="2"')
    end = xml.index("</sheetData>")
    styles = dict(re.findall(r'<c r="([A-Z]+)2"[^>]*?\ss="(\d+)"', xml[start:end]))
    head, tail = xml[:start], xml[end:]
    ncol = len(fast.arrays)
    last = f"{get_column_letter(ncol)}{fast.n_rows + 1}"
    head = re.sub(r'<dimension ref="[^"]*"', f'<dimension ref="A1:{last}"', head, count=1)
    letters = [get_column_letter(j + 1) for j in range(ncol)]
    with zout.open(name, "w", force_zip64=True) as fh:
        fh.write(head.encode("utf-8"))
        for b0 in range(0, fast.n_rows, _BLOCK_ROWS):
            b1 = min(b0 + _BLOCK_ROWS, fast.n_rows)
            row0 = b0 + 2
            cols = [_column_cells(arr[b0:b1], letters[j], styles.get(letters[j]), row0)
                    for j, arr in enumerate(fast.arrays)]
            parts = []
            for i in range(b1 - b0):
                parts.append(f'<row r="{row0 + i}">')
                parts.extend(c[i] for c in cols)
                parts.append("</row>")
            fh.write("".join(parts).encode("utf-8"))
            if fast.progress and fast.n_rows > _BLOCK_ROWS:
                fast.progress(f"{fast.label}: {b1}/{fast.n_rows} рядків")
        fh.write(tail.encode("utf-8"))


def _write_kv(wb, title, sections):
    """Аркуш «розділ | ключ | значення» з кількох розділів [(назва розділу, [(ключ, значення)])]."""
    ws = wb.create_sheet(_safe_title(wb, title))
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 38
    ws.column_dimensions["C"].width = 70
    ws.freeze_panes = "A2"
    ws.append(_header_cells(ws, ["Розділ", "Ключ", "Значення"]))
    for name, rows in sections:
        sec = WriteOnlyCell(ws, name)
        sec.font = _SECTION_FONT
        ws.append([sec])
        for k, v in rows:
            ws.append([name, str(k), _py(v)])
        ws.append([])
    return ws.title


def _write_metrics(wb, summary, title="Підсумок", extra=()):
    """Аркуш метрик: ключ, назва, значення (формат за одиницями), одиниці, пояснення."""
    ws = wb.create_sheet(_safe_title(wb, title))
    for col, w in zip("ABCDE", (24, 38, 14, 12, 80)):
        ws.column_dimensions[col].width = w
    rows = metric_rows(summary)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:E{len(rows) + 1}"
    ws.append(_header_cells(ws, ["Ключ", "Метрика", "Значення", "Одиниці", "Пояснення"]))
    for key, name, value, unit, note in rows:
        v = WriteOnlyCell(ws, _py(value))
        if isinstance(v.value, float):
            v.number_format = UNIT_FORMATS.get(unit, "0.0000")
        ws.append([key, name, v, unit, note])
    for k, v in extra:
        ws.append([])
        ws.append([k, _py(v)])
    return ws.title


def _decimate(df, max_points=CHART_MAX_POINTS):
    if len(df) <= max_points:
        return df
    step = int(math.ceil(len(df) / max_points))
    return df.iloc[::step]


def _scatter(ws, title, x_title, y_title, x_col, y_cols, n_rows, anchor, width=24, height=8):
    """Точкова діаграма з лініями (без маркерів) по колонках того самого аркуша."""
    ch = ScatterChart()
    ch.title = title
    ch.style = 13
    ch.x_axis.title = x_title
    ch.y_axis.title = y_title
    ch.width, ch.height = width, height
    # openpyxl 3.1 за замовчуванням ховає осі в нових Excel -- явно показуємо.
    ch.x_axis.delete = False
    ch.y_axis.delete = False
    ch.legend.position = "b"
    xref = Reference(ws, min_col=x_col, min_row=2, max_row=n_rows + 1)
    for col in y_cols:
        yref = Reference(ws, min_col=col, min_row=1, max_row=n_rows + 1)
        s = Series(yref, xref, title_from_data=True)
        s.marker.symbol = "none"
        s.smooth = False
        s.graphicalProperties.line.width = 12700  # 1 pt
        ch.series.append(s)
    ws.add_chart(ch, anchor)


def _write_charts(wb, data):
    """Аркуш «Діаграми»: проріджені дані t, e, φ_ref, θ і нативні діаграми Excel."""
    err = data.err
    if err is None or len(err) < 2:
        return None
    t0 = float(err["t"].iat[0])
    cols = {"t, с": err["t"] - t0}
    names = [("e", "e, °"), ("e_p", "e_p, °"), ("e_t", "e_t, °"), ("e_img", "e_img, °"),
             ("phi_ref_p", "φ_ref pan, °"), ("theta_p", "θ pan, °"),
             ("phi_ref_t", "φ_ref tilt, °"), ("theta_t", "θ tilt, °")]
    for src, dst in names:
        if src in err:
            cols[dst] = err[src]
    df = _decimate(pd.DataFrame(cols))
    fmts = {c: ("0.000" if c.startswith("t") and c.endswith("с") else "0.00") for c in df.columns}
    title = write_table(wb, "Діаграми", df, formats=fmts)[0]
    ws = wb[title]
    idx = {c: i + 1 for i, c in enumerate(df.columns)}
    n = len(df)
    anchor_col = get_column_letter(len(df.columns) + 2)
    row = 2
    if "e, °" in idx:
        ys = [idx[c] for c in ("e, °", "e_img, °") if c in idx]
        _scatter(ws, "Похибка утримання e(t) і e_img(t)", "час, с", "похибка, °", idx["t, с"], ys, n, f"{anchor_col}{row}")
        row += 18
    elif "e_img, °" in idx:
        _scatter(ws, "Похибка з детекції e_img(t)", "час, с", "e_img, °", idx["t, с"], [idx["e_img, °"]], n,
                 f"{anchor_col}{row}")
        row += 18
    for axis in ("pan", "tilt"):
        ys = [idx[c] for c in (f"φ_ref {axis}, °", f"θ {axis}, °") if c in idx]
        if ys:
            _scatter(ws, f"{axis}: φ_ref і θ", "час, с", f"{axis}, °", idx["t, с"], ys, n, f"{anchor_col}{row}")
            row += 18
    return title


def _csv_files(path):
    names = [n[:-4] for n in os.listdir(path) if n.lower().endswith(".csv")]
    known = [n for n in _RUN_CSV_ORDER if n in names]
    return known + sorted(n for n in names if n not in known)


def _read_csv(p):
    try:
        return pd.read_csv(p) if os.path.getsize(p) > 0 else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def default_out(path, suffix=""):
    """Файл за замовчуванням: <папка>/<назва><suffix>.xlsx."""
    path = os.path.normpath(path)
    return os.path.join(path, f"{os.path.basename(path)}{suffix}.xlsx")


def _save(wb, out):
    """Зберігає книгу; аркуші з _FastRows дописуються напряму в XML (див. write_table)."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fast = {f.title: f for f in getattr(wb, "_viewer_fast", [])}
    if not fast:
        wb.save(out)
        return out
    tmp, result = out + ".part", out + ".tmp"
    wb.save(tmp)
    try:
        with zipfile.ZipFile(tmp) as zin, zipfile.ZipFile(result, "w", zipfile.ZIP_DEFLATED) as zout:
            paths = {p: t for t, p in _sheet_paths(zin).items() if t in fast}
            if len(paths) != len(fast):
                raise RuntimeError(f"не знайдено XML аркушів: {sorted(set(fast) - set(paths.values()))}")
            for item in zin.infolist():
                if item.filename in paths:
                    _write_fast_sheet(zin.read(item).decode("utf-8"), fast[paths[item.filename]], zout,
                                      item.filename)
                else:
                    zout.writestr(item, zin.read(item))
        os.replace(result, out)
    finally:
        for p in (tmp, result):
            if os.path.exists(p):
                os.remove(p)
    return out


# ---------------------------------------------------------------- прогін
def export_run(path, out=None, center_deg=DEFAULT_CENTER_DEG, progress=None, data=None):
    """Прогін -> .xlsx. data -- уже завантажений RunData (щоб не рахувати метрики вдруге)."""
    out = out or default_out(path)
    say = progress or (lambda msg: None)
    say("Читання прогону і розрахунок метрик…")
    data = data or load_run_data(path, center_deg)
    run = data.run
    wb = Workbook(write_only=True)

    extra = [("Джерело метрик", data.source)] + [("Помилка", e) for e in data.errors]
    _write_metrics(wb, data.summary, extra=extra)
    _write_kv(wb, "Конфігурація", [
        ("Основне", key_params(run.config)),
        ("runtime.json", flatten(run.runtime) or [("—", "немає runtime.json (прогін не завершено?)")]),
        ("config.json", flatten({k: v for k, v in run.config.items() if k != "config"})),
        ("tracker/config.py", flatten(run.config.get("config", {}))),
    ])
    say("Діаграми…")
    _write_charts(wb, data)
    if data.err is not None and len(data.err):
        err = data.err.copy()
        err.insert(1, "t_rel", err["t"] - err["t"].iat[0])
        write_table(wb, "Похибки (кадри)", err, progress=say, label="похибки")
    for name in _csv_files(path):
        say(f"Аркуш {name}…")
        write_table(wb, name, _read_csv(os.path.join(path, f"{name}.csv")), progress=say, label=name)
    say("Запис файлу…")
    return _save(wb, out)


# ---------------------------------------------------------------- серія
def series_tables(series_dir, center_deg=DEFAULT_CENTER_DEG, progress=None):
    """Таблиці серії: з _report/, а якщо його немає -- пораховані зараз (без запису на диск)."""
    rep = read_report(series_dir)
    if rep["tables"].get("results") is not None:
        return {"source": f"{rep['dir']} (analyze.py all)", **rep["tables"],
                "hypotheses": rep["hypotheses"], "markdown": rep["markdown"], "latency": rep["latency"]}
    from .stats import comparison_table, group_table, hypotheses, hypotheses_markdown
    say = progress or (lambda msg: None)
    rows, omega_tables, errors = [], [], []
    for node in iter_runs(scan_runs(series_dir)):
        say(f"Метрики {node.name}…")
        d = load_run_data(node.path, center_deg, use_cache=True)
        if d.run.is_identify or len(d.run.frames) == 0 or d.errors:
            continue
        rows.append(d.summary)
        omega = d.tables.get("omega")
        if omega is not None and len(omega):
            t = omega.copy()
            mode = d.summary.get("mode")
            t["mode"], t["run_id"] = mode, d.summary.get("run_id")
            t["label"] = mode if mode != "pred_ang" else f"pred_ang h={d.summary.get('horizon_s')}"
            omega_tables.append(t)
    out = {"source": "пораховано зараз (немає _report/; запустіть analyze.py all)",
           "results": pd.DataFrame(rows)}
    if rows:
        res = out["results"]
        # Кожна частина окремо: серія без еталону (живе відео) не має e_rms, і гіпотези
        # не рахуються, але results і groups лишаються.
        try:
            out["groups"] = group_table(res)
        except Exception as exc:
            errors.append(f"groups: {type(exc).__name__}: {exc}")
        try:
            comp = [comparison_table(res, m) for m in ("e_rms", "pred_err_rms", "omega_max") if m in res]
            out["comparisons"] = pd.concat(comp, ignore_index=True) if comp else pd.DataFrame()
        except Exception as exc:
            errors.append(f"comparisons: {type(exc).__name__}: {exc}")
        try:
            out["hypotheses"] = hypotheses(res, omega_tables, None)
            out["markdown"] = hypotheses_markdown(out["hypotheses"])
        except Exception as exc:
            errors.append(f"hypotheses: {type(exc).__name__}: {exc}")
    if errors:
        out["source"] += ". Не пораховано: " + "; ".join(errors)
        out.setdefault("markdown", "Не пораховано: " + "; ".join(errors))
    return out


def export_series(series_dir, out=None, center_deg=DEFAULT_CENTER_DEG, progress=None):
    """Серія -> один .xlsx: метадані, results, groups, comparisons, hypotheses, затримка."""
    out = out or default_out(series_dir, "_серія")
    say = progress or (lambda msg: None)
    tabs = series_tables(series_dir, center_deg, progress)
    runs = list(iter_runs(scan_runs(series_dir)))
    wb = Workbook(write_only=True)
    meta = [("Серія", os.path.abspath(series_dir)), ("Експортовано", _dt.datetime.now().isoformat(timespec="seconds")),
            ("Джерело таблиць", tabs["source"]), ("Прогонів у папці", len(runs)),
            ("Прогонів у results", len(tabs.get("results", []))), ("Опис метрик", "docs/METRICS.md")]
    run_rows = [(n.name, ", ".join(f"{k}={n.info.get(k)}" for k in ("scenario", "mode", "horizon_s", "filter",
                                                                   "repeat", "started", "frames")))
                for n in runs]
    _write_kv(wb, "Метадані", [("Серія", meta), ("Прогони", run_rows)])
    say("results…")
    for name, title in (("results", "results"), ("groups", "groups"), ("comparisons", "comparisons")):
        df = tabs.get(name)
        if df is not None:
            write_table(wb, title, df, formats=_metric_formats(df.columns))
    if tabs.get("hypotheses"):
        write_table(wb, "hypotheses", hypotheses_table(tabs["hypotheses"]))
    if tabs.get("markdown"):
        write_table(wb, "hypotheses.md", pd.DataFrame({"hypotheses.md": tabs["markdown"].splitlines()}))
    if tabs.get("latency"):
        _write_kv(wb, "Затримка", [("latency_runs.json", flatten(tabs["latency"]))])
    _write_kv(wb, "Метрики (довідник)", [("METRICS.md", [(k, f"{n}, {u}: {e}") for k, (n, u, e) in METRIC_INFO.items()])])
    say("Запис файлу…")
    return _save(wb, out)


def _metric_formats(columns):
    """Формати для колонок агрегованих таблиць: e_rms_mean -> за одиницями e_rms."""
    out = {}
    for c in columns:
        base = str(c)
        for suffix in ("_mean", "_std", "_ci95"):
            if base.endswith(suffix):
                base = base[:-len(suffix)]
        if base.endswith("_n") or base in ("N", "repeat"):
            continue
        info = METRIC_INFO.get(base)
        if info:
            out[str(c)] = UNIT_FORMATS.get(info[1], "0.000")
        elif str(c) in ("p", "wilcoxon_p_less", "wilcoxon_p_two_sided") or str(c).endswith("_p"):
            out[str(c)] = "0.0000"
        elif str(c) == "delta_pct":
            out[str(c)] = "0.0"
    return out


# ---------------------------------------------------------------- обрані прогони
def export_runs_summary(paths, out, center_deg=DEFAULT_CENTER_DEG, progress=None, datas=None):
    """Зведена таблиця метрик обраних прогонів (рядок на прогін) + довідник метрик."""
    say = progress or (lambda msg: None)
    if datas is None:
        datas = []
        for p in paths:
            say(f"Метрики {os.path.basename(p)}…")
            datas.append(load_run_data(p, center_deg))
    table = summaries_table(datas)
    wb = Workbook(write_only=True)
    write_table(wb, "Метрики", table, formats=_metric_formats(table.columns))
    params = []
    for d in datas:
        params.append((d.run.run_id, "; ".join(f"{k}: {v}" for k, v in key_params(d.run.config))))
    _write_kv(wb, "Параметри прогонів", [("config.json", params)])
    _write_kv(wb, "Метрики (довідник)", [("METRICS.md", [(k, f"{n}, {u}: {e}") for k, (n, u, e) in METRIC_INFO.items()])])
    return _save(wb, out)


def export_path(path, out=None, center_deg=DEFAULT_CENTER_DEG, progress=None):
    """Прогін (папка з config.json) або серія (інша папка) -> .xlsx. Для analyze.py export."""
    if os.path.isfile(os.path.join(path, "config.json")):
        return export_run(path, out, center_deg, progress)
    return export_series(path, out, center_deg, progress)
