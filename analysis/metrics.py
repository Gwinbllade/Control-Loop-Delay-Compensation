"""Метрики якості утримання одного прогону (п. 3–4 ТЗ). Формули -- docs/METRICS.md."""

import math

import numpy as np
import pandas as pd

from .latency import run_latency

DEFAULT_CENTER_DEG = 5.0
SETTLE_BAND_DEG = 1.0  # час встановлення після зупинки -- вхід у ±1°
OSC_HYSTERESIS_DEG = 0.2  # перетин нуля рахується, лише якщо похибка відійшла від нуля на стільки
STOP_SPEED_DEG_S = 0.5  # швидше -- ціль рухається
STOP_MIN_S = 0.5  # коротші зупинки не аналізуються
DRIFT_WINDOW_S = 60.0
TRUTH_MATCH_S = 0.002  # рядок truth.csv належить кадру, якщо t_display + latency_s = t_cap з такою точністю
# Версія формул: 2 -- похибка як кутова відстань по сфері, «ціль у кадрі» з truth.csv (02.12.2026).
# 3 -- ω_max лише за першим циклом C1, omega_max_lf, lost_frac_fast, справність прогону (02.12.2026).
# Записується в summary.json; кеш переглядача з іншою версією вважається застарілим.
METRICS_VERSION = 3
# Відображення кутів серво на орієнтацію камери (tracker/sim/settings.py) -- значення за замовчуванням,
# якщо в знімку config.json прогону їх немає.
DEFAULT_GEOMETRY = {"PAN_DIR": -1, "TILT_DIR": 1, "PAN_FORWARD_DEG": 90.0, "TILT_LEVEL_DEG": 180.0}


# ---------------------------------------------------------------- вирівнювання
def _interp(t_src, y_src, t_dst):
    """Лінійна інтерполяція; поза діапазоном джерела -- NaN."""
    t_src = np.asarray(t_src, float)
    y_src = np.asarray(y_src, float)
    ok = np.isfinite(t_src) & np.isfinite(y_src)
    if ok.sum() < 2:
        return np.full(len(t_dst), np.nan)
    t_src, y_src = t_src[ok], y_src[ok]
    order = np.argsort(t_src)
    t_src, y_src = t_src[order], y_src[order]
    t_dst = np.asarray(t_dst, float)
    out = np.interp(t_dst, t_src, y_src)
    out[(t_dst < t_src[0]) | (t_dst > t_src[-1])] = np.nan
    return out


def _previous(t_src, y_src, t_dst):
    """Значення останнього відліку не пізніше t (для ознак на кшталт visible)."""
    t_src = np.asarray(t_src, float)
    idx = np.searchsorted(t_src, np.asarray(t_dst, float), side="right") - 1
    y = np.asarray(y_src, float)
    out = np.where(idx >= 0, y[np.clip(idx, 0, len(y) - 1)], np.nan)
    return out


def servo_time(servo):
    """Час вимірювання: час МК, переведений у час ПК; без синхронізації -- час отримання."""
    if "t_mcu_pc" in servo and servo["t_mcu_pc"].notna().any():
        return servo["t_mcu_pc"].fillna(servo["t_pc_recv"])
    return servo["t_pc_recv"]


# ---------------------------------------------------------------- геометрія сфери
def run_geometry(run):
    """Знаки й нулі відображення «кути серво -> камера» на момент прогону (знімок config.json)."""
    return {k: float(run.cfg(k, v)) for k, v in DEFAULT_GEOMETRY.items()}


def camera_basis(pan, tilt, geom=None):
    """Кути серво -> орти камери у світі (d -- вісь, r -- праворуч, u -- вгору), масиви (N, 3).

    Те саме, що settings.map_servo_to_camera + render.basis:
        yaw = −PAN_DIR·(pan − PAN_FORWARD_DEG),  pitch = −TILT_DIR·(tilt − TILT_LEVEL_DEG),
        d = (−sin yaw·cos pitch, cos yaw·cos pitch, sin pitch),  r = (cos yaw, sin yaw, 0),  u = r × d.
    За зенітом (pitch > 90°) камера «догори ногами» -- u дивиться вниз, як і в рендері кадру.
    """
    g = geom or DEFAULT_GEOMETRY
    pan = np.asarray(pan, float)
    tilt = np.asarray(tilt, float)
    yaw = np.radians(-g["PAN_DIR"] * (pan - g["PAN_FORWARD_DEG"]))
    pitch = np.radians(-g["TILT_DIR"] * (tilt - g["TILT_LEVEL_DEG"]))
    cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    d = np.stack([-sy * cp, cy * cp, sp], axis=-1)
    r = np.stack([cy, sy, np.zeros_like(cy)], axis=-1)
    u = np.cross(r, d)
    return d, r, u


def servo_direction(pan, tilt, geom=None):
    """Кути серво -> одиничний напрям осі камери у світі, (N, 3)."""
    return camera_basis(pan, tilt, geom)[0]


def sphere_angle(a, b):
    """Кут між напрямами a і b (рядки (N, 3)), градуси; atan2 -- точно і для малих кутів."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = np.sum(a * b, axis=-1)
    return np.degrees(np.arctan2(cross, dot))


def camera_errors(target_dir, pan, tilt, geom=None):
    """Похибка наведення: напрям на ціль відносно камери з кутами серво (pan, tilt).

    Повертає (e, e_x, e_y), градуси:
        e   = ∠(ціль, d) -- кутова відстань по сфері (не залежить від пари кутів серво);
        e_x = atan2(ціль·r, ціль·d) -- горизонтально в кадрі, > 0 -- ціль праворуч від центру;
        e_y = atan2(ціль·u, ціль·d) -- вертикально в кадрі, > 0 -- ціль вище центру.
    Для пінхол-камери ціль у кадрі ⇔ |e_x| ≤ HFOV/2 і |e_y| ≤ VFOV/2 (піксель x = cx + f·tan e_x).
    """
    d, r, u = camera_basis(pan, tilt, geom)
    a = np.asarray(target_dir, float)
    ad = np.sum(a * d, axis=-1)
    e = sphere_angle(a, d)
    e_x = np.degrees(np.arctan2(np.sum(a * r, axis=-1), ad))
    e_y = np.degrees(np.arctan2(np.sum(a * u, axis=-1), ad))
    return e, e_x, e_y


def _interp_dir(t_src, dirs, t_dst):
    """Лінійна інтерполяція одиничних напрямів по компонентах з нормуванням; поза діапазоном -- NaN.

    Інтерполюється напрям, а не кути серво: φ_ref перескакує між парами кутів «спереду» і «через
    зеніт» (pan на ~180°), і лінійна інтерполяція кутів між такими кадрами дала б хибний напрям.
    """
    out = np.stack([_interp(t_src, dirs[:, k], t_dst) for k in range(3)], axis=-1)
    n = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.where(n > 0, n, np.nan)


def theta_at(run, t):
    """Виміряні кути приводів на моменти t: з servo.csv, інакше з frames.csv."""
    s = run.servo
    if len(s) >= 2 and s["theta_p_meas"].notna().sum() >= 2:
        ts = servo_time(s)
        return _interp(ts, s["theta_p_meas"], t), _interp(ts, s["theta_t_meas"], t)
    f = run.frames
    return (_interp(f["t_cap"], f["theta_p_meas"], t), _interp(f["t_cap"], f["theta_t_meas"], t))


def truth_frame_times(run, tr):
    """t_cap кадру кожного рядка truth.csv: t_display + затримка кадру.

    Затримка -- колонка latency_s (з 03.12.2026, динамічна затримка SimParams.latency_profile),
    у старіших прогонах -- стала latency_s з config.json (sim) або CAMERA_DELAY_S.
    """
    t_disp = tr["t_display"].to_numpy(float)
    if "latency_s" in tr and tr["latency_s"].notna().all():
        return t_disp + tr["latency_s"].to_numpy(float)
    latency = (run.config.get("sim") or {}).get("latency_s")
    if latency is None:
        latency = run.cfg("CAMERA_DELAY_S", 0.05)
    return t_disp + float(latency)


def _truth_in_frame(run, tr, t):
    """Чи була ціль у самому кадрі t: x_screen_px/y_screen_px рядка truth.csv цього кадру.

    1.0 / 0.0, NaN -- невідомо (немає колонки або рядка). Рядок кадру -- той, у якого
    t_display + latency_s = t_cap (SimCamera пише t_display = t_cap − latency_s; truth_frame_times).
    """
    if "x_screen_px" not in tr or "y_screen_px" not in tr or len(tr) < 2:
        return np.full(len(t), np.nan)
    t_frame = truth_frame_times(run, tr)
    inside = (tr["x_screen_px"].notna() & tr["y_screen_px"].notna()).to_numpy(float)
    idx = np.clip(np.searchsorted(t_frame, t), 1, len(t_frame) - 1)
    left, right = idx - 1, idx
    near = np.where(np.abs(t - t_frame[left]) <= np.abs(t_frame[right] - t), left, right)
    ok = np.abs(t_frame[near] - t) <= TRUTH_MATCH_S
    return np.where(ok, inside[near], np.nan)


def frame_errors(run):
    """Таблиця по кадрах: еталон, виміряний кут, похибки e, e_x, e_y, e_img, ознаки втрати.

    Похибка -- кутова відстань по сфері між віссю камери (кути серво θ на t_cap) і напрямом на ціль
    (φ_ref на t_cap), а не різниця кутів серво по осях: та хибна біля зеніту (зсув pan дає
    ×cos висоти) і позаду (φ_ref і θ -- різні пари кутів того самого напряму). docs/METRICS.md, розділ 3.
    """
    f = run.frames
    t = f["t_cap"].to_numpy(float)
    out = pd.DataFrame({"t": t, "frame_idx": f["frame_idx"], "detected": f["detected"].astype(bool),
                        "missed_count": f["missed_count"]})
    out["theta_p"], out["theta_t"] = theta_at(run, t)
    out["e_img"] = np.hypot(f["alpha_deg"], f["beta_deg"])  # NaN без детекції

    tr = run.truth
    has_truth = len(tr) >= 2 and tr["phi_ref_p"].notna().sum() >= 2
    out.attrs["has_truth"] = has_truth
    geom = run_geometry(run)
    out.attrs["geom"] = geom
    if has_truth:
        tr = tr.sort_values("t_display")
        # φ_ref у шкалі серво -- для графіків і довідки; похибка рахується через напрям.
        out["phi_ref_p"] = _interp(tr["t_display"], tr["phi_ref_p"], t)
        out["phi_ref_t"] = _interp(tr["t_display"], tr["phi_ref_t"], t)
        out["visible"] = _previous(tr["t_display"], tr["visible"].fillna(1), t) > 0.5
        if "segment" in tr:
            idx = np.searchsorted(tr["t_display"].to_numpy(float), t, side="right") - 1
            seg = tr["segment"].to_numpy()
            out["segment"] = np.where(idx >= 0, seg[np.clip(idx, 0, len(seg) - 1)], None)
        ref_dir = _interp_dir(tr["t_display"], servo_direction(tr["phi_ref_p"], tr["phi_ref_t"], geom), t)
        out["e"], out["e_x"], out["e_y"] = camera_errors(ref_dir, out["theta_p"], out["theta_t"], geom)
        # Стара похибка (до 02.12.2026) -- різниця кутів серво по осях; лише довідка, метрики її не беруть.
        out["d_servo_p"] = out["phi_ref_p"] - out["theta_p"]
        out["d_servo_t"] = out["phi_ref_t"] - out["theta_t"]
        hfov, vfov = run.cfg("CAMERA_HFOV_DEG", 60.0), run.cfg("CAMERA_VFOV_DEG", 45.0)
        # Без еталону або θ на кадрі (краї прогону) -- невідомо, NaN, а не «поза FOV».
        in_fov = (out["e_x"].abs() <= hfov / 2) & (out["e_y"].abs() <= vfov / 2)
        out["in_fov"] = in_fov.where(out["e"].notna())
        # Правда про кадр, який бачив детектор (відрендерено з кутом камери на t_display).
        truth_in = pd.Series(_truth_in_frame(run, tr, t), index=out.index)
        out["in_frame_truth"] = truth_in.map({1.0: True, 0.0: False})
        out["in_view"] = out["in_frame_truth"].where(truth_in.notna(), out["in_fov"])
    else:
        out["visible"] = True

    # Втрата цілі: ціль видима (за еталоном), але не в кадрі (in_view) або не детектується
    # довше MAX_MISSED_FRAMES кадрів поспіль. Кадри, де ціль навмисно сховано (C5), не рахуються.
    max_missed = run.cfg("MAX_MISSED_FRAMES", 3)
    missed_vis = np.zeros(len(out), int)
    count = 0
    for i, (det, vis) in enumerate(zip(out["detected"], out["visible"])):
        if det:
            count = 0
        elif vis:
            count += 1
        missed_vis[i] = count
    lost = (missed_vis > max_missed) & out["visible"].to_numpy(bool)
    if has_truth:
        in_view = np.array([True if pd.isna(v) else bool(v) for v in out["in_view"]], bool)
        lost |= out["visible"].to_numpy(bool) & ~in_view
    out["lost"] = lost
    return out


# ---------------------------------------------------------------- метрики
def _stats_abs(x):
    x = np.abs(np.asarray(x, float))
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(rms=None, mean_abs=None, p95=None, max=None, n=0)
    return dict(rms=float(np.sqrt(np.mean(x ** 2))), mean_abs=float(x.mean()),
                p95=float(np.percentile(x, 95)), max=float(x.max()), n=int(len(x)))


def loss_episodes(err):
    """Епізоди втрати: (t_start, t_end або None, якщо ціль так і не захоплено знову)."""
    episodes = []
    start = None
    for t, lost in zip(err["t"], err["lost"]):
        if lost and start is None:
            start = t
        elif not lost and start is not None:
            episodes.append((start, t))
            start = None
    if start is not None:
        episodes.append((start, None))
    return episodes


def reappear_times(err):
    """C5: від появи цілі (visible 0 -> 1) до першої детекції, с."""
    out = []
    vis = err["visible"].to_numpy(bool)
    for i in range(1, len(err)):
        if vis[i] and not vis[i - 1]:
            for j in range(i, len(err)):
                if err["detected"].iat[j]:
                    out.append(float(err["t"].iat[j] - err["t"].iat[i]))
                    break
    return out


def stop_intervals(err, truth):
    """Ділянки, де ціль стоїть: segment == 'stop' або кутова швидкість еталону по сфері < STOP_SPEED_DEG_S."""
    if "segment" in err and (err["segment"] == "stop").any():
        still = (err["segment"] == "stop").to_numpy()
    else:
        t = err["t"].to_numpy(float)
        a = servo_direction(err["phi_ref_p"], err["phi_ref_t"], err.attrs.get("geom"))
        # Кутова швидкість напряму на ціль: середнє двох сусідніх кроків (як np.gradient), °/с.
        speed = np.full(len(t), np.inf)
        if len(t) > 1:
            dt = np.diff(t)
            step = sphere_angle(a[1:], a[:-1]) / np.where(dt > 0, dt, np.nan)
            speed[0], speed[-1] = step[0], step[-1]
            speed[1:-1] = (step[:-1] + step[1:]) / 2
        still = np.nan_to_num(speed, nan=np.inf) < STOP_SPEED_DEG_S
    intervals = []
    i = 0
    n = len(still)
    while i < n:
        if still[i]:
            j = i
            while j + 1 < n and still[j + 1]:
                j += 1
            if err["t"].iat[j] - err["t"].iat[i] >= STOP_MIN_S and i > 0:
                intervals.append((i, j))
            i = j + 1
        else:
            i += 1
    return intervals


def stop_response(err, intervals):
    """Перерегулювання, час встановлення в ±1° і кількість коливань після зупинки цілі.

    По осях кадру (e_x, e_y). Рух цілі перед зупинкою -- зсув напряму на ціль за 5 кадрів,
    спроєктований на r і u камери на початку зупинки (не різниця кутів серво).
    """
    overs, settles, oscs = [], [], []
    geom = err.attrs.get("geom")
    ref = servo_direction(err["phi_ref_p"], err["phi_ref_t"], geom)
    for i, j in intervals:
        k0 = max(0, i - 5)
        _, r_i, u_i = camera_basis(err["theta_p"].iat[i], err["theta_t"].iat[i], geom)
        delta = ref[i] - ref[k0]
        for axis, basis in (("x", r_i), ("y", u_i)):
            e = err[f"e_{axis}"].to_numpy(float)[i:j + 1]
            t = err["t"].to_numpy(float)[i:j + 1]
            move = float(np.degrees(np.dot(delta, basis)))
            if not np.isfinite(move) or abs(move) < 0.5 or not np.isfinite(e).any():
                continue  # по цій осі кадру ціль перед зупинкою не рухалась
            s = math.copysign(1.0, move)
            # Камера відстає -- ціль попереду за рухом, e того ж знака; проскочила -- протилежного.
            overs.append(float(max(0.0, np.nanmax(-s * e))))
            outside = np.where(np.abs(e) > SETTLE_BAND_DEG)[0]
            if len(outside) == 0:
                settles.append(0.0)
            elif outside[-1] < len(e) - 1:
                settles.append(float(t[outside[-1] + 1] - t[0]))
            else:
                settles.append(None)  # не встановилась до кінця зупинки
            sign, crossings = 0, 0
            for v in e[np.isfinite(e)]:
                if abs(v) < OSC_HYSTERESIS_DEG:
                    continue
                cur = 1 if v > 0 else -1
                if sign and cur != sign:
                    crossings += 1
                sign = cur
            oscs.append(crossings)
    settled = [s for s in settles if s is not None]
    return {
        "n_stops": len(intervals),
        "overshoot_deg": float(np.mean(overs)) if overs else None,
        "overshoot_max_deg": float(np.max(overs)) if overs else None,
        "settle_s": float(np.mean(settled)) if settled else None,
        "settle_failed": sum(s is None for s in settles),
        "n_osc": float(np.mean(oscs)) if oscs else None,
    }


def omega_table(err):
    """C1: для кожної ступені ω (segment) -- e_rms, кількість втрат і частка кадрів без цілі.

    Лише ПЕРША ділянка кожної ступені (перший цикл C1). C1 після 54 с починається знову
    з 10 °/с, і втрата, що тягнеться з кінця ступені 90 °/с, раніше зараховувалась ступені
    10 °/с -- ω_max реактивних методів виходила порожньою (серія test_20261202-160258).
    lost_frac -- частка кадрів ступені з втратою цілі (lost), серед кадрів, де ціль видима.
    """
    cols = ["omega_step", "e_rms", "e_mean_abs", "n_losses", "lost_frac", "duration_s"]
    if "segment" not in err:
        return pd.DataFrame(columns=cols)
    seg = pd.to_numeric(err["segment"], errors="coerce")
    block = (seg != seg.shift()).cumsum()  # номер безперервної ділянки
    first = {}
    for b, omega in zip(block[seg.notna()], seg[seg.notna()]):
        first.setdefault(float(omega), b)
    rows = []
    for omega in sorted(first):
        part = err[(block == first[omega]).to_numpy()]
        if len(part) < 2:
            continue
        vis = part["visible"].to_numpy(bool) if "visible" in part else np.ones(len(part), bool)
        st = _stats_abs(part["e"])
        rows.append({"omega_step": omega, "e_rms": st["rms"], "e_mean_abs": st["mean_abs"],
                     "n_losses": len(loss_episodes(part)),
                     "lost_frac": float(part["lost"].to_numpy(bool)[vis].mean()) if vis.any() else None,
                     "duration_s": float(part["t"].iat[-1] - part["t"].iat[0])})
    return pd.DataFrame(rows, columns=cols)


OMEGA_LOST_FRAC_MAX = 0.05  # omega_max_lf: ступінь «утримано», якщо без цілі ≤ 5 % її кадрів


def omega_max(table):
    """Найбільша ступінь ω, до якої включно жодної втрати цілі (перший цикл C1)."""
    best = None
    for _, row in table.sort_values("omega_step").iterrows():
        if row["n_losses"] > 0:
            break
        best = row["omega_step"]
    return best


def omega_max_lost_frac(table, max_frac=OMEGA_LOST_FRAC_MAX):
    """Найбільша ступінь ω, до якої включно ціль поза кадром не довше max_frac часу ступені.

    Методи прогнозу на розвороті C1 ненадовго проскакують ціль (епізод втрати на 2–3 кадри),
    а реактивний відстає, але тримає її в кадрі -- за omega_max (жодної втрати) реактивний
    виглядає кращим, хоча на 90 °/с губить ціль на 17–37 % часу проти 5–7 % (серія
    test_20261202-160258). Ця метрика порівнює саме частку часу без цілі.
    """
    best = None
    for _, row in table.sort_values("omega_step").iterrows():
        lf = row["lost_frac"]
        if lf is None or not np.isfinite(lf) or lf > max_frac:
            break
        best = row["omega_step"]
    return best


def drift_table(err, window_s=DRIFT_WINDOW_S):
    """Тривалий прогін: e_rms у вікнах по window_s."""
    if len(err) == 0:
        return pd.DataFrame(columns=["window", "t_start", "e_rms", "n_losses"])
    t0 = err["t"].iat[0]
    win = ((err["t"] - t0) // window_s).astype(int)
    rows = [{"window": int(w), "t_start": float(w * window_s), "e_rms": _stats_abs(part["e"])["rms"],
             "n_losses": len(loss_episodes(part))} for w, part in err.groupby(win)]
    return pd.DataFrame(rows)


def pred_error(run, err):
    """Похибка самого прогнозу: кут по сфері між φ_pred(t) і φ_ref(t + horizon)."""
    f = run.frames
    if "phi_pred_p" not in f or f["phi_pred_p"].notna().sum() == 0 or not err.attrs.get("has_truth"):
        return None
    geom = err.attrs.get("geom")
    tr = run.truth.sort_values("t_display")
    t_future = f["t_cap"].to_numpy(float) + f["horizon_s"].fillna(0).to_numpy(float)
    ref = _interp_dir(tr["t_display"], servo_direction(tr["phi_ref_p"], tr["phi_ref_t"], geom), t_future)
    pred = servo_direction(f["phi_pred_p"], f["phi_pred_t"], geom)
    return _stats_abs(sphere_angle(pred, ref))["rms"]


def run_metrics(run, center_deg=DEFAULT_CENTER_DEG):
    """Усі метрики прогону -> (summary dict, таблиці для збереження)."""
    err = frame_errors(run)
    f = run.frames
    cfg = run.config
    duration = run.runtime.get("duration_s") or (float(f["t_cap"].iat[-1] - f["t_cap"].iat[0]) if len(f) > 1 else None)
    hfov = run.cfg("CAMERA_HFOV_DEG", 60.0)
    if isinstance(center_deg, str) and center_deg == "fov6":
        center_deg = hfov / 6

    s = {"run_id": run.run_id, "scenario": cfg.get("scenario"), "mode": cfg.get("mode"),
         "horizon_s": cfg.get("horizon_s"), "filter": (cfg.get("filter") or {}).get("name"),
         "repeat": cfg.get("repeat"), "n_frames": int(len(f)), "duration_s": duration,
         "has_truth": bool(err.attrs.get("has_truth")), "metrics_version": METRICS_VERSION}
    tables = {"frame_errors": err}

    if s["has_truth"]:
        tot = _stats_abs(err["e"])
        s.update(e_rms=tot["rms"], e_mean_abs=tot["mean_abs"], e_p95=tot["p95"], e_max=tot["max"])
        for axis in ("x", "y"):
            a = _stats_abs(err[f"e_{axis}"])
            s.update({f"e_rms_{axis}": a["rms"], f"e_mean_abs_{axis}": a["mean_abs"],
                      f"e_p95_{axis}": a["p95"], f"e_max_{axis}": a["max"]})
        valid = err["e"].notna()
        s["center_deg"] = center_deg
        s["center_ratio"] = float((err.loc[valid, "e"] <= center_deg).mean()) if valid.any() else None
        # Ціль у кадрі: правда сцени (in_frame_truth), де її немає -- геометрія (in_fov); див. in_view.
        vis = err["visible"] & err["in_view"].notna()
        s["fov_ratio"] = float(err.loc[vis, "in_view"].astype(float).mean()) if vis.any() else None
        vis_g = err["visible"] & err["in_fov"].notna()
        s["fov_ratio_geom"] = float(err.loc[vis_g, "in_fov"].astype(float).mean()) if vis_g.any() else None
        s["pred_err_rms"] = pred_error(run, err)

        stops = stop_intervals(err, run.truth)
        s.update(stop_response(err, stops))

        if str(cfg.get("scenario")).upper() == "C1":
            table = omega_table(err)
            tables["omega"] = table
            s["omega_max"] = omega_max(table)
            s["omega_max_lf"] = omega_max_lost_frac(table)
            # Частка часу без цілі на двох найшвидших ступенях (80 і 90 °/с) -- де методи розходяться.
            fast = table[table["omega_step"] >= 80]
            s["lost_frac_fast"] = float(fast["lost_frac"].mean()) if len(fast) and fast["lost_frac"].notna().any() \
                else None
        if duration and duration >= 2 * DRIFT_WINDOW_S:
            drift = drift_table(err)
            tables["drift"] = drift
            ok = drift.dropna(subset=["e_rms"])
            if len(ok) >= 2:
                s["e_rms_drift_per_min"] = float(np.polyfit(ok["t_start"] / 60, ok["e_rms"], 1)[0])

    img = _stats_abs(err["e_img"])
    s.update(e_img_rms=img["rms"], e_img_mean=img["mean_abs"], e_img_p95=img["p95"],
             detect_ratio=float(err["detected"].mean()) if len(err) else None)

    episodes = loss_episodes(err)
    s["n_losses"] = len(episodes)
    reacq = [b - a for a, b in episodes if b is not None]
    s["t_reacq_mean"] = float(np.mean(reacq)) if reacq else None
    s["n_not_reacquired"] = sum(b is None for _, b in episodes)
    reap = reappear_times(err) if s["has_truth"] else []
    s["t_reappear_detect_mean"] = float(np.mean(reap)) if reap else None

    # Технічні показники.
    if len(f) > 1:
        t = f["t_cap"].to_numpy(float)
        s["fps"] = float((len(t) - 1) / (t[-1] - t[0]))
        busy = (f["t_cmd_ready"] - f["t_det_start"]).to_numpy(float)
        busy = busy[np.isfinite(busy)]
        s["loop_hz"] = float(1.0 / busy.mean()) if len(busy) and busy.mean() > 0 else None
    ev = run.events
    s["frame_drops"] = int((ev["type"] == "frame_drop").sum()) if len(ev) else 0
    s["serial_timeouts"] = int(((ev["type"] == "serial_timeout") &
                                ~ev["details"].astype(str).str.contains("відновлено")).sum()) if len(ev) else 0
    s["cmd_rate_hz"] = float(len(run.cmds) / duration) if duration else None
    if len(run.servo) > 1:
        ts = servo_time(run.servo).to_numpy(float)
        s["servo_rate_hz"] = float((len(ts) - 1) / (ts[-1] - ts[0])) if ts[-1] > ts[0] else None
    s["cpu_load"] = run.runtime.get("cpu_load")
    # Справність прогону (зависання серво, втрачені кадри, перезавантаження Arduino) -- validity.py.
    try:
        from .validity import run_validity
        s.update(run_validity(run))
    except Exception as exc:  # noqa: BLE001 -- перевірка не має зривати метрики
        s["validity_error"] = f"{type(exc).__name__}: {exc}"

    # Складові затримки, що видно з самого прогону.
    for name, st in run_latency(run).items():
        s[f"{name}_mean"] = st["mean"]
        s[f"{name}_p95"] = st["p95"]

    # Ідентичність цілі серед кількох об'єктів (analysis/identity.py): лише якщо є дані;
    # помилка тут не має зривати решту метрик прогону.
    try:
        from .identity import identity_metrics
        s.update(identity_metrics(run))
    except Exception as exc:  # noqa: BLE001
        s["identity_error"] = f"{type(exc).__name__}: {exc}"
    return s, tables
