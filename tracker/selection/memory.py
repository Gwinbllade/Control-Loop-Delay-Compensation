"""Селектор цілі з пам'яттю про об'єкт: камера супроводжує ПЕРШИЙ зафіксований об'єкт.

Метод, рівняння, вибір параметрів і результати -- docs/MEMORY.md. Коротко:

* Положення об'єкта ведеться в абсолютних кутах φ = θ + (α, β)
  (tracker.geometry.absolute_angles; θ -- виміряний кут камери на момент
  зйомки, без нього -- заданий). Тому поворот самої камери не сприймається
  як рух об'єкта.
* Модель руху -- фільтр Калмана зі сталою швидкістю (CV) окремо по pan і
  tilt (_CVKalman). Під час втрати прогноз швидкості затухає (модель
  Орнштейна–Уленбека), а невизначеність положення росте.
* Ознаки ідентичності: положення (строб Махаланобіса), кутовий розмір
  рамки (EMA), вигляд -- 2D-гістограма H-S вмісту рамки з ядром
  Єпанечникова (відстань Бхаттачар'ї). Для детекторів з класами (YOLO)
  зіставляються лише детекції того самого Detection.label.
* Автомат станів: SEARCH → TENTATIVE → LOCKED ⇄ LOST → (повторна
  ідентифікація → LOCKED | тайм-аут → RELEASED → SEARCH).

До захоплення селектор поводиться як primary (повертає провідного
кандидата, на першому кадрі -- найбільший об'єкт), тож камера не стоїть.
Після захоплення інші об'єкти ігноруються; поки ціль не знайдено, select()
повертає None (камера тримає позицію).

track_id у поверненій детекції: 0 -- ще не захоплено (кандидат), 1, 2, … --
номер захопленої цілі (новий номер -- лише після RELEASED).

Події (events.csv через self._event): track_locked, track_lost,
track_reidentified, switch_rejected (найбільший/найвпевненіший об'єкт
кадру -- не наша ціль; одна подія на неперервний епізод), track_released.
"""

import math
from dataclasses import dataclass, replace
from typing import List, Optional

import cv2
import numpy as np

from .. import config
from ..detection.base import pick_primary
from ..geometry import absolute_angles, pan_scale, pixel_to_angles
from .base import SELECTORS, TargetSelector

# Стани автомата (атрибут MemorySelector.state).
SEARCH = "SEARCH"  # кандидатів немає
TENTATIVE = "TENTATIVE"  # є кандидати, жоден ще не підтверджений
LOCKED = "LOCKED"  # ціль захоплено і зіставлено на останніх кадрах
LOST = "LOST"  # ціль захоплено, але кілька кадрів поспіль не знайдено

AFTER_TIMEOUT = ("keep", "reacquire")


# ---------------------------------------------------------------- модель руху
def _axis_scale(phi_t):
    """Масштаб осей (pan, tilt): поворот pan на Δ зсуває напрям на Δ/|pan_scale|.

    Шум вимірювання і прискорення задано в «справжніх» кутах (як для tilt),
    тому для pan вони множаться на |pan_scale(φ_t)| (див. geometry.pan_scale).
    """
    return np.array([abs(pan_scale(phi_t)), 1.0])


class _CVKalman:
    """Фільтр Калмана зі сталою швидкістю (CV) для двох незалежних осей.

    Стан осі i: x_i = [φ_i, ω_i]ᵀ (°, °/с). Між кадрами (Δt):
        x⁻ = F x,   P⁻ = F P Fᵀ + s_i²·Q,
        F = [[1, Δt], [0, 1]],   Q = q·[[Δt³/3, Δt²/2], [Δt²/2, Δt]]
    (білий шум прискорення зі спектральною густиною q). Вимірювання --
    лише положення: z = φ_i + v, R_i = s_i²·σ_z². s = _axis_scale(φ_t).

    damp_tau -- прогноз під час втрати: швидкість затухає за Орнштейном–Уленбеком,
        F = [[1, τ(1 − e^(−Δt/τ))], [0, e^(−Δt/τ)]]
    (Q лишається як у CV -- консервативна оцінка росту невизначеності).
    Прогноз завжди рахується від моменту останнього оновлення, тому стан
    між вимірюваннями не змінюється.
    """

    def __init__(self, z, t, sigma_z, q, vel_sigma0):
        s = _axis_scale(z[1])
        self.x = np.array([[z[0], 0.0], [z[1], 0.0]], float)
        self.P = np.zeros((2, 2, 2))
        for i in range(2):
            self.P[i] = np.diag([(sigma_z * s[i]) ** 2, (vel_sigma0 * s[i]) ** 2])
        self.t = t
        self.sigma_z = sigma_z
        self.q = q

    def predicted(self, t, damp_tau=None):
        """(x⁻, P⁻) на момент t; стан фільтра не змінюється."""
        dt = max(0.0, t - self.t)
        if damp_tau:
            a = math.exp(-dt / damp_tau)
            F = np.array([[1.0, damp_tau * (1.0 - a)], [0.0, a]])
        else:
            F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        s = _axis_scale(self.x[1, 0])
        x = self.x @ F.T
        P = np.einsum("ij,njk,lk->nil", F, self.P, F) + Q[None] * (s ** 2)[:, None, None]
        return x, P

    def innovation(self, z, x, P):
        """Нев'язка ν = z − φ⁻, її дисперсія S по осях і масштаб осей s."""
        s = _axis_scale(x[1, 0])
        nu = np.asarray(z, float) - x[:, 0]
        S = P[:, 0, 0] + (self.sigma_z * s) ** 2
        return nu, S, s

    def update(self, z, t, damp_tau=None):
        x, P = self.predicted(t, damp_tau)
        nu, S, _ = self.innovation(z, x, P)
        K = P[:, :, 0] / S[:, None]  # (вісь, 2)
        self.x = x + K * nu[:, None]
        self.P = P - K[:, :, None] * P[:, 0, :][:, None, :]
        self.t = t

    @property
    def phi(self):
        return float(self.x[0, 0]), float(self.x[1, 0])

    @property
    def omega(self):
        return float(self.x[0, 1]), float(self.x[1, 1])


# ---------------------------------------------------------------- вигляд
def appearance_hist(frame, det, bins=(16, 8), max_side=48):
    """Дескриптор вигляду: 2D-гістограма H-S вмісту рамки, нормована до суми 1.

    Пікселі зважено ядром Єпанечникова k(r) = max(0, 1 − r²) від центру
    рамки (як у ядерному супроводі Comaniciu–Ramesh–Meer): фон по краях
    рамки важить менше. Рамку попередньо зменшено до max_side пікселів по
    довшій стороні (швидкість однакова для малого дрона і людини на весь
    кадр). Яскравість V не враховується -- стійкість до освітлення.
    Повертає None, якщо рамка порожня.
    """
    if frame is None:
        return None
    H, W = frame.shape[:2]
    x0, y0 = max(int(det.x), 0), max(int(det.y), 0)
    x1, y1 = min(int(det.x + det.w), W), min(int(det.y + det.h), H)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    roi = frame[y0:y1, x0:x1]
    k = max_side / max(roi.shape[:2])
    if k < 1.0:
        roi = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx + 0.5 - w / 2) / (w / 2)) ** 2 + ((yy + 0.5 - h / 2) / (h / 2)) ** 2
    weight = np.clip(1.0 - r2, 0.0, None)
    nh, ns = bins
    hi = (hsv[..., 0].astype(np.int32) * nh) // 180
    si = (hsv[..., 1].astype(np.int32) * ns) // 256
    hist = np.bincount((hi * ns + si).ravel(), weights=weight.ravel(), minlength=nh * ns)
    total = hist.sum()
    return hist / total if total > 0 else None


def bhattacharyya(p, q):
    """Відстань Бхаттачар'ї між нормованими гістограмами: √(1 − Σ√(p·q)), 0..1."""
    return math.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(p * q)))))


# ---------------------------------------------------------------- дані
@dataclass
class _Meas:
    """Одна детекція кадру, переведена в кути."""

    det: object
    phi: np.ndarray  # (φ_p, φ_t), °
    size: float  # кутовий розмір √(w°·h°)
    wh: np.ndarray  # кутові ширина і висота рамки (w°, h°)
    rank: int  # місце за pick_primary (0 -- його обрав би primary)
    hist: object = None
    hist_done: bool = False


@dataclass
class _Track:
    """Кандидат або захоплена ціль."""

    kf: _CVKalman
    size: float  # √(ŵ·ĥ)
    wh: np.ndarray  # згладжені кутові ширина і висота рамки
    hist: Optional[np.ndarray]
    label: Optional[str]
    det: object
    rank: int
    t_last: float
    hits: int = 1
    misses: int = 0
    merged_since: Optional[float] = None  # з якого часу ціль у злитій рамці (None -- ні)
    coexisted: bool = False  # (інші об'єкти) бачили на одному кадрі з ціллю -- точно не ціль


@dataclass
class _Match:
    cost: float
    meas: _Meas
    d2: float  # квадрат відстані Махаланобіса
    dist: float  # кутова відстань від прогнозу, ° (pan зведено до справжнього кута)
    c_app: float
    ratio: float  # відношення розмірів ≥ 1
    in_maha: bool


@SELECTORS.register("memory", title="Пам'ять про об'єкт",
                    tip="Супровід першого зафіксованого об'єкта: захоплення після "
                        f"{config.MEMORY_CONFIRM_FRAMES} кадрів поспіль, далі інші об'єкти ігноруються.\n"
                        "Модель цілі — положення й швидкість в абсолютних кутах (Калман), кутовий розмір "
                        "і гістограма кольору H-S. Якщо ціль зникла — камера тримає позицію і чекає її "
                        f"{config.MEMORY_TIMEOUT_S:g} с; повертається — повторна ідентифікація за виглядом.\n"
                        "Опис методу — docs/MEMORY.md.")
class MemorySelector(TargetSelector):
    """Пам'ять про об'єкт: автомат SEARCH → TENTATIVE → LOCKED ⇄ LOST → RELEASED.

    Параметри конструктора (за замовчуванням -- MEMORY_* з config.py; у CLI
    --selector-param ключ=значення):
        confirm_frames   -- кадрів поспіль для захоплення;
        timeout_s        -- скільки чекати втрачену ціль;
        after_timeout    -- "keep" (і далі лише ця ціль, строб на весь кадр,
                            суворий поріг вигляду) або "reacquire" (забути і
                            захопити нову за правилом першого підтвердженого);
        lost_frames      -- кадрів без зіставлення до стану LOST;
        meas_sigma_deg, accel_q, init_vel_sigma, vel_tau_s -- фільтр Калмана;
        gate_chi2, gate_min_deg, reid_speed_deg_s, reid_gate_max_deg,
        reid_confirm_frames -- строб;
        w_pos, w_size, w_app, size_ratio_max, app_max, reid_app_max -- вартість;
        hist_bins, hist_alpha, update_cost, max_candidates;
        merge_ratio, merge_max_s -- злиття рамок (зіставлення без оновлення фільтра);
        exclusion, others_max_misses -- принцип виключення: інші об'єкти теж ведуться
                            фільтрами, і детекцію, яку краще пояснює інший об'єкт,
                            бачений одночасно з ціллю, ціль не забирає.

    Атрибути для GUI/аналізу: state, track_id (номер захопленої цілі або
    None), phi і omega (оцінка положення і швидкості цілі, ° і °/с, або
    None), stats (лічильники подій).
    """

    def __init__(self, confirm_frames=config.MEMORY_CONFIRM_FRAMES, timeout_s=config.MEMORY_TIMEOUT_S,
                 after_timeout=config.MEMORY_AFTER_TIMEOUT, lost_frames=config.MEMORY_LOST_FRAMES,
                 meas_sigma_deg=config.MEMORY_MEAS_SIGMA_DEG, accel_q=config.MEMORY_ACCEL_Q,
                 init_vel_sigma=config.MEMORY_INIT_VEL_SIGMA, vel_tau_s=config.MEMORY_VEL_TAU_S,
                 gate_chi2=config.MEMORY_GATE_CHI2, gate_min_deg=config.MEMORY_GATE_MIN_DEG,
                 reid_speed_deg_s=config.MEMORY_REID_SPEED_DEG_S,
                 reid_gate_max_deg=config.MEMORY_REID_GATE_MAX_DEG,
                 reid_confirm_frames=config.MEMORY_REID_CONFIRM_FRAMES,
                 w_pos=config.MEMORY_W_POS, w_size=config.MEMORY_W_SIZE, w_app=config.MEMORY_W_APP,
                 size_ratio_max=config.MEMORY_SIZE_RATIO_MAX, app_max=config.MEMORY_APP_MAX,
                 reid_app_max=config.MEMORY_REID_APP_MAX, hist_bins=config.MEMORY_HIST_BINS,
                 hist_alpha=config.MEMORY_HIST_ALPHA, update_cost=config.MEMORY_UPDATE_COST,
                 max_candidates=config.MEMORY_MAX_CANDIDATES, merge_ratio=config.MEMORY_MERGE_RATIO,
                 merge_max_s=config.MEMORY_MERGE_MAX_S, others_max_misses=config.MEMORY_OTHERS_MAX_MISSES,
                 exclusion=config.MEMORY_EXCLUSION):
        if after_timeout not in AFTER_TIMEOUT:
            raise ValueError(f"after_timeout має бути одним з {AFTER_TIMEOUT}, а не {after_timeout!r}")
        self.confirm_frames = max(1, int(confirm_frames))
        self.timeout_s = float(timeout_s)
        self.after_timeout = after_timeout
        self.lost_frames = max(1, int(lost_frames))
        self.meas_sigma_deg = float(meas_sigma_deg)
        self.accel_q = float(accel_q)
        self.init_vel_sigma = float(init_vel_sigma)
        self.vel_tau_s = float(vel_tau_s)
        self.gate_chi2 = float(gate_chi2)
        self.gate_min_deg = float(gate_min_deg)
        self.reid_speed_deg_s = float(reid_speed_deg_s)
        self.reid_gate_max_deg = float(reid_gate_max_deg)
        self.reid_confirm_frames = max(1, int(reid_confirm_frames))
        self.w_pos, self.w_size, self.w_app = float(w_pos), float(w_size), float(w_app)
        self.size_ratio_max = float(size_ratio_max)
        self.app_max = float(app_max)
        self.reid_app_max = float(reid_app_max)
        self.hist_bins = tuple(int(b) for b in hist_bins)
        self.hist_alpha = float(hist_alpha)
        self.update_cost = float(update_cost)
        self.max_candidates = max(1, int(max_candidates))
        self.merge_ratio = float(merge_ratio)
        self.merge_max_s = float(merge_max_s)
        self.others_max_misses = max(0, int(others_max_misses))
        self.exclusion = bool(exclusion)
        self._next_id = 0
        self.stats = {"locked": 0, "lost": 0, "reidentified": 0, "released": 0, "rejected_frames": 0,
                      "merged_frames": 0, "excluded": 0}
        self._clear()

    # ---- стан ----
    def _clear(self):
        self.state = SEARCH
        self.track: Optional[_Track] = None
        self.track_id = None
        self._cands: List[_Track] = []
        self._others: List[_Track] = []  # інші об'єкти після захоплення (принцип виключення)
        self._pending = None  # (φ, t, кадрів) -- кандидат на повторну ідентифікацію поза стробом
        self._timed_out = False
        self._rejecting = False
        self._light = False  # щойно змінилося освітлення -- вигляд не перевіряється
        self._weak_ref = None

    def reset(self):
        """Забути ціль і кандидатів; наступна ціль отримає новий номер."""
        if self.track is not None:
            self.stats["released"] += 1
            self._event("track_released", f"id={self.track_id} причина=reset")
        self._clear()

    @property
    def phi(self):
        return None if self.track is None else self.track.kf.phi

    @property
    def omega(self):
        return None if self.track is None else self.track.kf.omega

    # ---- головний метод ----
    def select(self, detections, frame, timestamp, ctx=None):
        detections = self._filter_weak(detections, timestamp)
        # Після різкої зміни освітлення колір ненадійний: вигляд не перевіряється і не
        # оновлюється (config.LIGHT_HOLD_S), лишаються положення і розмір.
        self._light = ctx is not None and ctx.light_recent(timestamp)
        meas = self._measure(detections, frame, ctx)
        if self.state in (SEARCH, TENTATIVE):
            chosen = self._search(meas, frame, timestamp)
        elif self.state == LOCKED:
            chosen = self._locked(meas, frame, timestamp)
        else:
            chosen = self._lost(meas, frame, timestamp)
        if self.track is not None and self.state in (LOCKED, LOST):
            self._update_others(meas, chosen, frame, timestamp)
        self._check_rejected(detections, meas, chosen, timestamp)
        self._remember(chosen, timestamp)
        return chosen

    # ---- вимірювання ----
    def _measure(self, detections, frame, ctx):
        theta = ctx.angles if ctx is not None else None
        if ctx is not None:
            frame_size = ctx.frame_size
        elif frame is not None:
            frame_size = (frame.shape[1], frame.shape[0])
        else:
            frame_size = None
        order = sorted(range(len(detections)),
                       key=lambda i: (-detections[i].confidence, -detections[i].area))
        rank = {i: r for r, i in enumerate(order)}
        out = []
        for i, det in enumerate(detections):
            u, v = det.center
            if theta is not None:
                phi = absolute_angles(u, v, theta, frame_size)
            else:
                # Кут камери невідомий: кути відносно оптичної осі (поворот камери
                # тоді не компенсується, див. docs/MEMORY.md, «Обмеження»).
                phi = pixel_to_angles(u, v, config.TILT_LEVEL_DEG, frame_size)
            wh = np.array([max(det.w, 1) * config.DEG_PER_PX_X, max(det.h, 1) * config.DEG_PER_PX_Y])
            out.append(_Meas(det, np.array(phi, float), math.sqrt(wh[0] * wh[1]), wh, rank[i]))
        return out

    def _hist(self, frame, m):
        if frame is None:  # інші об'єкти ведуться без гістограм
            return m.hist
        if not m.hist_done:
            m.hist = appearance_hist(frame, m.det, self.hist_bins)
            m.hist_done = True
        return m.hist

    def _new_track(self, m, frame, t):
        kf = _CVKalman(m.phi, t, self.meas_sigma_deg, self.accel_q, self.init_vel_sigma)
        return _Track(kf=kf, size=m.size, wh=m.wh.copy(), hist=self._hist(frame, m), label=m.det.label, det=m.det,
                      rank=m.rank, t_last=t)

    def _blend(self, tr, m, frame):
        """Повільне оновлення розміру і вигляду (EMA з hist_alpha)."""
        a = self.hist_alpha
        tr.wh = np.exp((1 - a) * np.log(tr.wh) + a * np.log(m.wh))
        tr.size = math.sqrt(tr.wh[0] * tr.wh[1])
        if frame is None or self._light:
            return  # кольори кадру зі зміненою експозицією не вчимо
        h = self._hist(frame, m)
        if h is not None:
            tr.hist = h if tr.hist is None else (1 - a) * tr.hist + a * h
            tr.hist = tr.hist / tr.hist.sum()

    # ---- зіставлення ----
    def _gate(self, tr, m, x, P, radius, frame, app_limit, maha_gate=True):
        """Перевіряє детекцію m на строб і пороги; повертає _Match або None.

        Строб: d² ≤ gate_chi2 (якщо maha_gate) або кутова відстань ≤ radius. У стані
        LOST maha_gate = False: дисперсія прогнозу за моделлю CV росте як Δt³ і через
        ~0.5 с охопила б пів кадру, тому радіус задає явна межа кутової швидкості цілі.
        """
        if m.det.label != tr.label:
            return None  # лише той самий клас (для детекторів з класами)
        nu, S, s = tr.kf.innovation(m.phi, x, P)
        d2 = float(np.sum(nu ** 2 / S))
        dist = math.hypot(nu[0] / s[0], nu[1])
        in_maha = d2 <= self.gate_chi2
        if not ((maha_gate and in_maha) or dist <= radius):
            return None
        ratio = max(m.size / tr.size, tr.size / m.size)
        if ratio > self.size_ratio_max:
            return None
        c_app = 0.0
        h = None if self._light else self._hist(frame, m)
        if h is not None and tr.hist is not None:
            c_app = bhattacharyya(h, tr.hist)
            if c_app > app_limit:
                return None
        c_pos = min(1.0, d2 / self.gate_chi2, dist / radius if radius > 0 else math.inf)
        c_size = math.log(ratio) / math.log(self.size_ratio_max) if self.size_ratio_max > 1 else 0.0
        cost = self.w_pos * c_pos + self.w_size * c_size + self.w_app * c_app
        return _Match(cost, m, d2, dist, c_app, ratio, in_maha)

    def _search(self, meas, frame, t):
        """SEARCH/TENTATIVE: ведемо кандидатів, захоплюємо перший підтверджений."""
        pairs = []
        for ci, c in enumerate(self._cands):
            x, P = c.kf.predicted(t)
            for mi, m in enumerate(meas):
                # До захоплення вигляд ще не перевіряється (лише накопичується).
                match = self._gate(c, m, x, P, self.gate_min_deg, frame, app_limit=math.inf)
                if match is not None:
                    pairs.append((match.d2, ci, mi))
        pairs.sort()
        matched, used = {}, set()
        for _, ci, mi in pairs:  # жадібне глобальне зіставлення за відстанню Махаланобіса
            if ci not in matched and mi not in used:
                matched[ci] = mi
                used.add(mi)
        cands = []
        for ci, c in enumerate(self._cands):
            if ci not in matched:
                continue  # потрібно confirm_frames кадрів ПОСПІЛЬ -- пропуск скидає кандидата
            m = meas[matched[ci]]
            c.kf.update(m.phi, t)
            c.hits += 1
            c.det, c.rank, c.t_last = m.det, m.rank, t
            self._blend(c, m, frame)
            cands.append(c)
        for mi in sorted((i for i in range(len(meas)) if i not in used), key=lambda i: meas[i].rank):
            if len(cands) >= self.max_candidates:
                break
            cands.append(self._new_track(meas[mi], frame, t))
        self._cands = cands
        self.state = TENTATIVE if cands else SEARCH
        if not cands:
            return None
        lead = min(cands, key=lambda c: (-c.hits, c.rank))
        if lead.hits >= self.confirm_frames:
            self._lock(lead, t)
            return replace(lead.det, track_id=self.track_id)
        # До захоплення -- як primary: провідний кандидат (на першому кадрі -- найбільший).
        return replace(lead.det, track_id=0)

    def _lock(self, c, t):
        self._next_id += 1
        self.track, self.track_id = c, self._next_id
        # Решта кандидатів -- інші об'єкти, які бачили одночасно з ціллю.
        self._others = [o for o in self._cands if o is not c]
        for o in self._others:
            o.coexisted = True
        self._cands = []
        self.state = LOCKED
        self.stats["locked"] += 1
        p, q = c.kf.phi
        self._event("track_locked", f"id={self.track_id} frames={c.hits} phi_p={p:.2f} phi_t={q:.2f} "
                                    f"size_deg={c.size:.2f} label={c.label}")

    def _candidates(self, meas, frame, t, lost):
        tr = self.track
        damp = self.vel_tau_s if lost else None
        x, P = tr.kf.predicted(t, damp)
        if not lost:
            radius, app_limit = self.gate_min_deg, self.app_max
        elif self._timed_out:  # after_timeout="keep": ціль може бути будь-де, вирішує вигляд
            radius, app_limit = math.inf, self.reid_app_max
        else:
            radius = min(self.gate_min_deg + self.reid_speed_deg_s * (t - tr.t_last), self.reid_gate_max_deg)
            app_limit = self.reid_app_max
        out = [m for m in (self._gate(tr, m, x, P, radius, frame, app_limit, maha_gate=not lost) for m in meas)
               if m is not None]
        if self.exclusion and out:
            out = [m for m in out if not self._explained_by_other(m, tr, t)]
        return sorted(out, key=lambda m: m.cost)

    def _explained_by_other(self, match, tr, t):
        """Принцип виключення: детекцію краще пояснює інший об'єкт, бачений разом з ціллю.

        Інший об'єкт, що спостерігався на одному кадрі з ціллю (coexisted), -- точно не
        ціль. Якщо його прогноз пояснює детекцію краще (менша відстань Махаланобіса), ніж
        прогноз цілі, детекція належить йому. Злиті рамки (перетин) не виключаються --
        вони належать обом.
        """
        m = match.meas
        if np.any(m.wh > tr.wh * self.merge_ratio):
            return False
        for o in self._others:
            if not o.coexisted or o.hits < 2:
                continue
            x, P = o.kf.predicted(t)
            nu, S, _ = o.kf.innovation(m.phi, x, P)
            d2 = float(np.sum(nu ** 2 / S))
            if d2 <= self.gate_chi2 and d2 < match.d2:
                self.stats["excluded"] += 1
                return True
        return False

    def _update_others(self, meas, chosen, frame, t):
        """Супровід інших об'єктів (без гістограм): ті самі фільтри і строби, що й для кандидатів."""
        target_seen = chosen is not None
        rest = [m for m in meas if chosen is None or m.det is not self.track.det]
        pairs = []
        for oi, o in enumerate(self._others):
            x, P = o.kf.predicted(t)
            for mi, m in enumerate(rest):
                match = self._gate(o, m, x, P, self.gate_min_deg, None, app_limit=math.inf)
                if match is not None:
                    pairs.append((match.d2, oi, mi))
        pairs.sort()
        matched, used = {}, set()
        for _, oi, mi in pairs:
            if oi not in matched and mi not in used:
                matched[oi] = mi
                used.add(mi)
        others = []
        for oi, o in enumerate(self._others):
            if oi in matched:
                m = rest[matched[oi]]
                o.kf.update(m.phi, t)
                o.hits += 1
                o.misses = 0
                o.det, o.t_last = m.det, t
                o.coexisted = o.coexisted or target_seen
                self._blend(o, m, None)
                others.append(o)
            else:
                o.misses += 1
                if o.misses <= self.others_max_misses:
                    others.append(o)
        # Нові інші об'єкти: лише поки ціль видно (інакше новий «інший» може бути самою ціллю).
        if target_seen:
            for mi in sorted((i for i in range(len(rest)) if i not in used), key=lambda i: rest[i].rank):
                if len(others) >= self.max_candidates:
                    break
                m = rest[mi]
                kf = _CVKalman(m.phi, t, self.meas_sigma_deg, self.accel_q, self.init_vel_sigma)
                others.append(_Track(kf=kf, size=m.size, wh=m.wh.copy(), hist=None, label=m.det.label,
                                     det=m.det, rank=m.rank, t_last=t, coexisted=True))
        self._others = others

    def _locked(self, meas, frame, t):
        tr = self.track
        found = self._candidates(meas, frame, t, lost=False)
        if found:
            best = found[0]
            m = best.meas
            tr.misses = 0
            tr.det, tr.rank, tr.t_last = m.det, m.rank, t
            if np.any(m.wh > tr.wh * self.merge_ratio):
                # Рамка помітно ширша або вища за модель -- ціль злилася з сусідом (перетин;
                # при вертикальному чи горизонтальному злитті росте лише один вимір).
                # Центр злитої плями зміщений до сусіда: фільтр не оновлюємо, ведемо
                # за прогнозом, доки об'єкти не розійдуться. Камера йде за плямою.
                if tr.merged_since is None:
                    tr.merged_since = t
                if t - tr.merged_since <= self.merge_max_s:
                    self.stats["merged_frames"] += 1
                    return replace(m.det, track_id=self.track_id)
                # Задовго для перетину -- ціль справді збільшилась (наблизилась).
                tr.size, tr.wh = m.size, m.wh.copy()
            tr.merged_since = None
            tr.kf.update(m.phi, t)
            tr.hits += 1
            # Вигляд і розмір оновлюємо лише при однозначному зіставленні:
            # під час перетину (злиті рамки, сусід у стробі) модель не псуємо.
            if len(found) == 1 and best.cost <= self.update_cost:
                self._blend(tr, m, frame)
            return replace(m.det, track_id=self.track_id)
        tr.misses += 1
        if tr.misses >= self.lost_frames:
            self.state = LOST
            self._pending = None
            self._timed_out = False
            self.stats["lost"] += 1
            p, q = tr.kf.phi
            self._event("track_lost", f"id={self.track_id} frames={tr.misses} phi_p={p:.2f} phi_t={q:.2f}")
        return None

    def _lost(self, meas, frame, t):
        tr = self.track
        lost_s = t - tr.t_last
        if lost_s > self.timeout_s and not self._timed_out:
            self._timed_out = True
            if self.after_timeout == "reacquire":
                self.stats["released"] += 1
                self._event("track_released", f"id={self.track_id} lost_s={lost_s:.2f} "
                                              "причина=тайм-аут політика=reacquire")
                self._clear()
                return self._search(meas, frame, t)
            self._event("track_lost", f"id={self.track_id} lost_s={lost_s:.2f} тайм-аут: "
                                      "шукаю лише цю ціль за виглядом (after_timeout=keep)")
        found = self._candidates(meas, frame, t, lost=True)
        if not found:
            self._pending = None
            return None
        best = found[0]
        m = best.meas
        if not best.in_maha:
            # Поза стробом Махаланобіса -- вимагаємо кілька узгоджених кадрів поспіль.
            if self._pending is not None:
                phi0, t0, n = self._pending
                dp, dt_ = (m.phi - phi0) / _axis_scale(m.phi[1])
                ok = math.hypot(dp, dt_) <= self.gate_min_deg + self.reid_speed_deg_s * (t - t0)
                self._pending = (m.phi, t, n + 1 if ok else 1)
            else:
                self._pending = (m.phi, t, 1)
            if self._pending[2] < self.reid_confirm_frames:
                return None
        tr.kf.update(m.phi, t, damp_tau=self.vel_tau_s)
        tr.merged_since = None
        tr.hits += 1
        tr.misses = 0
        tr.det, tr.rank, tr.t_last = m.det, m.rank, t
        self.state = LOCKED
        self._pending = None
        self._timed_out = False
        self.stats["reidentified"] += 1
        self._event("track_reidentified", f"id={self.track_id} lost_s={lost_s:.2f} dist_deg={best.dist:.2f} "
                                          f"app={best.c_app:.3f} size_ratio={best.ratio:.2f} "
                                          f"gate={'maha' if best.in_maha else 'wide'}")
        return replace(m.det, track_id=self.track_id)

    def _check_rejected(self, detections, meas, chosen, t):
        """switch_rejected: primary обрав би інший об'єкт, ніж наша ціль (або ціль не знайдено)."""
        if self.track is None or not detections:
            self._rejecting = False
            return
        prim = pick_primary(detections)
        if chosen is not None and (prim.x, prim.y, prim.w, prim.h) == (chosen.x, chosen.y, chosen.w, chosen.h):
            self._rejecting = False
            return
        self.stats["rejected_frames"] += 1
        if self._rejecting:
            return
        self._rejecting = True
        m = next(mm for mm in meas if mm.det is prim)
        p, q = self.track.kf.phi
        dist = math.hypot((m.phi[0] - p) / _axis_scale(q)[0], m.phi[1] - q)
        self._event("switch_rejected", f"id={self.track_id} state={self.state} primary_u={prim.center[0]:.0f} "
                                       f"primary_v={prim.center[1]:.0f} dist_deg={dist:.1f} n_det={len(detections)}")
