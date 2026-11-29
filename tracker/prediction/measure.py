"""Вимірювальний фронтенд для людини й обличчя: рамка детектора -> кут цілі та його дисперсія.

Методи компенсації затримки (pred_img/pred_ang × EMA/α-β/Калман, TA-IMM-FF) розраховані на
точкову ціль: вимірювання -- центр рамки, шум -- сталий. Для дрона це так, а для людини й
обличчя з близької відстані -- ні (живі прогони, docs/BOX_PREDICTOR.md, docs/REAL_CAMERA.md):
  * рамку обрізає край кадру -- центр рамки є серединою ВИДИМОЇ частини і їде разом з камерою;
  * рамка «дихає» на 5–15 % свого розміру -- що більша ціль, то більший шум центру;
  * поки камера повертається, неточна прив'язка кадру до кута камери (затримка камери,
    експозиція) дає похибку кута σ_τ·θ̇;
  * людина, що стоїть, -- не нерухома точка: тремтіння рамки фільтр бере за рух.
Без урахування цього фільтр зі швидкістю бачить у шумі рамки швидкість 20–65 °/с, і
компенсація затримки розгойдує камеру (на відтворенні живих прогонів Калман -- 2000 °/хв).

Тут розділено ВИМІРЮВАННЯ (цей модуль) і ПРОГНОЗ (фільтри й TA-IMM-FF): метод компенсації
затримки отримує не сирий центр рамки, а
  phi -- кут точки наведення в абсолютних кутах (по осі може бути None -- обидва краї
         обрізані, ціль більша за кадр, інформації про положення немає);
  var -- додаткову дисперсію вимірювання по осях, °²: (r0 + r_rel·розмір)² --
         «дихання» рамки, плюс похибка відтворення центру за одним краєм і відомим
         розміром, плюс (σ_τ·θ̇)²;
і, за бажанням, утримання (HoldStage) на виході: камера стоїть, поки людина, що стоїть,
у межах частини своєї рамки. Так ті самі методи компенсації затримки працюють і на дроні
(фронтенд вимкнено -- поведінка як раніше), і на людині, і на обличчі; порівняння
режимів (reactive / pred_img / pred_ang / taimm) на людях відрізняються лише прогнозом.

Обробка рамки -- та сама, що в предикторі box (tracker/prediction/box.py), але без
власної моделі руху: розмір цілі ведеться окремо (EMA у log по кадрах, де обидва краї
видно), а точка наведення по осі з одним обрізаним краєм -- видимий край ∓ розмір.
"""

import math
from dataclasses import dataclass, replace
from typing import Optional, Tuple

from .. import config
from ..geometry import absolute_angles, pan_scale

PAN, TILT = 0, 1
PEOPLE_LABELS = ("person", "face")


def is_people(detection) -> bool:
    return detection is not None and detection.label in PEOPLE_LABELS


@dataclass
class AimMeasurement:
    """Вимірювання точки наведення в абсолютних кутах серво."""

    phi: Tuple[Optional[float], Optional[float]]  # кут по осях; None -- по осі інформації немає
    var: Tuple[float, float]  # додаткова дисперсія вимірювання, °²
    size: Tuple[float, float]  # оцінений піврозмір цілі по осях, °
    clip: Tuple[bool, bool, bool, bool]  # pan lo/hi, tilt lo/hi обрізані краєм кадру
    people: bool  # фронтенд для людини/обличчя (False -- точкова ціль, як раніше)

    @property
    def complete(self):
        return self.phi[0] is not None and self.phi[1] is not None


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class TargetMeasure:
    """Рамка -> AimMeasurement. Один екземпляр на предиктор (пам'ятає розмір цілі).

    mode       -- "auto": фронтенд для label person/face, для решти -- центр рамки без
                  додаткового шуму (як раніше); "on" -- для всіх; "off" -- для жодних;
    aim_frac   -- точка наведення по вертикалі, частка висоти від верху (None: 0.3 для
                  person, 0.5 для face та інших -- BOX_AIM_FRAC_PERSON / BOX_AIM_FRAC);
    sigma_tau  -- невизначеність моменту зйомки, с (None -- BOX_SIGMA_TAU_S; 0 -- не додавати,
                  якщо предиктор враховує її сам, як TA-IMM-FF).
    Решта -- як у предиктора box (BOX_*).
    """

    def __init__(self, mode="auto", clip_margin=None, aim_frac=None, aim_max_fov=None, r0=None,
                 r_rel=None, sigma_tau=None, size_alpha=0.2, size_memory_s=None):
        if mode not in ("auto", "on", "off"):
            raise ValueError("people має бути auto | on | off")
        self.mode = mode
        self.clip_margin = config.BOX_CLIP_MARGIN if clip_margin is None else float(clip_margin)
        self.aim_frac = None if aim_frac is None else float(aim_frac)
        self.aim_max_fov = config.BOX_AIM_MAX_FOV if aim_max_fov is None else float(aim_max_fov)
        self.r0 = config.BOX_R0_DEG if r0 is None else float(r0)
        self.r_rel = config.BOX_R_REL if r_rel is None else float(r_rel)
        self.sigma_tau = config.BOX_SIGMA_TAU_S if sigma_tau is None else float(sigma_tau)
        self.size_alpha = float(size_alpha)
        self.size_memory_s = config.BOX_SIZE_MEMORY_S if size_memory_s is None else float(size_memory_s)
        self._size = [None, None]  # (піврозмір, °; момент) з кадрів, де видно обидва краї

    def reset(self):
        """Новий трек: розмір пам'ятається (size_memory_s) -- людина та сама."""

    def active(self, detection):
        if self.mode == "off" or detection is None:
            return False
        return self.mode == "on" or is_people(detection)

    def aim_frac_for(self, detection):
        if self.aim_frac is not None:
            return self.aim_frac
        return config.BOX_AIM_FRAC_PERSON if detection.label == "person" else config.BOX_AIM_FRAC

    def measure(self, detection, theta, frame_size, t, theta_rate=(0.0, 0.0)) -> AimMeasurement:
        """Detection, кут камери на момент зйомки θ, розмір кадру, момент t -> AimMeasurement."""
        w, h = frame_size
        if not self.active(detection):
            u, v = detection.center
            phi = absolute_angles(u, v, theta, frame_size)
            return AimMeasurement((phi[0], phi[1]), (0.0, 0.0), (0.0, 0.0), (False,) * 4, False)

        mx, my = self.clip_margin * w, self.clip_margin * h
        x1, x2, y1, y2 = detection.x, detection.x + detection.w, detection.y, detection.y + detection.h
        cx, cy = w / 2, h / 2
        sign_t = 1.0 if config.TILT_DIR > 0 else -1.0
        half_vfov = (h / 2) * config.DEG_PER_PX_Y
        kp = abs(pan_scale(theta[1]))
        phis, vars_, sizes, clips = [None, None], [0.0, 0.0], [0.0, 0.0], []
        for axis, (a, b, ca, cb) in ((PAN, (x1, x2, x1 <= mx, x2 >= w - mx)),
                                     (TILT, (y1, y2, y1 <= my, y2 >= h - my))):
            pa = absolute_angles(a if axis == PAN else cx, cy if axis == PAN else a, theta, frame_size)[axis]
            pb = absolute_angles(b if axis == PAN else cx, cy if axis == PAN else b, theta, frame_size)[axis]
            # Для tilt «верх» рамки -- y1 (pa); для pan порядок не важливий.
            lo, hi, clo, chi = (pa, pb, ca, cb) if pa <= pb else (pb, pa, cb, ca)
            clips += [clo, chi]
            s_vis = (hi - lo) / 2
            mem = self._size[axis]
            fresh = mem is not None and t - mem[1] <= self.size_memory_s
            if not clo and not chi:
                s = s_vis
                s_mem = s_vis if not fresh else math.exp(
                    (1 - self.size_alpha) * math.log(max(mem[0], 1e-3)) + self.size_alpha * math.log(max(s_vis, 1e-3)))
                self._size[axis] = (s_mem, t)
                var_s = 0.0
            else:
                s = max(s_vis, mem[0]) if fresh else s_vis
                var_s = (0.3 * s) ** 2 if fresh else (0.5 * s) ** 2
            sizes[axis] = s
            sig_edge = self.r0 * (kp if axis == PAN else 1.0) + self.r_rel * 2 * s
            if clo and chi:
                continue  # ціль більша за кадр по цій осі -- положення не видно
            if clo:
                c, var = hi - s, sig_edge ** 2 + var_s
            elif chi:
                c, var = lo + s, sig_edge ** 2 + var_s
            else:
                c, var = (lo + hi) / 2, sig_edge ** 2 / 2
            if axis == TILT:
                # Точка наведення -- aim_frac висоти від верху (груди людини, центр обличчя).
                f = self.aim_frac_for(detection)
                lim = self.aim_max_fov * half_vfov
                c += _clamp(sign_t * (2 * f - 1) * s, -lim, lim)
            var += (self.sigma_tau * theta_rate[axis]) ** 2
            phis[axis], vars_[axis] = c, var
        return AimMeasurement((phis[0], phis[1]), (vars_[0], vars_[1]), (sizes[0], sizes[1]),
                              tuple(clips), True)


class HoldStage:
    """Утримання з гістерезисом на виході предиктора (для людини, що стоїть).

    По кожній осі: вісь стоїть, поки |точка наведення − задана позиція| ≤ e_out =
    clamp(hold_frac·піврозмір, hold_min_deg, hold_max_fov·пів кута огляду); рушає, коли
    вийде за e_out або ціль справді рухається (|ω| > release_omega); рух -- до
    settle_frac·e_out. Ті самі параметри, що в предикторі box (BOX_HOLD_*).
    apply() повертає (точка наведення по осях, які осі рухаються).
    """

    def __init__(self, enabled=None, hold_frac=None, hold_min_deg=None, hold_max_fov=None,
                 settle_frac=None, release_omega=None):
        self.enabled = config.BOX_HOLD if enabled is None else _flag(enabled)
        self.hold_frac = config.BOX_HOLD_FRAC if hold_frac is None else float(hold_frac)
        self.hold_min_deg = config.BOX_HOLD_MIN_DEG if hold_min_deg is None else float(hold_min_deg)
        self.hold_max_fov = config.BOX_HOLD_MAX_FOV if hold_max_fov is None else float(hold_max_fov)
        self.settle_frac = config.BOX_SETTLE_FRAC if settle_frac is None else float(settle_frac)
        self.release_omega = config.BOX_RELEASE_OMEGA if release_omega is None else float(release_omega)
        self.moving = [False, False]

    def reset(self):
        self.moving = [False, False]

    def apply(self, phi, theta, ref, size, omega, frame_size):
        """phi -- точка наведення, theta -- кут камери кадру, ref -- задана позиція (cmd або θ),
        size -- піврозмір цілі, omega -- оцінка швидкості цілі (або None) по осях.
        Повертає (вихід по осях: phi або θ -- «стій», рухомі осі)."""
        if not self.enabled:
            self.moving = [True, True]
            return tuple(phi), (True, True)
        w, h = frame_size
        half = ((w / 2) * config.DEG_PER_PX_X * abs(pan_scale(theta[1])), (h / 2) * config.DEG_PER_PX_Y)
        out = []
        for axis in (PAN, TILT):
            e_out = _clamp(self.hold_frac * size[axis], self.hold_min_deg, self.hold_max_fov * half[axis])
            err = phi[axis] - ref[axis]
            fast = omega is not None and abs(omega[axis]) > self.release_omega
            if self.moving[axis]:
                if abs(err) < self.settle_frac * e_out and not fast:
                    self.moving[axis] = False
            elif abs(err) > e_out or (fast and abs(err) > self.settle_frac * e_out):
                self.moving[axis] = True
            out.append(phi[axis] if self.moving[axis] else theta[axis])
        return tuple(out), tuple(self.moving)


    def apply_target(self, target, theta, ref, size, omega, frame_size):
        """Утримання для готового Target (пікселі цього кадру відносно theta): вісь, що стоїть,
        отримує центр кадру (регулятор її не рухає) і без прямого зв'язку за швидкістю."""
        if target is None or not self.enabled:
            return target
        phi = absolute_angles(target.x, target.y, theta, frame_size)
        _, moving = self.apply(phi, theta, ref, size, omega, frame_size)
        if all(moving):
            return target
        w, h = frame_size
        return replace(target,
                       x=target.x if moving[0] else w / 2, y=target.y if moving[1] else h / 2,
                       vx=target.vx if moving[0] else 0.0, vy=target.vy if moving[1] else 0.0,
                       omega_p=target.omega_p if moving[0] else None,
                       omega_t=target.omega_t if moving[1] else None)


def _flag(v):
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)
