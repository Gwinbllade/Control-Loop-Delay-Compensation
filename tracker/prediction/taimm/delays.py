"""Онлайн-оцінювання складових затримки контуру за даними, які вже є в конвеєрі.

* ThetaBuffer -- рівномірно передискретизована (5 мс) і згладжена історія
  виміряних кутів серво θ(t) з FrameContext.theta_at (driver.angles_at).
* CameraDelayEstimator -- затримка камери τ_cam (на скільки кадр знято
  раніше за t_cap) за принципом «самоузгодження стабілізованого кута».
* ActuatorLagEstimator -- ефективне запізнення приводу L (команда регулятора ->
  виміряний кут вала): передача, очікування SEND_INTERVAL_S, крок Arduino,
  інерція серво.

Принцип оцінки τ_cam. Ціль на кадрі видно під кутом α відносно оптичної
осі, яку камера мала в момент зйомки t_cap − τ_cam. Абсолютний кут цілі,
обчислений з пробною затримкою d,

    φ_d(t) = θ(t_cap − d) + α = φ(t_cap − τ_cam) + [θ(t_cap − d) − θ(t_cap − τ_cam)],

містить залишок власного руху камери, що зникає лише при d = τ_cam. Рух
серво (крок 1° Arduino, округлення команд, ривки регулятора) має значно
ширший спектр, ніж рух цілі, тому найгладша послідовність φ_d (мінімум
середнього квадрата другої похідної) відповідає d ≈ τ_cam. Це аналог
онлайн-часової калібровки камера–IMU (Li, Mourikis, 2014), але без моделі
сцени: критерій рахується по сітці d і накопичується з забуванням.

Принцип оцінки L. Для рухомого серво мінімізується дисперсія залишку
θ(t) − u(t − L), де u -- кусково-стала команда регулятора (ZOH); віднімання
середнього прибирає статичну різницю калібрування.
"""

import math

import numpy as np

from ... import config


def _pan_scale_vec(tilt):
    """Векторний варіант geometry.pan_scale (масив tilt, °)."""
    c = np.cos(np.radians(np.asarray(tilt, float) - config.TILT_LEVEL_DEG))
    small = np.abs(c) < config.PAN_TILT_COS_MIN
    c = np.where(small, np.copysign(config.PAN_TILT_COS_MIN, c), c)
    return 1.0 / c


def _parabolic_argmin(grid, j):
    """Мінімум J на сітці з параболічним уточненням між сусідніми вузлами."""
    i = int(np.argmin(j))
    if 0 < i < len(grid) - 1:
        a, b, c = j[i - 1], j[i], j[i + 1]
        den = a - 2 * b + c
        if den > 0:
            shift = 0.5 * (a - c) / den
            return grid[i] + max(-1.0, min(1.0, shift)) * (grid[1] - grid[0])
    return grid[i]


class ThetaBuffer:
    """Історія θ(t) на рівномірній сітці step с, згладжена ковзним середнім (smooth_n вузлів).

    Нові вузли додаються лише до now − settle_s: angles_at після останнього
    вимірювання повертає крайнє значення, а його не можна приймати за рух.
    Згладження перераховується лише для хвоста (нові вузли + півширина вікна).
    """

    def __init__(self, step=0.005, settle_s=0.02, keep_s=3.0, smooth_n=5):
        self.step = step
        self.settle = settle_s
        self.keep_n = int(keep_s / step)
        self.smooth_n = smooth_n
        self.reset()

    def reset(self):
        self.t, self.p, self.q = [], [], []  # сирі вузли
        self.sp, self.sq = [], []  # згладжені
        self._arr = None

    def update(self, theta_at, now):
        """Дочитує вузли з драйвера. theta_at(t) -> (pan, tilt) | None."""
        t_next = self.t[-1] + self.step if self.t else now - 1.0
        if self.t and t_next < now - 1.0:  # довга перерва -- починаємо заново
            self.reset()
            t_next = now - 1.0
        n_old = len(self.t)
        while t_next <= now - self.settle:
            val = theta_at(t_next)
            if val is None:
                break
            self.t.append(t_next)
            self.p.append(float(val[0]))
            self.q.append(float(val[1]))
            t_next += self.step
        if len(self.t) == n_old:
            return False
        self._resmooth(max(0, n_old - self.smooth_n // 2))
        if len(self.t) > self.keep_n + 200:
            cut = len(self.t) - self.keep_n
            for lst in (self.t, self.p, self.q, self.sp, self.sq):
                del lst[:cut]
        self._arr = None
        return True

    def _resmooth(self, i0):
        """Згладжені значення для вузлів i0.. (на краях -- вікно, обрізане до наявних вузлів)."""
        half = self.smooth_n // 2
        n = len(self.t)
        del self.sp[i0:]
        del self.sq[i0:]
        for i in range(i0, n):
            lo, hi = max(0, i - half), min(n, i + half + 1)
            k = hi - lo
            self.sp.append(sum(self.p[lo:hi]) / k)
            self.sq.append(sum(self.q[lo:hi]) / k)

    @property
    def ready(self):
        return len(self.t) >= 2 * self.smooth_n

    @property
    def t_first(self):
        return self.t[0] if self.t else math.inf

    @property
    def t_last(self):
        return self.t[-1] if self.t else -math.inf

    def _arrays(self):
        if self._arr is None:
            self._arr = (np.asarray(self.t), np.asarray(self.sp), np.asarray(self.sq))
        return self._arr

    def at(self, times):
        """Згладжені (pan, tilt) у моменти times (масив). Після останнього вузла --
        лінійна екстраполяція не далі ніж на 50 мс."""
        t, p, q = self._arrays()
        times = np.asarray(times, float)
        out_p = np.interp(times, t, p)
        out_t = np.interp(times, t, q)
        late = times > t[-1]
        if late.any() and len(t) >= 3:
            dt = t[-1] - t[-3]
            vp, vt = (p[-1] - p[-3]) / dt, (q[-1] - q[-3]) / dt
            ahead = np.minimum(times[late] - t[-1], 0.05)
            out_p[late] = p[-1] + vp * ahead
            out_t[late] = q[-1] + vt * ahead
        return out_p, out_t


class CameraDelayEstimator:
    """Оцінка τ_cam мінімізацією «шорсткості» абсолютного кута φ_d по сітці d."""

    def __init__(self, prior, d_min=0.0, d_max=0.25, d_step=0.005, memory_s=8.0, min_frames=60,
                 min_contrast=0.08, gain=0.05, accel_scale=500.0, spread_gain=0.05):
        self.grid = np.arange(d_min, d_max + 1e-9, d_step)
        self.value = float(prior)
        self.prior = float(prior)
        self.memory = memory_s
        self.min_frames = min_frames
        self.min_contrast = min_contrast
        self.gain = gain
        self.accel_scale = accel_scale  # °/с²: кадри з більшим «власним» прискоренням цілі мають меншу вагу
        self.J = np.zeros_like(self.grid)
        self.n_eff = 0.0
        self.contrast = 0.0
        # Збіжність оцінки 0..1: росте, поки argmin J узгоджується з поточною оцінкою
        # (±15 мс), спадає, коли розходиться (> 30 мс). Предиктор за нею знижує σ_τ.
        self.confidence = 0.0
        # Розкид: СКВ відставання оцінки від argmin J (EWMA квадрата), с. Мала, поки затримка стала
        # (шум argmin), росте, коли затримка дрейфує або стрибнула, -- предиктор розширює інтервал
        # прив'язки вимірювання (TaimmPredictor._align_var).
        self.spread_gain = spread_gain
        self._spread2 = 0.0
        self._hist = []  # останні (t_cap, phi_p[d], phi_t[d])
        self._last_t = None

    def phi_grid(self, t_cap, u, v, frame_size, buf):
        """φ_d для всіх d сітки: (φ_p[d], φ_t[d])."""
        w, h = frame_size
        th_p, th_t = buf.at(t_cap - self.grid)
        alpha = config.PAN_DIR * (u - w / 2) * config.DEG_PER_PX_X * _pan_scale_vec(th_t)
        beta = config.TILT_DIR * (v - h / 2) * config.DEG_PER_PX_Y
        return th_p + alpha, th_t + beta

    def add(self, t_cap, u, v, frame_size, buf, frame_period):
        """Новий кадр з детекцією. None замість u -- пропуск (ланцюжок кадрів рветься)."""
        if u is None or not buf.ready or t_cap - self.grid[-1] - 0.02 < buf.t_first:
            self._hist = []
            return
        phi_p, phi_t = self.phi_grid(t_cap, u, v, frame_size, buf)
        self._hist.append((t_cap, phi_p, phi_t))
        if len(self._hist) > 3:
            self._hist.pop(0)
        if len(self._hist) < 3:
            return
        (t1, p1, q1), (t2, p2, q2), (t3, p3, q3) = self._hist
        if t3 - t1 > 3.0 * frame_period or t3 <= t2 or t2 <= t1:
            return
        # Друга розділена різниця -- оцінка кутового прискорення φ̈_d, °/с².
        acc_p = 2.0 * ((p3 - p2) / (t3 - t2) - (p2 - p1) / (t2 - t1)) / (t3 - t1)
        acc_t = 2.0 * ((q3 - q2) / (t3 - t2) - (q2 - q1) / (t2 - t1)) / (t3 - t1)
        rough = acc_p ** 2 + acc_t ** 2
        # Вага кадру: якщо навіть найкраще d дає велике прискорення -- це маневр
        # цілі або збій детекції, спільний для всіх d; такий кадр лише шумить.
        weight = 1.0 / (1.0 + rough.min() / self.accel_scale ** 2)
        lam = 1.0 if self._last_t is None else math.exp(-(t3 - self._last_t) / self.memory)
        self._last_t = t3
        self.J = lam * self.J + weight * rough
        self.n_eff = lam * self.n_eff + weight
        if self.n_eff >= self.min_frames:
            jmin = self.J.min()
            self.contrast = (np.median(self.J) - jmin) / max(jmin, 1e-9)
            if self.contrast >= self.min_contrast:
                target = _parabolic_argmin(self.grid, self.J)
                gap = abs(target - self.value)
                if gap < 0.015:
                    self.confidence = min(1.0, self.confidence + 0.02)
                elif gap > 0.03:
                    self.confidence = max(0.0, self.confidence - 0.05)
                self._spread2 += self.spread_gain * (gap * gap - self._spread2)
                self.value += self.gain * (target - self.value)

    @property
    def spread(self):
        """СКВ відставання τ̂ від мінімуму критерію, с (0, поки оцінка не почала оновлюватись)."""
        return math.sqrt(self._spread2)

    def reset_chain(self):
        self._hist = []


class ActuatorLagEstimator:
    """Оцінка ефективного запізнення приводу L: min_L Var[θ(t) − u(t − L)] під час руху."""

    def __init__(self, prior, l_min=0.0, l_max=0.3, l_step=0.01, memory_s=10.0, min_samples=200,
                 motion_deg=1.0, gain=0.05):
        self.grid = np.arange(l_min, l_max + 1e-9, l_step)
        self.value = float(prior)
        self.memory = memory_s
        self.min_samples = min_samples
        self.motion = motion_deg
        self.gain = gain
        self.s1 = np.zeros((2, len(self.grid)))
        self.s2 = np.zeros((2, len(self.grid)))
        self.n = np.zeros(2)
        self._cmd_t = []
        self._cmd = []
        self._t_eval = None

    def add_command(self, t, cmd):
        """Команда регулятора cmd = (pan, tilt), розрахована в момент t."""
        if self._cmd_t and t <= self._cmd_t[-1]:
            return
        self._cmd_t.append(t)
        self._cmd.append((float(cmd[0]), float(cmd[1])))
        if len(self._cmd_t) > 200:
            del self._cmd_t[:-200]
            del self._cmd[:-200]

    def update(self, buf):
        """Оцінює нові моменти з буфера θ (крок 10 мс), для яких уже відома команда."""
        if not buf.ready or len(self._cmd_t) < 10:
            return
        t_lo = self._cmd_t[0] + self.grid[-1] + 0.3
        t_hi = min(buf.t_last - 0.0125, self._cmd_t[-1])
        start = self._t_eval + 0.01 if self._t_eval is not None else max(t_lo, t_hi - 0.5)
        start = max(start, t_lo)
        if start > t_hi:
            return
        times = np.arange(start, t_hi + 1e-9, 0.01)
        if len(times) == 0:
            return
        self._t_eval = times[-1]
        th = np.stack(buf.at(times), axis=1)  # (m, 2)
        ct = np.asarray(self._cmd_t)
        cmd = np.asarray(self._cmd)  # (N, 2)
        last = len(ct) - 1
        idx = np.clip(np.searchsorted(ct, times[:, None] - self.grid[None, :], side="right") - 1, 0, last)
        idx_now = np.clip(np.searchsorted(ct, times, side="right") - 1, 0, last)
        idx_back = np.clip(np.searchsorted(ct, times - 0.3, side="right") - 1, 0, last)
        m = len(times)
        decay = math.exp(-0.01 / self.memory)
        w_time = decay ** np.arange(m - 1, -1, -1)  # новіші відліки -- більша вага
        for axis in range(2):
            moving = np.abs(cmd[idx_now, axis] - cmd[idx_back, axis]) >= self.motion  # серво стоїть -- запізнення не видно
            w = w_time * moving
            r = th[:, axis][:, None] - cmd[idx, axis]  # (m, L)
            self.s1[axis] = self.s1[axis] * decay ** m + w @ r
            self.s2[axis] = self.s2[axis] * decay ** m + w @ (r * r)
            self.n[axis] = self.n[axis] * decay ** m + w.sum()
        if self.n.sum() >= self.min_samples:
            var = np.zeros(len(self.grid))
            for axis in range(2):
                if self.n[axis] > 20:
                    mean = self.s1[axis] / self.n[axis]
                    var += (self.s2[axis] / self.n[axis] - mean * mean) * self.n[axis]
            if var.any():
                target = _parabolic_argmin(self.grid, var)
                self.value += self.gain * (target - self.value)

    @property
    def samples(self):
        return float(self.n.sum())
