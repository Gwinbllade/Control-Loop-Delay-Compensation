"""TA-IMM-FF: часоузгоджений IMM-предиктор із самокалібруванням затримок і прямим зв'язком за швидкістю.

Ідея (докладно -- docs/LATENCY_COMPENSATION.md, розділ 4):

1. Абсолютний кут цілі. φ = θ(t_cap − τ̂_cam) + (α, β): кут камери в момент
   зйомки плюс зміщення цілі в кадрі. φ не залежить від повороту самої
   камери, тому оцінка швидкості цілі не «бачить» власного руху установки.
2. Часова прив'язка вимірювання (переприв'язка в часі). φ належить моменту
   t_s = t_cap − τ̂_cam, а не t_cap: фільтр живе в шкалі часу подій, крок між
   вимірюваннями -- нерівний, дискретизація -- точна (Ван Лоан).
3. Самокалібрування затримок. τ̂_cam -- з умови гладкості φ (delays.CameraDelayEstimator),
   L̂ -- запізнення приводу «команда -> виміряний кут» (delays.ActuatorLagEstimator).
4. Адаптивний горизонт. Прогноз будується на момент, коли команда,
   розрахована зараз (t_now), буде відпрацьована приводом: t* = t_now + L̂
   (без прямого зв'язку -- ще + 1/K регулятора). Сумарна екстраполяція
   H = t* − t_s = τ̂_cam + τ_обробки + L̂ рахується на кожному кадрі.
5. IMM (CV + Singer) -- адаптація до маневру: на прямолінійних ділянках
   переважає CV (мала дисперсія прогнозу), на розворотах -- модель Зінгера.
6. Прямий зв'язок (feedforward) за кутовою швидкістю цілі ω̂(t*): регулятор
   додає її до швидкості повороту (Target.omega_p/t, ff_gain), тож стале
   запізнення пропорційного регулятора ω/K зникає, і горизонт не мусить
   його покривати.
7. Ведення наосліп: без детекції фільтр лише прогнозує, камера рухається
   за прогнозом не довше coast_s і не далі lead-межі від місця, де ціль бачили
   востаннє (coast_clamp); далі -- скидання.

Ціль повертається в пікселях ЦЬОГО кадру відносно ctx.theta: регулятор,
додавши до виміряного кута зміщення в кадрі, отримує саме прогноз φ*.
Для логування: omega = ω̂(t*), phi_pred = φ̂(t_cap + ctx.horizon_s), diag -- діагностика.
"""

import numpy as np

from ... import clock, config
from ...geometry import pan_scale, pixel_to_angles
from ...models import Target
from ..base import PREDICTORS, Predictor
from ..measure import HoldStage, TargetMeasure
from .delays import ActuatorLagEstimator, CameraDelayEstimator, ThetaBuffer
from .imm import AxisImm
from .kinematics import cv_model, singer_model

ALIGN_MODES = ("online", "fixed", "none")


@PREDICTORS.register(
    "taimm", mode="pred_ang", filter="taimm",
    title="TA-IMM-FF: часоузгоджений IMM + прямий зв'язок",
    tip="Прогноз в абсолютних кутах φ = θ + (α, β): вимірювання прив'язане до моменту зйомки, "
        "затримки камери й приводу оцінюються онлайн, горизонт адаптивний, IMM (CV + Зінгер) для "
        "маневрів, прямий зв'язок за швидкістю цілі в регулятор, ведення наосліп при пропусках.")
class TaimmPredictor(Predictor):
    """Предиктор TA-IMM-FF (параметри за замовчуванням -- група TAIMM_* у config.py).

    ff        -- прямий зв'язок за швидкістю цілі (Target.omega_*, ff_gain);
    ff_gain   -- коефіцієнт прямого зв'язку (1 -- повна компенсація запізнення ω/K);
    align     -- "online" (τ_cam оцінюється), "fixed" (τ_cam = cam_delay),
                 "none" (вимірювання вважається належним t_cap, θ = ctx.theta);
    horizon   -- None: адаптивний горизонт t* = t_now + L̂ (+1/K без ff);
                 число: фіксований горизонт від t_cap, с;
    lag       -- "online" (L оцінюється) або "fixed" (L = act_lag);
    imm       -- True: CV + Singer; False: лише CV (звичайний фільтр Калмана);
    coast_s   -- скільки секунд вести ціль наосліп після останньої детекції;
    q_cv      -- інтенсивність шуму прискорення моделі CV, °²/с³;
    sigma_m, tau_m -- СКВ (°/с²) і стала часу (с) маневру моделі Зінгера;
    r         -- дисперсія вимірювання кута, °²;
    cam_delay, act_lag -- апріорні τ_cam і L, с (None -- з config);
    gate_deg  -- нев'язка, після якої трек перезапускається (нова ціль), °;
    max_omega -- обмеження оцінки кутової швидкості, °/с;
    sigma_tau -- СКВ похибки часової прив'язки вимірювання, с (R + (σ_τ·θ̇)²);
    sigma_tau0 -- те саме до збіжності онлайн-оцінки τ_cam (align=online), с;
    lead_fov  -- найбільше випередження прогнозу відносно поточної оцінки, частка половини кута огляду;
    coast_clamp -- під час ведення наосліп прогноз не далі lead-межі від останнього виміряного φ,
                 прямого зв'язку по обмеженій осі немає (зриви на розворотах C1, 02.12.2026);
    cam_min_frames -- зважених кадрів до першого оновлення онлайн-оцінки τ_cam (TAIMM_CAM_MIN_FRAMES);
    align_interval -- інтервальна прив'язка: R += (½ розмаху θ на t_cap − τ̂ ± δ)², δ = √(σ_τ² + розкид τ̂²)
                 (False -- R += (σ_τ·θ̇)², як до 03.12.2026; TAIMM_ALIGN_INTERVAL);
    cam_memory -- пам'ять критерію онлайн-оцінки τ_cam, с (TAIMM_CAM_MEMORY_S);
    spread_gain -- швидкість оновлення розкиду τ̂ (TAIMM_SPREAD_GAIN);
    reinit_max_sd -- швидкість нового трека -- лише по осі, де СКВ похибки прив'язки обох викидів
                 не більша, °; інакше 0 (TAIMM_REINIT_MAX_SD; None -- без перевірки, як 02.12.2026);
    q         -- синонім q_cv (--filter-q у main.py); r приходить з --filter-r;
    people    -- вимірювальний фронтенд для людини/обличчя (tracker/prediction/measure.py):
                 "auto" (label person/face), "on", "off"; точка наведення з урахуванням
                 обрізаних країв і розміру, шум рамки ∝ її розміру, вісь без інформації не
                 оновлюється, онлайн-оцінка τ_cam -- лише за необрізаними рамками;
    hold      -- утримання людини, що стоїть (measure.HoldStage; None -- BOX_HOLD);
    meas_r_rel -- шум краю рамки фронтенду, частка розміру (None -- BOX_R_REL).
    Для дрона (label None) фронтенд і утримання не діють.
    """

    event_listener = None

    def __init__(self, ff=config.TAIMM_FF, ff_gain=config.TAIMM_FF_GAIN, align=config.TAIMM_ALIGN,
                 horizon=None, lag=config.TAIMM_LAG, imm=config.TAIMM_IMM,
                 coast_s=config.TAIMM_COAST_S, q_cv=config.TAIMM_Q_CV, sigma_m=config.TAIMM_SIGMA_M,
                 tau_m=config.TAIMM_TAU_M, r=config.TAIMM_R, cam_delay=None, act_lag=None,
                 gate_deg=config.TAIMM_GATE_DEG, max_omega=config.TAIMM_MAX_OMEGA,
                 rate_cv_to_m=config.TAIMM_RATE_CV_TO_M, rate_m_to_cv=config.TAIMM_RATE_M_TO_CV,
                 sigma_tau=config.TAIMM_SIGMA_TAU_S,
                 sigma_tau0=config.TAIMM_SIGMA_TAU0_S, lead_fov=config.TAIMM_LEAD_FOV,
                 coast_clamp=config.TAIMM_COAST_CLAMP, cam_min_frames=config.TAIMM_CAM_MIN_FRAMES,
                 align_interval=config.TAIMM_ALIGN_INTERVAL, cam_memory=config.TAIMM_CAM_MEMORY_S,
                 spread_gain=config.TAIMM_SPREAD_GAIN, reinit_max_sd=config.TAIMM_REINIT_MAX_SD,
                 q=None, people="auto", hold=None, meas_r_rel=None):
        if q is not None:  # --filter-q з main.py
            q_cv = q
        if align is None:  # parse_params перетворює рядок «none» на None
            align = "none"
        if align not in ALIGN_MODES:
            raise ValueError(f"align має бути одним з {ALIGN_MODES}")
        self.ff = bool(ff)
        self.ff_gain = float(ff_gain)
        self.align = align
        self.horizon = None if horizon in (None, "", "none", "adaptive") else float(horizon)
        self.lag_mode = lag
        self.use_imm = bool(imm)
        self.coast_s = float(coast_s)
        self.r = float(r)
        self.gate = float(gate_deg)
        self.sigma_tau = float(sigma_tau)
        self.sigma_tau0 = float(sigma_tau0)
        self.lead_fov = float(lead_fov)
        self.coast_clamp = bool(coast_clamp)
        self.align_interval = bool(align_interval)
        self.reinit_max_sd = None if reinit_max_sd in (None, "", "none") else float(reinit_max_sd)
        self._align_sd = (0.0, 0.0)  # СКВ похибки прив'язки останнього вимірювання по осях, °
        self._phi_seen = None  # φ останнього вимірювання (межа ведення наосліп)
        self._t_seen = None  # момент, якому належить _phi_seen
        self._seen_v = (0.0, 0.0)  # швидкість, з якою рухається межа наосліп (лише після перезапуску трека)
        self._outliers = 0
        self._skipped = None  # (t_s, zs, align_sd) пропущеного викиду -- для швидкості нового трека
        self.max_omega = float(max_omega)
        self._params = dict(q_cv=q_cv, sigma_m=sigma_m, tau_m=tau_m,
                            rates=(rate_cv_to_m, rate_m_to_cv))
        self.cam_prior = config.CAMERA_DELAY_S if cam_delay is None else float(cam_delay)
        self.lag_prior = config.TAIMM_ACT_LAG_S if act_lag is None else float(act_lag)

        self.meas = TargetMeasure(people, sigma_tau=0.0, r_rel=meas_r_rel)  # σ_τ·θ̇ TA-IMM додає сам
        self.hold = HoldStage(hold)
        self._last_meas = None
        self._theta_meas = None  # кут камери, з яким пораховано останнє вимірювання
        self.buf = ThetaBuffer()
        self.cam_est = CameraDelayEstimator(self.cam_prior, min_frames=float(cam_min_frames),
                                            memory_s=float(cam_memory), spread_gain=float(spread_gain))
        self.lag_est = ActuatorLagEstimator(self.lag_prior)
        self._axes = None
        self._t_filt = None
        self._last_det = None
        self._t_upd_prev = None
        self._frame_period = 1.0 / 30
        self._last_t_cap = None
        self._last_report = None
        # Для логування і діагностики.
        self.omega = None
        self.phi_pred = None
        self.diag = {}
        self._new_axes()

    # ---- побудова фільтра ----
    def _new_axes(self):
        p = self._params
        models = [cv_model(p["q_cv"])]
        rates = [[0.0]]
        mu0 = [1.0]
        if self.use_imm:
            models.append(singer_model(p["sigma_m"], p["tau_m"]))
            rates = [[0.0, p["rates"][0]], [p["rates"][1], 0.0]]
            mu0 = [0.8, 0.2]
        r = self.r + (config_theta_var() if self.align == "none" else 0.0)
        # Моделі (лише кеш F, Q) спільні для обох осей; стан у кожної осі свій.
        self._axes = [AxisImm(models, rates, r, mu0), AxisImm(models, rates, r, mu0)]
        self._t_filt = None

    def reset(self):
        """Скидає трек (затримки, оцінені онлайн, зберігаються -- це властивість установки)."""
        self._new_axes()
        self.hold.reset()
        self._last_meas = None
        self._last_det = None
        self._phi_seen = None
        self._t_seen = None
        self._seen_v = (0.0, 0.0)
        self._outliers = 0
        self._skipped = None
        self.cam_est.reset_chain()
        self.omega = None
        self.phi_pred = None

    def _reinit_velocity(self, t_s, zs):
        """Швидкість нового трека (°/с) за пропущеним викидом і поточним вимірюванням.

        0 по осі, якщо виміру немає, інтервал не 1–3 кадри, швидкість > max_omega
        (тоді два викиди не узгоджені між собою -- напр. збій детекції, а за ним нова ціль)
        або хоч один з двох вимірів прив'язаний ненадійно (СКВ похибки прив'язки > reinit_max_sd):
        камера тоді рухалась ривками, а τ̂ відстає від справжньої затримки, і різниця двох вимірів --
        це рух самої камери, а не цілі (динамічна затримка, 03.12.2026: v0 до ±200 °/с розгойдували камеру).
        """
        v = [0.0, 0.0]
        if self._skipped is None:
            return v
        t1, z1s, sd1 = self._skipped
        dt = t_s - t1
        if not 0.5 * self._frame_period <= dt <= 3.5 * self._frame_period:
            return v
        for i, (z1, z2) in enumerate(zip(z1s, zs)):
            if z1 is None or z2 is None:
                continue
            if self.reinit_max_sd is not None and max(sd1[i], self._align_sd[i]) > self.reinit_max_sd:
                continue
            vi = (float(z2) - float(z1)) / dt
            if abs(vi) <= self.max_omega:
                v[i] = vi
        return v

    # ---- допоміжне ----
    @property
    def cam_delay(self):
        if self.align == "online":
            return self.cam_est.value
        if self.align == "fixed":
            return self.cam_prior
        return 0.0

    @property
    def sigma_tau_now(self):
        """Поточна СКВ похибки прив'язки: поки онлайн-оцінка τ_cam не збіглася, -- sigma_tau0."""
        if self.align != "online":
            return self.sigma_tau
        c = self.cam_est.confidence
        return self.sigma_tau0 + (self.sigma_tau - self.sigma_tau0) * c

    def _align_var(self, t_s, sig, n=9):
        """Дисперсія похибки прив'язки по осях, °²: (½ розмаху θ на [t_s − δ, t_s + δ])².

        δ = √(σ_τ² + розкид²) -- наскільки момент зйомки може відрізнятися від t_s: σ_τ -- залишкова
        похибка збіжної оцінки, розкид -- відставання τ̂ від мінімуму критерію (росте, коли затримка
        камери дрейфує чи стрибнула). Для рівномірного руху це (δ·θ̇)², як і раніше; ривок серво
        всередині інтервалу (кроки ~5° за 20 мс) робить вимірювання ненадійним і без великої θ̇ у t_s.
        """
        spread = self.cam_est.spread if self.align == "online" else 0.0
        delta = (sig * sig + spread * spread) ** 0.5
        th_p, th_t = self.buf.at(t_s + delta * np.linspace(-1.0, 1.0, n))
        return [(0.5 * float(np.ptp(th_p))) ** 2, (0.5 * float(np.ptp(th_t))) ** 2]

    @property
    def act_lag(self):
        return self.lag_est.value if self.lag_mode == "online" else self.lag_prior

    def _gain_lag(self, ctx):
        """Запізнення пропорційного регулятора ω/K, яке без прямого зв'язку має покрити горизонт."""
        if self.ff:
            return (1.0 - self.ff_gain) / config.FB_TRACK_GAIN
        k = config.FB_TRACK_GAIN if (ctx is not None and ctx.theta is not None) else config.TRACK_GAIN
        return 1.0 / k

    def _event(self, type_, details=""):
        if self.event_listener is not None:
            try:
                self.event_listener(type_, details)
            except Exception as exc:  # noqa: BLE001 -- логування не має ламати конвеєр
                print(f"Помилка запису події {type_}: {exc}")

    def _measure(self, detection, t_cap, ctx):
        """(z, t_s, r): абсолютний кут цілі (pan, tilt), момент, якому він належить, і дисперсії.

        Дисперсія кожної осі R + (σ_τ·θ̇)²: похибка часової прив'язки σ_τ
        перетворюється на похибку кута пропорційно швидкості камери θ̇
        (під час швидкого розвороту вимірюванню довіряємо менше). З align_interval замість
        (σ_τ·θ̇)² -- _align_var: розмах θ на інтервалі можливих моментів зйомки.
        """
        u, v = detection.center
        d = self.cam_delay
        rate = (0.0, 0.0)
        if self.align != "none" and self.buf.ready:
            th_p, th_t = self.buf.at([t_cap - d, t_cap - d - 0.01, t_cap - d + 0.01])
            theta = (float(th_p[0]), float(th_t[0]))
            rate = ((th_p[2] - th_p[1]) / 0.02, (th_t[2] - th_t[1]) / 0.02)
            t_s = t_cap - d
        else:
            theta = ctx.angles if ctx is not None and ctx.angles is not None else (
                config.PAN_FORWARD_DEG, config.TILT_LEVEL_DEG)
            t_s = t_cap - (d if self.align != "none" else 0.0)
            if self.buf.ready:
                th_p, th_t = self.buf.at([t_cap - config.CAMERA_DELAY_S - 0.01,
                                          t_cap - config.CAMERA_DELAY_S + 0.01])
                rate = ((th_p[1] - th_p[0]) / 0.02, (th_t[1] - th_t[0]) / 0.02)
        base = self._axes[0].r
        sig = self.sigma_tau_now
        if self.align_interval and self.align != "none" and self.buf.ready:
            avar = self._align_var(t_cap - d, sig)
        else:
            avar = [(sig * w) ** 2 for w in rate]
        self._align_sd = tuple(float(x) ** 0.5 for x in avar)
        r = [base + x for x in avar]
        self._theta_meas = theta
        frame_size = ctx.frame_size if ctx else (config.FRAME_WIDTH, config.FRAME_HEIGHT)
        if self.meas.active(detection):
            # Людина/обличчя: точка наведення фронтенду і шум рамки (measure.TargetMeasure).
            m = self.meas.measure(detection, theta, frame_size, t_s)
            self._last_meas = m
            return m.phi, t_s, tuple(r[i] + m.var[i] for i in (0, 1))
        alpha, beta = pixel_to_angles(u, v, theta[1], frame_size)
        return (theta[0] + alpha, theta[1] + beta), t_s, tuple(r)

    # ---- Predictor ----
    def update(self, detection, timestamp, ctx=None):
        now = clock.now()
        t_cap = timestamp
        if self._last_t_cap is not None and 0 < t_cap - self._last_t_cap < 0.2:
            self._frame_period += 0.05 * (t_cap - self._last_t_cap - self._frame_period)
        self._last_t_cap = t_cap

        theta_at = getattr(ctx, "theta_at", None) if ctx is not None else None
        if theta_at is not None:
            self.buf.update(theta_at, now)
            if self._t_upd_prev is not None and ctx.cmd is not None:
                self.lag_est.add_command(self._t_upd_prev, ctx.cmd)
            if self.lag_mode == "online":
                self.lag_est.update(self.buf)
        self._t_upd_prev = now

        frame_size = ctx.frame_size if ctx is not None else (config.FRAME_WIDTH, config.FRAME_HEIGHT)
        if detection is not None:
            if self.align == "online" and theta_at is not None and not _clipped(detection, frame_size,
                                                                                 self.meas):
                # Центр обрізаної краєм кадру рамки їде разом з камерою -- оцінку τ_cam він псує.
                u, v = detection.center
                self.cam_est.add(t_cap, u, v, frame_size, self.buf, self._frame_period)
            zs, t_s, rs = self._measure(detection, t_cap, ctx)
            self._phi_seen = tuple(None if z is None else float(z) for z in zs)
            self._t_seen = t_s
            self._seen_v = (0.0, 0.0)
            if self._t_filt is None:
                for i, (ax, z, r) in enumerate(zip(self._axes, zs, rs)):
                    ax.init(self._theta_meas[i] if z is None else z, r)  # вісь без інформації -- напрям камери
                self._t_filt = t_s
            else:
                dt = max(0.0, t_s - self._t_filt)
                details = None
                for ax, z, r in zip(self._axes, zs, rs):
                    if z is None:
                        continue  # по осі вимірювання немає (ціль більша за кадр)
                    nu, sd = ax.innovation(dt, z, r)
                    if abs(nu) > max(self.gate, 6.0 * sd):
                        details = f"нев'язка {nu:+.1f}° (СКВ {sd:.1f}°, dt={dt * 1000:.0f} мс)"
                if details is None:
                    self._outliers = 0
                    self._skipped = None
                    for ax, z, r in zip(self._axes, zs, rs):
                        ax.step(dt, z, r)
                elif self._outliers < 1:
                    # Поодинокий викид (збій детекції) -- пропускаємо вимірювання, але запам'ятовуємо.
                    self._outliers += 1
                    self._skipped = (t_s, zs, self._align_sd)
                    for ax in self._axes:
                        ax.step(dt)
                else:
                    # Два викиди поспіль -- інша ціль, ціль після довгої втрати або різкий розворот,
                    # якого фільтр не чекав (C1 на 90 °/с, 02.12.2026). Новий трек бере швидкість з
                    # цих двох вимірювань: з нульовою камера після розвороту зупинялась, ціль виходила
                    # з кадру, і ведення наосліп тримало камеру на місці до пошуку (1.8 с без цілі).
                    v0 = self._reinit_velocity(t_s, zs)
                    self._event("track_reinit", details + f", v0=({v0[0]:+.0f}, {v0[1]:+.0f}) °/с")
                    self._outliers = 0
                    self._skipped = None
                    self._new_axes()
                    for i, (ax, z, r) in enumerate(zip(self._axes, zs, rs)):
                        ax.init(self._theta_meas[i] if z is None else z, r, v0[i])
                    self._t_filt = t_s
                    # Швидкість нового трека щойно виміряна (після розвороту), тож межа ведення
                    # наосліп рухається з нею: інакше камера лишалась би біля місця, де ціль бачили.
                    self._seen_v = tuple(v0)
                self._t_filt = max(self._t_filt, t_s)
            self._last_det = t_cap
        else:
            self.cam_est.reset_chain()
            if self._t_filt is None:
                self.omega = self.phi_pred = None
                self.diag = self._diag(None, False)
                return None
            if self._last_det is None or t_cap - self._last_det > self.coast_s:
                self.reset()
                self.diag = self._diag(None, False)
                return None
            t_s = t_cap - self.cam_delay
            dt = max(0.0, t_s - self._t_filt)
            for ax in self._axes:
                ax.step(dt)
            self._t_filt = max(self._t_filt, t_s)

        # Горизонт: на який момент потрібен кут цілі.
        if self.horizon is None:
            t_target = now + self.act_lag + self._gain_lag(ctx)
        else:
            t_target = t_cap + self.horizon
        h = t_target - self._t_filt
        pred = [ax.predict(h) for ax in self._axes]
        omega = [max(-self.max_omega, min(self.max_omega, float(x[1]))) for x in pred]
        phi = [float(x[0]) for x in pred]
        # Обмеження випередження: якщо ціль раптово зупиниться чи розвернеться,
        # камера, наведена на прогноз, має ще бачити її (частка lead_fov половини кута огляду).
        now_est = [float(ax.estimate()[0]) for ax in self._axes]
        limits = (self.lead_fov * config.CAMERA_HFOV_DEG / 2, self.lead_fov * config.CAMERA_VFOV_DEG / 2)
        for i in range(2):
            lead = phi[i] - now_est[i]
            if abs(lead) > limits[i]:
                phi[i] = now_est[i] + (limits[i] if lead > 0 else -limits[i])
        omega_ff = list(omega)
        if detection is None and self.coast_clamp and self._phi_seen is not None:
            # Ведення наосліп: не далі lead-межі від місця, де ціль бачили востаннє, і без прямого
            # зв'язку по обмеженій осі. Інакше на розвороті (C1, 80–90 °/с), коли ціль вилетіла з кадру
            # проти руху камери, камера ще coast_s летіла за старою ω̂ із прямим зв'язком -- на
            # справжніх серво до межі pan 0°/180° (серія test_20261202-160258, прогони 256, 264).
            # Після перезапуску трека межа рухається зі швидкістю, виміряною двома останніми кадрами.
            for i in range(2):
                seen = self._phi_seen[i]
                if seen is None:
                    continue
                seen += self._seen_v[i] * min(max(0.0, t_target - self._t_seen), self.coast_s + 0.3)
                off = phi[i] - seen
                if abs(off) > limits[i]:
                    phi[i] = seen + (limits[i] if off > 0 else -limits[i])
                    omega_ff[i] = 0.0
        h_log = t_cap + (ctx.horizon_s if ctx is not None else 0.0) - self._t_filt
        self.phi_pred = tuple(float(ax.predict(h_log)[0]) for ax in self._axes)
        self.omega = tuple(omega)

        # Ціль у пікселях цього кадру відносно кута, яким користується регулятор.
        ref = ctx.angles if ctx is not None and ctx.angles is not None else (phi[0], phi[1])
        tilt_ctrl = ctx.cmd[1] if ctx is not None and ctx.cmd is not None else ref[1]
        w, hgt = frame_size
        u = w / 2 + (phi[0] - ref[0]) / (config.PAN_DIR * config.DEG_PER_PX_X * pan_scale(tilt_ctrl))
        v = hgt / 2 + (phi[1] - ref[1]) / (config.TILT_DIR * config.DEG_PER_PX_Y)
        coasting = detection is None
        self.diag = self._diag(h, coasting)
        self._report(t_cap)
        if not self.ff:
            target = Target(u, v, t_cap)
        else:
            target = Target(u, v, t_cap, omega_p=omega_ff[0], omega_t=omega_ff[1], ff_gain=self.ff_gain)
        m = self._last_meas
        if m is not None and m.people:
            # Людина, що стоїть: вісь стоїть, і прямого зв'язку за шумною ω по ній немає.
            cmd = ctx.cmd if ctx is not None and ctx.cmd is not None else ref
            target = self.hold.apply_target(target, ref, cmd, m.size, self.omega, frame_size)
        return target

    def _diag(self, h, coasting):
        mu_m = None
        if self.use_imm and self._axes and self._axes[0].ready:
            mu_m = 0.5 * (self._axes[0].mu[1] + self._axes[1].mu[1])
        return {"d_hat": self.cam_delay, "lag_hat": self.act_lag, "horizon_eff": h,
                "mu_maneuver": mu_m, "coasting": int(coasting),
                "d_contrast": self.cam_est.contrast, "d_conf": self.cam_est.confidence,
                "omega_p": None if self.omega is None else self.omega[0],
                "omega_t": None if self.omega is None else self.omega[1],
                "phi_pred_p": None if self.phi_pred is None else self.phi_pred[0],
                "phi_pred_t": None if self.phi_pred is None else self.phi_pred[1]}

    def _report(self, t):
        """Раз на 5 с -- подія з оцінками затримок (events.csv)."""
        if self._last_report is None or t - self._last_report >= 5.0:
            self._last_report = t
            self._event("latency_estimate",
                        f"tau_cam={self.cam_delay:.3f} lag={self.act_lag:.3f} "
                        f"H={self.diag.get('horizon_eff') or 0:.3f} contrast={self.cam_est.contrast:.2f}")


def config_theta_var():
    """Дисперсія одиночного виміру кута потенціометром, °² (без згладження ThetaBuffer)."""
    return config.TAIMM_THETA_NOISE_DEG ** 2


def _clipped(detection, frame_size, meas):
    """Рамку людини/обличчя обрізає край кадру (для дрона -- завжди False, як раніше)."""
    if not meas.active(detection):
        return False
    w, h = frame_size
    mx, my = meas.clip_margin * w, meas.clip_margin * h
    return (detection.x <= mx or detection.y <= my or detection.x + detection.w >= w - mx
            or detection.y + detection.h >= h - my)
