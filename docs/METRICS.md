# Метрики, логування і експерименти

Документ описує, які дані система записує під час роботи, які метрики з них рахуються,
за якими формулами, у якому місці коду і де зберігаються результати. Порядок розділів
відповідає ТЗ на експерименти: сирі дані → затримка → метрики якості → ω_max → матриця
експериментів → агрегація → гіпотези.

## Зміст

1. [Потік даних](#1-потік-даних)
2. [Час і синхронізація годинників](#2-час-і-синхронізація-годинників)
3. [Файли прогону](#3-файли-прогону)
4. [Складові затримки контуру](#4-складові-затримки-контуру)
5. [Метрики якості утримання](#5-метрики-якості-утримання)
6. [Гранична кутова швидкість ω_max](#6-гранична-кутова-швидкість-ω_max)
7. [Матриця експериментів](#7-матриця-експериментів)
8. [Агрегація і статистика](#8-агрегація-і-статистика)
9. [Гіпотези H1–H4](#9-гіпотези-h1h4)
10. [Порядок роботи](#10-порядок-роботи)
11. [Обмеження і примітки](#11-обмеження-і-примітки)

## 1. Потік даних

```
main.py ── кадр ──► TrackingRecorder.record() ──► RunLogger ──► AsyncCsvWriter ──► runs/<run_id>/*.csv
                         ▲                            ▲
SerialServoDriver ───────┘ sample/echo/event_listener ┘   (потік читання Serial)
SimCamera.last_truth ──► truth.csv                         (симуляція, tracker/sim)

main.py і gui.py під'єднують логування однаково: build_pipeline → start_run_logging
(tracker/runlog/session.py) → TrackingPipeline.step() викликає recorder.record()

identify.py ──► runs/<id>/flash.csv, steps.csv, servo.csv, cmds.csv

analyze.py run     ──► runs/<id>/summary.json, omega.csv, drift.csv, figures/
analyze.py latency ──► runs/_latency/latency.json, latency_table.csv/.md, figures/
analyze.py all     ──► runs/_report/results.csv, groups.csv, comparisons.csv,
                       hypotheses.md/.json, latency_runs.json, figures/
experiments.py     ──► серія main.py --duration ... у runs/<серія>/
```

| Модуль | Роль |
|---|---|
| [tracker/clock.py](../tracker/clock.py) | єдиний годинник `clock.now()` = `time.perf_counter()`, с |
| [tracker/control/clocksync.py](../tracker/control/clocksync.py) | `ClockSync`: `micros()` Arduino → `clock.now()` |
| [tracker/control/driver.py](../tracker/control/driver.py) | розбір рядків `A`, `T`, `E`; слухачі `sample_listener`, `echo_listener`, `event_listener` |
| [tracker/runlog/fields.py](../tracker/runlog/fields.py) | списки колонок усіх CSV |
| [tracker/runlog/writer.py](../tracker/runlog/writer.py) | `AsyncCsvWriter`: черга + фоновий потік, скидання на диск раз на 0.5 с |
| [tracker/runlog/run_logger.py](../tracker/runlog/run_logger.py) | `RunLogger`: папка прогону, `config.json`, `runtime.json`, зведення команди з її echo |
| [tracker/runlog/recorder.py](../tracker/runlog/recorder.py) | `TrackingRecorder`: рядок `frames.csv` і події з одного кроку конвеєра |
| [identify.py](../identify.py) | ідентифікація затримки: спалахи (τ_cap) і ступінчасті входи (τ_act) |
| [analysis/metrics.py](../analysis/metrics.py) | метрики одного прогону |
| [analysis/latency.py](../analysis/latency.py) | складові затримки, τ_Σ, апроксимація τ_act |
| [analysis/stats.py](../analysis/stats.py) | групи, довірчі інтервали, тест Вілкоксона, гіпотези |
| [analysis/plots.py](../analysis/plots.py) | графіки PNG 300 dpi + SVG |
| [analyze.py](../analyze.py) | командний рядок аналізу |
| [experiments.py](../experiments.py) | запуск матриці експериментів |

Логування не блокує цикл обробки: `RunLogger.frame()` тощо лише кладуть рядок у
`queue.SimpleQueue`, а пише у файли окремий потік `csv-writer`. Рядки сервоприводів
кладе в чергу потік читання Serial.

## 2. Час і синхронізація годинників

**Годинник ПК.** Усі мітки часу на ПК — `tracker.clock.now()` (`time.perf_counter()`,
секунди, float, монотонний). Абсолютного значення він не має; порівнювати можна лише
мітки одного запуску.

**Годинник Arduino.** Рядки `A` і `E` містять `micros()` (32 біти, переповнюється раз на
~71.6 хв). Переведення в час ПК робить `ClockSync`
([clocksync.py](../tracker/control/clocksync.py)):

1. ПК надсилає `T<seq>`, Arduino одразу відповідає `T <seq> <micros>`. Час запиту
   `t_send` і відповіді `t_recv` — `clock.now()`.
2. Момент читання `micros()` оцінюється як середина з поправкою на передавання рядків
   по UART (10 біт на байт):
   `mid = ((t_send + L_req·10/baud) + (t_recv − L_resp·10/baud)) / 2`, зсув `offset = mid − t_mcu`.
3. Для кожного інтервалу 1 с (за часом МК) лишається запит з найменшим RTT,
   по цих точках (до 60 останніх) — пряма МНК `offset(t_mcu) = a + b·(t_mcu − t0)`.
   Нахил `b` — дрейф резонатора Uno (до ~0.5 %), `drift_ppm = −b·10⁶`.
4. `to_pc(micros) = t_mcu + a + b·(t_mcu − t0)`. Переповнення `micros()` обробляє `unwrap()`:
   обирається число переповнень, за якого значення найближче до попереднього.

На старті драйвер надсилає `CLOCK_SYNC_INITIAL = 20` запитів, далі — по одному раз на
`CLOCK_SYNC_PERIOD_S = 0.25` с з потоку читання. Перевірка на моделі МК (зсув, дрейф
0.3 %, переповнення `micros()`, USB 1 мс): похибка `to_pc` ≤ 0.32 мс.
Підсумок синхронізації (`drift_ppm`, `rtt_min_s`) пишеться в `runtime.json`.

## 3. Файли прогону

Прогін — папка `runs/<run_id>/`. `run_id` за замовчуванням `дата-час_сценарій_режим_rN`
([make_run_id](../tracker/runlog/run_logger.py)), або `--run-id`. Порожня клітинка CSV —
значення відсутнє (`None`/`NaN`). Час — секунди `clock.now()`, кути — градуси шкали серво
(0–180), якщо не сказано інше.

### config.json — параметри прогону

Пишеться на старті ([RunLogger.__init__](../tracker/runlog/run_logger.py), поля збирає
[main.run_config](../main.py)).

| Ключ | Зміст |
|---|---|
| `run_id`, `started` | назва і час старту (локальний, ISO) |
| `git_commit`, `git_branch`, `git_dirty` | версія коду; `git_dirty = true` — були незакомічені зміни |
| `python`, `platform` | середовище |
| `mode` | режим наведення: `reactive` / `pred_img` / `pred_ang` |
| `horizon_s` | горизонт прогнозу, с |
| `scenario`, `repeat` | сценарій (C1…C5, complex; порожньо — живе відео) і номер повтору |
| `filter` | `name` (ema / ab / kalman), `q`, `R` (з `--filter-q/--filter-r`), `alpha`, `max_missed` |
| `controller` | `K_no_feedback` (TRACK_GAIN), `K_feedback` (FB_TRACK_GAIN), `deadzone_px`, `max_speed_deg_s`, `camera_delay_s`, `send_interval_s` |
| `detector` | `name` (клас), `input_size` — роздільність входу |
| `source`, `port`, `duration_s`, `note` | джерело кадрів, порт, тривалість, примітка (`--note`) |
| `config` | знімок усіх констант [tracker/config.py](../tracker/config.py) на момент старту |
| `identify` | лише для прогонів `identify.py`: `flash` / `step` і їхні параметри |

### frames.csv — один рядок на оброблений кадр

Рядок збирає [TrackingRecorder.record](../tracker/runlog/recorder.py).

| Колонка | Зміст | Звідки |
|---|---|---|
| `run_id`, `frame_idx` | прогін і номер кадру (з 0) | recorder |
| `t_cap` | кадр отримано з камери (`Camera.read`) | camera.py |
| `t_det_start`, `t_det_end` | початок і кінець детекції (`detect` + `pick_primary`) | main.py |
| `t_est_end` | кінець оцінки стану (`predictor.update`) | main.py |
| `t_cmd_ready` | команду пораховано, безпосередньо перед `driver.move_to` | controller.py |
| `t_cmd_sent` | команду записано в порт; порожньо — на цьому кадрі не надсилали (дублікат або раніше `SEND_INTERVAL_S`) | driver.py |
| `mode`, `horizon_s` | режим і горизонт | CLI |
| `detected`, `n_det` | 1/0 — ціль знайдено; кількість детекцій до `pick_primary` | detector |
| `bbox_x`, `bbox_y`, `bbox_w`, `bbox_h`, `conf` | рамка обраної детекції, px; впевненість | Detection |
| `u_px`, `v_px` | центр рамки, px | `Detection.center` |
| `alpha_deg`, `beta_deg` | кутове відхилення цілі від оптичної осі в кутах серво: `α = PAN_DIR·(u − W/2)·DEG_PER_PX_X·pan_scale(θ_t)`, `β = TILT_DIR·(v − H/2)·DEG_PER_PX_Y` (без мертвої зони; `pan_scale = 1/cos(θ_t − TILT_LEVEL_DEG)` — поправка на нахил, як у регуляторі) | recorder |
| `theta_p_meas`, `theta_t_meas` | кути приводів за потенціометрами на момент `t_theta` (лінійна інтерполяція історії драйвера) | `driver.angles_at` |
| `t_theta` | `t_cap − CAMERA_DELAY_S` — момент, на який узято θ (та сама поправка, що в регуляторі) | recorder |
| `phi_p`, `phi_t` | стабілізований кут цілі `φ = θ + α` (`φ_t = θ_t + β`) | recorder |
| `omega_p`, `omega_t` | оцінка кутової швидкості цілі, °/с — якщо предиктор має атрибут `omega` | predictor |
| `phi_pred_p`, `phi_pred_t` | прогноз кута цілі на `horizon_s` — якщо предиктор має атрибут `phi_pred` | predictor |
| `cmd_p`, `cmd_t` | завдання регулятора (дійсне число; надсилається округленим — див. `cmds.csv`) | controller |
| `missed_count` | кадрів поспіль без детекції | recorder |
| `track_id` | номер цілі від селектора (`Detection.track_id`); без номера — 1. Селектор `memory`: 0 — кандидат до захоплення, 1, 2, … — захоплена ціль (новий номер лише після `track_released`) | selector / recorder |
| `cmd_id` | номер команди, надісланої на цьому кадрі (зв'язок з `cmds.csv`) | driver |
| `luma` | середня яскравість кадру 0–255 (`FrameContext.luma`, [lighting.py](../tracker/lighting.py)) — для діагностики зміни світла | pipeline |
| `weak` | 1 — обрана детекція слабка (`conf_low ≤ conf <` поріг детектора), прийнята лише як продовження цілі | selector |

`EmaPredictor` (`reactive`) не має `omega` і `phi_pred`, тому в нього ці колонки порожні.
Предиктори `pred_img_*`, `pred_ang_*` ([PREDICTION.md](PREDICTION.md)) заповнюють їх,
виставляючи атрибути `omega = (ω_p, ω_t)` і `phi_pred = (φ_p, φ_t)` після `update()`;
так само може зробити будь-який новий предиктор.

### servo.csv — кожне вимірювання з МК

Пише потік читання Serial через `sample_listener` ([driver.py](../tracker/control/driver.py),
`_handle_sample`). Частота — `FEEDBACK_PERIOD_MS = 10` мс у скетчі (100 Гц).

| Колонка | Зміст |
|---|---|
| `t_mcu` | `micros()` Arduino — середина читання двох каналів АЦП, мкс (32 біти, без розгортання) |
| `t_pc_recv` | рядок отримано на ПК (`clock.now()`; рядки з одного `read()` мають однаковий час) |
| `t_mcu_pc` | `t_mcu`, переведений у час ПК (`ClockSync.to_pc`); порожньо до першої синхронізації |
| `theta_p_cmd`, `theta_t_cmd` | кут, на який серво виставлено зараз (`servo.write`, крок 1°) |
| `adc_p`, `adc_t` | показ АЦП, середнє 8 відліків |
| `theta_p_meas`, `theta_t_meas` | виміряний кут, як надіслав скетч (сирий), °; порожньо без калібрування |
| `theta_p_filt`, `theta_t_filt` | той самий кут після фільтра глітчів потенціометрів ([glitch.py](../tracker/control/glitch.py)); саме його повертає `angles_at` і бачить регулятор; порожньо — віртуальні серво |

`theta_*_meas` у `frames.csv` — уже відфільтровані (`angles_at`). Аналіз бере час вимірювання `t_mcu_pc`, а якщо його немає — `t_pc_recv`
([metrics.servo_time](../analysis/metrics.py)). Регулятор (`angles_at`) працює за `t_pc_recv`.

### truth.csv — еталон від сценарію

Пишеться, якщо джерело кадрів має атрибут `last_truth` (`SimCamera`, `--source sim`).
Один рядок на кадр. `t_display` — момент, який показує кадр (`t_cap − latency_s`):
ціль і кут камери в одному записі узгоджені в часі. Додаткові ключі `last_truth`
(`t_cap`, `cam_pan`, `cam_tilt`) у файл не пишуться.

| Колонка | Зміст |
|---|---|
| `t_display` | момент показу / рендеру кадру сценарію |
| `scen_frame` | номер кадру сценарію |
| `x_screen_px`, `y_screen_px` | точна проєкція центру цілі в кадрі трекера, px |
| `phi_ref_p`, `phi_ref_t` | кути серво, за яких ціль точно в центрі кадру (рахуються з геометрії сцени) |
| `visible` | 1 — ціль показана, 0 — навмисно схована (С5) |
| `segment` | фаза сценарію: для С1 — поточна ступінь ω, °/с; для С4 — `move` / `stop` |
| `x_world`, `y_world`, `z_world` | положення цілі в сцені, м |
| `speed_m_s` | справжня лінійна швидкість цілі, м/с (різниця положень за 50 мс). Змінна в межах одного сценарію; з `--sim-speed-var` > 0 ціль ще й розганяється і гальмує (з 01.12.2026) |
| `d1_x_px`, `d1_y_px`, … `d8_x_px`, `d8_y_px` | лише в прогонах до 01.12.2026: проєкція центру i-го відволікача (`--distractors N`, [docs/MEMORY.md](MEMORY.md)), px; відволікачі з симуляції прибрано |

### events.csv — події

| `type` | Коли | `details` |
|---|---|---|
| `mode_switch` | старт циклу | режим і горизонт |
| `home` | перед паркуванням на старті і на виході | `старт` / `вихід` |
| `target_lost` | `missed_count` перевищив `MAX_MISSED_FRAMES` | номер кадру |
| `target_reacquired` | перша детекція після втрати | кадр, тривалість втрати |
| `frame_drop` | `Camera.read()` повернув `None` або проміжок між кадрами > 1.5 × медіани останніх 30 | причина / проміжок |
| `serial_timeout` | вимірювань з МК немає довше `FEEDBACK_TIMEOUT_S` і коли вони відновились | тривалість / `вимірювання відновлено` |
| `track_locked` | селектор `memory`: кандидат підтверджено `MEMORY_CONFIRM_FRAMES` кадрів поспіль, ціль захоплено | `id`, кадрів, `phi_p/phi_t`, кутовий розмір, клас |
| `track_lost` | `memory`: ціль не зіставлено `MEMORY_LOST_FRAMES` кадрів поспіль; також тайм-аут при `after_timeout=keep` | `id`, оцінка φ / `lost_s` |
| `track_reidentified` | `memory`: втрачену ціль знайдено знову | `id`, `lost_s`, `dist_deg`, `app` (відстань Бхаттачар'ї), `size_ratio`, строб `maha`/`wide` |
| `switch_rejected` | `memory`: `pick_primary` обрав би інший об'єкт, ніж наша ціль (одна подія на неперервний епізод) | `id`, стан, центр того об'єкта, кутова відстань до цілі |
| `track_released` | `memory`: ціль забуто — тайм-аут з `after_timeout=reacquire` або `reset()` | `id`, причина |
| `light_change` | яскравість кадру різко відійшла від повільного середнього (`LightMonitor`; на першому кадрі зміни, не частіше `LIGHT_EVENT_GAP_S`) | яскравість кадру |

### cmds.csv — надіслані команди

| Колонка | Зміст |
|---|---|
| `cmd_id` | номер команди; надсилається як мітка `#id` (`95,120#17`) |
| `frame_idx` | кадр, на якому команду надіслано (порожньо для `identify.py`) |
| `t_cmd_ready`, `t_cmd_sent` | як у `frames.csv` |
| `t_cmd_mcu` | момент прийому команди на МК: `micros()` з echo `E <id> <micros>`, переведений у час ПК; порожньо — echo не прийшло за 1 с |
| `cmd_p`, `cmd_t` | надіслані (округлені) кути |

Рядок пишеться, коли прийде echo або мине `ECHO_WAIT_S = 1` с
([RunLogger.cmd/echo](../tracker/runlog/run_logger.py)).

### runtime.json — підсумок прогону

`camera_duplicates` — скільки повторів кадру відкинула реальна камера (`FrameDeduper`, [REAL_CAMERA.md](REAL_CAMERA.md), розділ 5).

`duration_s`; `cpu_process_s` (`time.process_time()` за прогін, усі потоки);
`cpu_load = cpu_process_s / duration_s` (частка одного ядра, може бути > 1); `cpu_count`;
`rows` — кількість рядків у кожному CSV; `frames`, `median_frame_period_s`;
`clock_sync` — `drift_ppm`, `rtt_min_s`.

### Файли identify.py

| Файл | Колонки |
|---|---|
| `flash.csv` | `flash_id`, `t_flash` (кадр із білим екраном передано віконній системі), `t_cap_seen` (перший кадр камери, де центр світлий), `tau_cap` |
| `steps.csv` | `axis`, `amp` (зі знаком, °), `rep`, `t_cmd` (прийом на МК за echo; без echo — надсилання), `t_cmd_echo` (1/0), `t_start`, `t_end`, `theta0`, `theta_final` |

Плюс `servo.csv` і `cmds.csv` того самого прогону.

### Файли аналізу

| Файл | Що містить | Хто пише |
|---|---|---|
| `runs/<id>/summary.json` | усі метрики прогону (розділи 4–6) | `analyze.py run` / `all` |
| `runs/<id>/omega.csv` | С1: `omega_step`, `e_rms`, `n_losses`, `duration_s` | те саме |
| `runs/<id>/drift.csv` | прогони ≥ 2 хв: `window`, `t_start`, `e_rms`, `n_losses` по хвилинах | те саме |
| `runs/<id>/figures/angles.*` | φ_ref, θ_meas, φ = θ + α, φ_pred і e(t), e_img(t) | `analyze.py run --plot` |
| `_report/results.csv` | один рядок на прогін: ключі групи + усі метрики | `analyze.py all` |
| `_report/groups.csv` | по групах (scenario, mode, horizon_s, filter): `<метрика>_mean/_std/_ci95/_n`, `N` | те саме |
| `_report/comparisons.csv` | `pred_ang` проти `reactive` і `pred_img` за `e_rms`, `pred_err_rms`, `omega_max`: Δ %, p Вілкоксона | те саме |
| `_report/hypotheses.md/.json` | вердикти H1–H4 з числами | те саме |
| `_report/latency_runs.json` | τ_det, τ_proc, τ_tx по всіх прогонах серії | те саме |
| `_report/figures/` | `e_t_<сценарій>`, `e_rms_omega`, `e_rms_horizon`, `tau_det_hist` | те саме |
| `_latency/latency.json` | статистики кожної складової, τ_Σ, рекомендований горизонт, апроксимація τ_act | `analyze.py latency` |
| `_latency/latency_table.csv/.md` | таблиця складових для розділу 4 (мс) | те саме |
| `_latency/figures/` | `tau_det_hist`, `tau_sum_hist`, `tau_act` | те саме |

## 4. Складові затримки контуру

Рахує [analysis/latency.py](../analysis/latency.py). Для кожної складової і для τ_Σ:
`mean`, `std`, `median`, `p95`, `min`, `max`, `N` (функція `stats`).

| Складова | Формула | Дані | Функція |
|---|---|---|---|
| τ_cap — від події у світі до отримання кадру | `t_cap_seen − t_flash` | `flash.csv` (`identify.py flash`, ≥ 100 спалахів) | `flash_samples` |
| τ_det — детекція | `t_det_end − t_det_start` | `frames.csv` | `run_samples` |
| τ_proc — оцінка стану і регулятор | `t_cmd_ready − t_det_end` | `frames.csv` | `run_samples` |
| τ_tx — від готовності команди до прийому на МК | з echo: `t_cmd_mcu − t_cmd_ready`; без echo: `(t_cmd_sent − t_cmd_ready) + L·10/baud` | `cmds.csv` | `tx_samples` |
| τ_act — відпрацювання серво | `t_end − t_cmd`, апроксимація `τ_act = a + b·|Δθ|` (МНК по осі); `a` — стала затримка, `b` — обернена швидкість, с/° | `steps.csv` | `fit_actuation` |
| мертвий час серво | `t_start − t_cmd` | `steps.csv` | `fit_actuation` |
| τ_Σ — сумарна | сума незалежних складових: бутстреп 20 000 сум випадкових значень з вибірки кожної складової | усе вище | `total_delay` |

Подробиці:
- `t_start` — перший з двох поспіль відліків, де `|θ − θ0| > 0.5°`; `t_end` — перший з двох
  поспіль відліків у межах ±0.5° від `θ0 + amp` ([identify.step_times](../identify.py)).
  `θ0` — медіана за 0.3 с до кроку.
- У τ_Σ від серво входить стала частина: для кожного кроку `t_end − t_cmd − b·|Δθ|`
  (вісь `--act-axis`, за замовчуванням pan). Складові, для яких немає даних, у сумі
  пропускаються і перелічуються в `tau_sum_missing`.
- **Рекомендований горизонт прогнозу** — `horizon_recommended_s = mean(τ_Σ)`;
  окремо `horizon_p95_s = p95(τ_Σ)`.
- τ_cap включає затримку монітора й віконної системи (кадр «передано» ≠ кадр «на екрані»),
  тобто це затримка «подія на екрані стенда → кадр у програмі». Для симуляції τ_cap
  задається параметром латентності камери.
- τ_tx рахується лише для надісланих команд. Очікування `SEND_INTERVAL_S` (команда цього
  кадру не надіслана, бо попередню надіслали менше 30 мс тому) у τ_tx не входить; його
  видно як порожній `t_cmd_sent` у `frames.csv`.

## 5. Метрики якості утримання

Рахує [analysis/metrics.py](../analysis/metrics.py), функція `run_metrics`; результат —
`summary.json` прогону і рядок `results.csv`.

### Вирівнювання за часом

Функція `frame_errors`. Для кожного кадру k з моментом `t_cap,k`:
- `φ_ref,k` — лінійна інтерполяція `truth.csv` (`phi_ref_*` за `t_display`) на `t_cap,k`;
- `visible_k` — останній відлік `visible` не пізніше `t_cap,k`;
- `θ_k` — лінійна інтерполяція `servo.csv` (`theta_*_meas` за `t_mcu_pc`) на `t_cap,k`;
  якщо `servo.csv` без кутів — колонки `theta_*_meas` з `frames.csv`.

### Похибки

| Величина | Формула |
|---|---|
| похибка по осях | `e_p,k = φ_ref,p(t_cap,k) − θ_p(t_cap,k)`, `e_t,k` так само |
| сумарна | `e_k = √(e_p,k² + e_t,k²)` |
| контрольна, з детекції | `e_img,k = √(α_k² + β_k²)` (лише кадри з детекцією; без еталону) |

### Метрики прогону

Підсумки по e рахуються по всіх кадрах, де є і еталон, і θ (включно з кадрами, де ціль
схована — камера має триматися напрямку). Ключі в `summary.json` / `results.csv`:

| Ключ | Визначення | Одиниці |
|---|---|---|
| `e_rms` | `√(mean(e_k²))` — формула (2.1) роботи, **головна метрика** | ° |
| `e_mean_abs`, `e_p95`, `e_max` | `mean(e_k)`, 95-й перцентиль, максимум | ° |
| `e_rms_p`, `e_rms_t`, `e_mean_abs_p/t`, `e_p95_p/t`, `e_max_p/t` | те саме по кожній осі (`|e_p|`, `|e_t|`) | ° |
| `center_ratio` | частка кадрів з `e_k ≤ center_deg`; поріг `--center-deg` (за замовч. 5°, `fov6` = HFOV/6), записаний у `center_deg` | 0–1 |
| `fov_ratio` | частка кадрів з видимою ціллю, де ціль у полі зору за еталоном: `|e_p| ≤ HFOV/2` і `|e_t| ≤ VFOV/2` | 0–1 |
| `n_losses` | кількість епізодів втрати (див. нижче) | шт. |
| `t_reacq_mean` | середня тривалість епізоду втрати — від початку до повторного захоплення | с |
| `n_not_reacquired` | епізоди, що тривали до кінця прогону | шт. |
| `t_reappear_detect_mean` | С5: від появи схованої цілі (`visible` 0 → 1) до першої детекції | с |
| `pred_err_rms` | похибка самого прогнозу: `√mean(|φ_pred(t_cap) − φ_ref(t_cap + horizon_s)|²)` (сумарна по осях; кадри, де предиктор дав прогноз, зокрема ведення наосліп); порожньо, якщо прогнозу немає | ° |
| `n_stops` | кількість зупинок цілі | шт. |
| `overshoot_deg`, `overshoot_max_deg` | середнє і максимальне перерегулювання після зупинок | ° |
| `settle_s`, `settle_failed` | середній час встановлення в ±1° після зупинки; скільки разів не встановилась до кінця зупинки | с, шт. |
| `n_osc` | середня кількість перетинів нуля похибкою після зупинки | шт. |
| `omega_max` | С1, розділ 6 | °/с |
| `e_rms_drift_per_min` | прогони ≥ 2 хв: нахил прямої e_rms(хвилина) по вікнах 1 хв (`drift.csv`) | °/хв |
| `e_img_rms`, `e_img_mean`, `e_img_p95` | статистики `e_img` | ° |
| `detect_ratio` | частка кадрів з детекцією | 0–1 |
| `fps` | `(N_кадрів − 1) / (t_cap,last − t_cap,first)` — фактична частота кадрів | Гц |
| `loop_hz` | `1 / mean(t_cmd_ready − t_det_start)` — скільки кадрів за секунду встигає обробити конвеєр | Гц |
| `frame_drops` | кількість подій `frame_drop` | шт. |
| `serial_timeouts` | кількість втрат потоку вимірювань (`serial_timeout` без «відновлено») | шт. |
| `cmd_rate_hz` | рядків `cmds.csv` / тривалість | Гц |
| `servo_rate_hz` | частота рядків `servo.csv` за часом МК | Гц |
| `cpu_load` | з `runtime.json` | частка ядра |
| `tau_det_mean/_p95`, `tau_proc_mean/_p95`, `tau_tx_mean/_p95` | складові затримки цього прогону (розділ 4) | с |
| `has_truth`, `n_frames`, `duration_s` | службові | |

**Втрата цілі** (`frame_errors`, колонка `lost`; епізоди — `loss_episodes`). Кадр — у
стані втрати, якщо ціль видима за еталоном (`visible = 1`) і
- ціль поза полем зору (`in_fov = false`), **або**
- ціль не детектується більше `MAX_MISSED_FRAMES` видимих кадрів поспіль.

Кадри, де ціль навмисно схована (С5), втратою не вважаються, і лічильник пропусків на них
не росте. Без еталону (живе відео) лишається лише друга умова. Епізод — неперервна
послідовність кадрів у стані втрати, `n_losses` — кількість епізодів.

**Зупинки** (С4; `stop_intervals`, `stop_response`). Зупинка — неперервні кадри з
`segment = stop` (або, без міток, з кутовою швидкістю еталону < 0.5 °/с), не коротші за 0.5 с.
Для кожної осі, по якій ціль перед зупинкою зрушила ≥ 0.5° (напрям руху s):
- перерегулювання — `max(0, max(−s·e))` на зупинці (камера відстає — e має знак руху;
  проскочила — протилежний);
- час встановлення — від початку зупинки до моменту, після якого `|e| ≤ 1°` до кінця зупинки;
- коливання — кількість змін знаку e з гістерезисом 0.2°.

Перевірено на синтетичних прогонах з відомою відповіддю: стала похибка 2° → `e_rms` = 2.000;
`e_p = 3 sin, e_t = 4 cos` → `e_rms` = 3.53 (теоретично √12.5 = 3.536); 10 пропущених кадрів
при 30 fps → 1 втрата тривалістю 7/30 = 0.233 с; затухаюча похибка після зупинки →
перерегулювання, час встановлення і кількість коливань збігаються з аналітичними.

### Ідентичність цілі (кілька об'єктів)

Чи камера супроводжує саме основну ціль, коли в кадрі є схожі об'єкти (симуляція з
`--distractors N` — є лише в прогонах до 01.12.2026, селектор `memory` — [docs/MEMORY.md](MEMORY.md)). Код —
[analysis/identity.py](../analysis/identity.py), `identity_metrics(run)`; його викликає
`run_metrics`, і без потрібних колонок ключі просто відсутні (помилка — у `identity_error`,
решта метрик рахується). Похибки `e_*` і втрати завжди рахуються відносно **основної** цілі
(`phi_ref` — її кути), тож перескок на відволікача видно і в них.

**Ідентифікація кадру** (`identity_table`). Кадр `frames.csv` зіставляється з рядком
`truth.csv` того самого кадру за часом: `t_cap = t_display + latency_s` (допуск 4 мс; без
часу — за порядком рядків). Для кадру з детекцією обраний об'єкт `who` — найближчий до
центру обраної рамки `(u_px, v_px)` серед видимих у кадрі: основна ціль `main` (не в фазі
`visible = 0`) і відволікачі `d<i>`. Ідентифікація **однозначна** (`clear`), якщо найближчий
об'єкт не далі `R = max(bbox_w, bbox_h, 8 px)`, а другий — далі `R` (інакше рамки злиті або
об'єкти поруч).

| Ключ | Визначення | Одиниці |
|---|---|---|
| `wrong_target_ratio` | частка кадрів з детекцією (і хоч одним об'єктом у кадрі), де обрана рамка ближча до відволікача, ніж до основної цілі (`who ≠ main`); кадри, де основна ціль схована (С5), а обрано відволікача, — теж помилкові | 0–1 |
| `id_switches` | кількість змін `who` між послідовними **однозначними** кадрами — перескоки main ↔ d<i> (за еталоном, тож рахується і для `primary`, у якого номера цілі немає) | шт. |
| `main_selected_ratio` | частка всіх кадрів, де обрано основну ціль | 0–1 |
| `track_id_changes` | кількість змін ненульового `track_id` між кадрами з детекцією (0 — кандидат до захоплення — не враховується); для `primary` завжди 0 | шт. |
| `lock_time_s` | від першого кадру прогону до першої події `track_locked` | с |
| `n_track_locked`, `n_track_lost`, `n_reidentified`, `n_switch_rejected`, `n_track_released` | кількість відповідних подій `events.csv` | шт. |
| `n_distractors` | скільки відволікачів записано в `truth.csv` | шт. |

Перевірено: прогін з відомою відповіддю (ціль і відволікач з постійними екранними
координатами, обрана рамка навмисно перескакує на відволікача на 10 кадрах з 100) дає
`wrong_target_ratio = 0.10`, `id_switches = 2`, `main_selected_ratio = 0.90`, а подія `track_locked` через 0.2 с — `lock_time_s = 0.2`.

## 6. Гранична кутова швидкість ω_max

Сценарій С1 — рівномірний рух з наростанням ω ступенями (10, 20, 30… °/с, кожна ≥ 5 с;
ступінь записується в `truth.segment`). `omega_table` групує кадри за ступенем:
`omega_step`, `e_rms`, `n_losses`, `duration_s` → `omega.csv`.
`omega_max` — найбільша ступінь, до якої включно жодної втрати цілі (`omega_max`).
Рахується, якщо `scenario` прогону = `C1`.

## 7. Матриця експериментів

[experiments.py](../experiments.py), функція `plan`:

| Вимір | Значення |
|---|---|
| сценарії | С1 рівномірний з наростанням ω (90 с); С2 гармонічний за двома осями; С3 різка зміна напрямку; С4 рух із зупинками; С5 зникнення мішені на 3–10 кадрів (по 60 с) |
| режими | `reactive` (горизонт 0, фільтр `ema`), `pred_img` (горизонт τ, фільтр `--pred-filter`), `pred_ang` |
| горизонт (`pred_ang`, фільтр `--pred-filter`, за замовч. `kalman`) | 0; 0.5τ; τ; 1.5τ |
| фільтр (`pred_ang`, горизонт τ) | `ema`, `ab`, `kalman` і всі інші, зареєстровані для `pred_ang` |
| повтори | `--repeats`, за замовч. 10 |
| тривалий прогін | 30 хв, `pred_ang`, С2, горизонт τ (`--no-long` — без нього) |

Назва прогону: `<сценарій>_<режим>_h<горизонт>_<фільтр>_rNN` у `runs/<серія>/`.
Завершені прогони (є `runtime.json`) пропускаються. Пари (режим, фільтр), для яких
немає предиктора в `tracker.prediction.PREDICTORS`, пропускаються з попередженням.
Реалізовано всі пари з ТЗ: `reactive`/`ema` (`EmaPredictor`) і `pred_img`, `pred_ang` з
кожним фільтром `ema`, `ab`, `kalman` (`tracker/prediction/modes.py`, опис —
[PREDICTION.md](PREDICTION.md)). Фільтр розгортки горизонту — `--pred-filter`
(за замовч. `kalman`): з `ema` горизонт ні на що не впливав би, бо EMA не оцінює
швидкості.

У H1–H4 (розділ 9) з конфігурацій `pred_ang` береться фільтр розгортки горизонту — той,
що має найбільше різних горизонтів (`stats._main_filter`); інші фільтри на h = τ
порівнюються лише в `groups.csv` і `comparisons.csv`. H2 порівнює `pred_ang` з
`pred_img` того самого фільтра, якщо такий прогін є.

## 8. Агрегація і статистика

[analysis/stats.py](../analysis/stats.py):
- **Групи** (`group_table`) — за (scenario, mode, horizon_s, filter): для кожної метрики
  `mean`, `std` (n − 1), `ci95 = t₀.₉₇₅,n−1 · std / √n` (півширина 95 % довірчого
  інтервалу за t-розподілом), `n`; файл `groups.csv`.
- **Порівняння** (`comparison_table`) — кожна конфігурація `pred_ang` проти кожної
  `reactive` і `pred_img` того самого сценарію; пари — прогони з однаковим `repeat`.
  `delta_pct = (mean_pred_ang − mean_baseline) / mean_baseline · 100`; парний тест
  Вілкоксона (`scipy.stats.wilcoxon`): `wilcoxon_p_less` (альтернатива: pred_ang менше) і
  двобічний. Метрики: `e_rms`, `pred_err_rms`, `omega_max`. Файл `comparisons.csv`.
- Для 10 пар найменше можливе p однобічного тесту = 1/1024 ≈ 0.001; для значущості
  на рівні 0.05 потрібно щонайменше 5 пар.

## 9. Гіпотези H1–H4

`hypotheses()` у [stats.py](../analysis/stats.py) → `hypotheses.md`, `hypotheses.json`.
Рівень значущості α = 0.05. Для H1–H3 з усіх конфігурацій `pred_ang` береться та, чий
горизонт найближчий до τ (`--tau` або `--latency`). Вердикт: «підтверджено» (напрям
правильний і p < α), «тенденція є, статистично не значуща», «не підтверджено», «немає даних».

| Гіпотеза | Перевірка |
|---|---|
| H1: `e_rms` pred_ang < reactive | по кожному сценарію: парний Вілкоксон, однобічний |
| H2: `e_rms` і `pred_err_rms` pred_ang < pred_img, різниця зростає з ω | по кожному сценарію — Вілкоксон для обох метрик; для С1 — різниця `e_rms(pred_img) − e_rms(pred_ang)` по ступенях ω (середнє по повторах) і кореляція Спірмена з ω (ρ > 0, однобічне p) |
| H3: `omega_max` pred_ang > reactive | С1, парний Вілкоксон |
| H4: мінімум `e_rms(горизонт)` біля τ | по кожному сценарію: середнє `e_rms` за горизонтами pred_ang (≥ 3 точки); підтверджено, якщо мінімум у точці сітки, найближчій до τ, або в межах ±25 % від τ |

## 10. Порядок роботи

```
# 0. Скетч з новим протоколом залито, потенціометри відкалібровано (--calibrate)

# 1. Ідентифікація затримки
python identify.py flash --camera 1                   # монітор перед камерою, ≥ 100 спалахів
python identify.py step --port COM3 --axis pan tilt   # ~7 хв на вісь
python main.py --port COM3 --duration 60 --run-id lat_probe   # τ_det, τ_proc, τ_tx (реальна камера)
python analyze.py latency --runs runs/lat_probe --flash runs/<flash> --steps runs/<step>
#    -> runs/_latency/latency.json: horizon_recommended_s = τ

# 2. Серія експериментів
python experiments.py --tau 0.25 --main-args "--port COM3" --dry-run
python experiments.py --tau 0.25 --main-args "--port COM3"   # віртуальна камера + справжні серво

# 3. Аналіз
python analyze.py all runs/matrix --latency runs/_latency/latency.json
python analyze.py run runs/matrix/C2_reactive_h0_ema_r01 --plot   # один прогін детально
```

## 11. Обмеження і примітки

- **Режими прогнозу.** `pred_img` і `pred_ang` з фільтрами `ema`, `ab`, `kalman`
  реалізовано ([PREDICTION.md](PREDICTION.md)); вони заповнюють `omega_*`, `phi_pred_*`,
  тож рахується `pred_err_rms`. Для `reactive` ці колонки порожні. Предиктори
  прогнозу подають фільтру вимірювання з моментом `t_cap − CAMERA_DELAY_S` і прогнозують
  на `t_cap + horizon_s`, тобто так само, як `pred_err_rms` порівнює φ_pred з
  φ_ref(t_cap + h); при h = 0 вони вже компенсують затримку камери. `--horizon auto`
  бере `horizon_recommended_s` з `runs/_latency/latency.json`. Для `pred_img` φ_pred —
  абсолютний напрям прогнозованої точки кадру θ + (α, β), а `omega` — швидкість у кадрі
  в шкалі серво (відносна, з домішкою руху камери).
- **Предиктори прогнозу пишуть у `events.csv` подію `pred_reset`** (скидання фільтра:
  ціль не знайдено більше `PRED_MAX_MISSED` кадрів, стробування, зміна `track_id`).
- **Віртуальні серво (лише для автоматичної перевірки, з `main.py`/GUI недоступні) не мають echo:** у `cmds.csv` `t_cmd_mcu` порожній, τ_tx рахується
  за формулою без echo; `servo.csv` без `t_mcu` і АЦП.
- **C1 у симуляції:** ω росте ступенями 10…90 °/с по 6 с (54 с), далі цикл; щоб знайти
  ω_max, прогін має тривати щонайменше 54 с (`experiments.py` — 90 с).
- **Еталон є лише в симуляції.** Для живого відео `truth.csv` порожній; тоді рахуються
  тільки метрики з детекції (`e_img_*`, `n_losses` за пропусками, технічні).
- **θ — у шкалі серво з похибкою калібрування.** `e = φ_ref − θ_meas` містить статичну
  різницю «виміряний − заданий» (до `OFFSET_MAX_DEG`), яку регулятор компенсує, а метрика —
  ні. У симуляції з віртуальними серво її немає.
- **`α`, `β` лінійні** (`FOV / ширина`), без `atan`: похибка на краю кадру кілька відсотків.
- **Похибка e рахується в кутах серво.** Біля зеніту (tilt ≈ 90°) різниця по pan перебільшує справжній кутовий промах (там pan майже не змінює напрям камери), тож на сценаріях `overhead` і `dome` e_rms трохи завищена порівняно з кутовою відстанню між напрямами.
- **`t_cap` — час отримання кадру, а не експозиції.** τ_cap з `identify.py flash`
  показує, наскільки він пізніший за подію.
- **Часи `t_pc_recv` рядків з одного `read()` однакові**; тому аналіз бере `t_mcu_pc`.
- **`cmd_p`, `cmd_t` у `frames.csv` — дійсне завдання регулятора**, надсилається округленим
  до цілого (`cmds.csv`).
