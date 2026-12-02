# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Проєкт

Система автоматичного наведення камери на об'єкт. USB-камера закріплена на кронштейні з двома сервоприводами MG995: pan (нижній, поворот по горизонталі, пін D10, потенціометр A0) і tilt (верхній, нахил, пін D9, потенціометр A1). Сервоприводами керує Arduino. Від повзунка внутрішнього потенціометра кожного серво виведено провід на аналоговий вхід (1 кОм послідовно + 100 нФ на GND), тож Arduino вимірює реальний кут вала. ПК виконує обробку відео й розрахунок кутів на Python, надсилає кути на Arduino через Serial (USB) і отримує назад виміряні кути. Мета — тримати об'єкт у центрі кадру.

**Що реалізовано, а що заплановано** (важливо для звіту, не плутати):
- Реалізовано: детектор червоної плями за кольором (`RedBlobDetector`), згладжування положення без прогнозу (`EmaPredictor`), регулятор pan-tilt, драйвер Serial, скетч Arduino з плавним рухом, тестовий скетч для перевірки серво. Зворотний зв'язок за кутом від потенціометрів серво: калібрування в EEPROM, потік виміряних кутів на ПК, регулятор, що рахує похибку від виміряного кута камери в момент зйомки; діагностичний скетч потенціометрів. Логування прогонів (`runs/<run_id>/`: кадри, вимірювання серво з часом Arduino, команди з echo, події), синхронізація годинника Arduino з ПК, ідентифікація затримки (`identify.py`), розрахунок метрик, агрегація і перевірка гіпотез (`analyze.py`), запуск матриці експериментів (`experiments.py`). Опис метрик — `docs/METRICS.md`.
- Реалізовано також: симуляція відеопотоку для перевірки без обладнання (пакет `tracker/sim`: програмний 3D-рендерер, траєкторії цілі `complex`, `C1`–`C5`, віртуальна камера `SimCamera`, модель серво `VirtualServoDriver`; режим HIL — віртуальна камера + справжні серво) і GUI на PySide6 (`gui.py`) з оглядовою 3D-сценою.
- Реалізовано також (29.11.2026, злиття п'яти гілок): розширювані інтерфейси (реєстри детекторів, селекторів цілі, предикторів); прогноз руху `pred_img`/`pred_ang` × фільтри `ema`/`ab`/`kalman` (`docs/PREDICTION.md`); власний метод компенсації затримки TA-IMM-FF (`pred_ang`/`taimm`, `docs/LATENCY_COMPENSATION.md`); детектори людей YOLO/YOLOX/HOG (`docs/DETECTION.md`); селектор цілі з пам'яттю `memory` і відволікачі в симуляції (`docs/MEMORY.md`); переглядач прогонів `viewer.py` і експорт в Excel (`docs/VIEWER.md`).
- Реалізовано також (29.11.2026): предиктор `box` для людини частково в кадрі / крупним планом (`tracker/prediction/box.py`, `docs/BOX_PREDICTOR.md`); домашня позиція з реальною камерою береться зі скетча (`HOME=` у `READY`), а не з `config.py`.
- Реалізовано також (29.11.2026, стабільність на реальній установці, `docs/REAL_CAMERA.md`): затримка реальної камери `REAL_CAMERA_DELAY_S = 0.16` (була 0.05 — контур із прогнозом розгойдувався навколо людини, що стоїть) і її оцінка за прогонами `analyze.py camdelay`; фільтр глітчів потенціометрів MG995 у драйвері; яскравість кадру і різкі зміни світла (`tracker/lighting.py`), корекція експозиції входу нейромережі, слабкі детекції (ByteTrack), утримання цілі в `box` і вимкнення перевірки кольору в `memory` після зміни світла, ведення наосліп у `pred_*` обмежене в секундах.
- Реалізовано також (29.11.2026, рішення користувача): **обличчя — основна ціль для роботи з людиною зблизька**: детектор `yunet_face` (`tracker/detection/face.py`, OpenCV Zoo YuNet через `cv2.FaceDetectorYN`, MIT, модель `models/face_detection_yunet_2023mar.onnx` — `tools/get_models.py yunet`). Детектори людей лишаються для наступних експериментів.
- Реалізовано також (29.11.2026): відкидання повторів кадрів реальної камери (`FrameDeduper` у `tracker/camera.py` — `cap.read()` віддавав той самий кадр 3–4 рази, 50–74 % кадрів; камера смикалась), шум виміру `box` росте зі швидкістю камери (`BOX_SIGMA_TAU_S`), попередження GUI про затримку камери < 100 мс (`docs/REAL_CAMERA.md`, розділ 5).
- Реалізовано також (29.11.2026; основна задача роботи — компенсація затримки, тож методи мають працювати і на людині, і на обличчі): **вимірювальний фронтенд** `tracker/prediction/measure.py` (`TargetMeasure`, `HoldStage`, `docs/PEOPLE_MEASUREMENT.md`) у `FilteredPredictor` (усі `pred_img_*`/`pred_ang_*`), `EmaPredictor` і `TaimmPredictor`: для `label` person/face — точка наведення з урахуванням обрізаних країв і розміру, дисперсія вимірювання (r0 + r_rel·розмір)² + (σ_τ·θ̇)² через `r_scale`, вісь без інформації — `None` (фільтри EMA/α-β/Калман і `AxisImm` по ній лише прогнозують), утримання людини, що стоїть; онлайн-оцінка τ_cam у TA-IMM-FF — лише за необрізаними рамками. Для дрона (label None) поведінка та сама. Параметри `people=auto|on|off`, `hold`, `meas_r_rel`, `sigma_tau`. `BOX_AIM_FRAC_PERSON` = 0.5 (центр тіла, було 0.3). GUI більше не перемикає прогноз на `box`.
- Реалізовано також (29.11.2026): **режим тесту GUI** (`gui_testmode.py`, кнопка «🧪 Тест…»): модальне вікно плану (`TestDialog`: сценарії, предиктори і горизонт (без `box`), списки швидкостей, зміни швидкості (%), відстаней і висот, тривалість, повтори; з 01.12.2026 без відволікачів і селектора — завжди `primary`) → серія прогонів (декартів добуток, `TestPlan.runs`) на штучних сценах зі справжніми серво у фоновому потоці (`SeriesWorker` на основі `PipelineWorker`, драйвер відкривається один раз — `build_pipeline(opts, driver=...)`) → `runs/test_<час>/<№>_<параметри>/`, `plan.json`, `summary.csv` (`run_metrics`) і вікно результатів (`ResultsDialog`: середнє за групою за будь-яким параметром, усі прогони, переглядач).
- Змінено (01.12.2026, гілка `feature/sim-sphere-speed`, рішення користувача): **з симуляції прибрано відволікачі** (`--distractors`, `--distractor-seed`, `DistractorSpec`, `SimParams.distractors/distractor_seed`, колонки `d<i>_*` у `truth.csv`; останній коміт з ними — `63345be`); **з GUI і режиму тесту прибрано все про людей і пам'ять**: детектори `yolo_person`/`yolox_person`/`hog_person`/`yunet_face` (`gui.HIDDEN_DETECTORS`), предиктор `box` (`gui.HIDDEN_PREDICTORS`), параметри фронтенду (people/hold/r_rel) і вибір цілі (GUI завжди `primary`). Код цих компонентів лишився, вони доступні з `main.py`. **`complex` — нова складна траєкторія по всій сфері камери** (у кутах серво, pan 5–175°, tilt 22–175°: спереду, зеніт, позаду; стара «вісімка» — `FigureEightTrajectory`, основа C4/C5). **Зміна швидкості в процесі руху**: `SimParams.speed_var` (0–1), `--sim-speed-var`, GUI «Зміна швидкості ±, %», у вікні тесту — список `speed_vars` (%) як окремий фактор; `trajectory.SpeedProfile`. У `truth.csv` нова колонка `speed_m_s` — справжня швидкість цілі.
- Змінено (02.12.2026, гілка `claude/sphere-metric-front-a7efec`, рішення користувача): **похибка наведення в метриках — кутова відстань по сфері** між віссю камери θ і напрямом на ціль φ_ref (`analysis/metrics.py`: `camera_basis`, `camera_errors`, `sphere_angle`), складові в кадрі `e_x`/`e_y` замість різниць кутів серво `e_p`/`e_t` (ті — `d_servo_p/t`, лише довідка), **«ціль у кадрі» — з `truth.csv: x_screen_px`** (`in_frame_truth` → `in_view`; без нього — геометрія `in_fov`), `pred_err_rms` — теж кут по сфері; `summary.json: metrics_version = 2`. Стара метрика біля зеніту й позаду була хибна (серія `test_20261202-002647`: `fov_ratio` 0.70 при правді 0.999, `e_p95` 194° при 37°). Перерахунок серії тесту GUI — `analyze.py summary` (`docs/METRICS.md`, розділ 5).
- Реалізовано також (02.12.2026, та сама гілка, рішення користувача): **сценарій `complex_front`** — складна траєкторія лише в передній півсфері (`ComplexFrontTrajectory`, нащадок `ComplexTrajectory`: pan 5–175°, tilt 110–178° разом із петлями — без зеніту і позаду; segment `front`), для порівняння методів без перевернутої камери; `complex` по всій сфері без змін (лише межі винесено в атрибути `PAN_RANGE`/`TILT_RANGE`, позиції збігаються до 0.0).
- Реалізовано також (02.12.2026): **`tools/run_series.py`** — серія тесту без GUI, той самий цикл, що «🧪 Тест…», але **ітераціями** (предиктор за предиктором, кожен — підпапка-серія `<група>/<NN>_<предиктор>/` з `plan.json`, прогонами і `summary.csv`), повтори і додаткові прогони зі зміною швидкості (`--accel-var`). Серії на справжніх серво з `complex_front`: 30 с — `runs/test_20261202-010048`, 60 с × 5 повторів + розгін ±50 % — `runs/front60_20261202`; опис, результати і стартовий перехідний процес (перші ~6 с похибка ≈ 15° у всіх предикторів) — `docs/FRONT_EXPERIMENTS.md`.
- Реалізовано також (02.12.2026, рішення користувача): **вікно тесту — горизонти і затримки камери як фактори** (списки «Горизонти, мс», «Затримка камери, мс»; регулятор вважає `ASSUMED_DELAY_MS` = `CAMERA_DELAY_S` симуляції = 50 мс; реактивний предиктор при кількох горизонтах проганяється один раз, `horizon_ms = None`), колонки `horizon_ms`/`latency_ms`/`horizon_s`/`duration_s`/`block` у прогонах і `summary.csv`, додаткові метрики (`e_rms`, `pred_err_rms`, `omega_max`, `overshoot_deg`, `settle_s`, `t_reacq_mean`, `t_reappear_detect_mean`), друге групування у вікні результатів; **кнопка «Пресет ▾»**: типовий «Повна оцінка предикторів» (`PresetPlan` з блоків A–I, 608 прогонів ≈ 7.2 год), «Ядро: A + C + D», «Smoke», окремі блоки (`presets()`, `preset_blocks()`; `docs/FRONT_EXPERIMENTS.md`, розділ 7).
- Змінено (02.12.2026, рішення користувача, гілка `feature/test-presets-calibrate`): пресет із блоків **заповнює поля вікна тесту** об'єднанням значень блоків (`PresetPlan.union_plan()`, поля вимкнено; «Редагувати вручну» — базовий блок A); **тривалість прогону в пресетах за замовчуванням 30 с** (`DEFAULT_DURATION_S`, було 60; блок D — 60 с замість 90, I — 600 с); **серія тесту GUI завжди калібрує серво на старті** (`SeriesWorker`: `calibrate=driver is None`, незалежно від прапорця панелі; `CAL FAIL` — серія не запускається; `CALIBRATION_S = 20` в оцінці часу).
- Реалізовано також (02.12.2026, рішення користувача, гілка `feature/test-presets-calibrate`): **пошук втраченої цілі «радаром»** (`tracker/control/search.py`, `config.SEARCH_*`): якщо ціль, яку вже бачили, не повертається довше `SEARCH_DELAY_S = 1` с (предиктор дає `None`), `PanTiltController` перестає стояти і веде камеру змійкою по передній півсфері (`RadarSearch`): pan `SEARCH_PAN_MIN..MAX` = 5–175° на поясах tilt від горизонту (нижній край кадру на 0.4·VFOV нижче) до `SEARCH_TILT_MIN = 110°` з кроком 0.8·VFOV (для VFOV 45° — пояси 161/136/110°), 40 °/с, туди-назад по поясах; старт — з найближчого пояса в бік, куди ціль рухалась (`omega_p`) або де була в кадрі востаннє; до першої появи цілі пошуку немає. Перша ж Target від предиктора закінчує пошук. Події `search_start` / `search_found`, колонка `frames.csv: searching`, напис `SEARCH` на кадрі; `--no-search`, GUI «Шукати ціль після втрати (радар)» (діє і в серії тесту), `PipelineOptions.search`. Перевірка на віртуальних серво (`complex_front`, ema, 14 м/с, 40 с): пошук знаходить ціль за 0.2–3.1 с, середній час повторного захоплення 2.0 → 1.7 с, частка кадрів з ціллю та сама (0.46 / 0.47 — траєкторія й без пошуку повертає ціль у кадр); при 4 м/с, у C5 (зникнення < 1 с) і з `pred_ang_kalman` при 10 м/с пошук не вмикається.
- Не перевірено на обладнанні: усі методи прогнозу і пам'ять перевірені лише в симуляції з віртуальними серво; детектор людей — на фото і на темному кадрі живої камери (людини перед камерою не було). Людина в симуляції не моделюється (рішення користувача).

Коментарі, документація і повідомлення в коді — українською. Дотримуйтеся цього.

## Запуск

```
pip install opencv-python numpy pyserial PySide6
python main.py --port COM3                # віртуальна камера (за замовч.) + справжні серво; вихід — q
python main.py --port COM3 --calibrate    # калібрування потенціометрів (~10–20 с), потрібне один раз
python main.py --port COM3 --scenario dome --sim-speed 5    # інший сценарій і швидкість
python main.py --port COM3 --source camera --camera 1       # реальна USB-камера
python gui.py                             # GUI: джерело, порт, параметри, оглядова 3D-сцена
python main.py --port COM3 --scenario C2 --duration 60 --no-display --repeat 1   # прогін для експерименту
python identify.py step --port COM3       # τ_act; identify.py flash --camera 1 -- τ_cap
python analyze.py run runs/<run_id> --plot   # метрики одного прогону; all runs/<серія> -- серія і гіпотези
python experiments.py --tau 0.25 --main-args "--port COM3" --dry-run   # матриця експериментів
python main.py --port COM3 --mode pred_ang --filter kalman --horizon 0.25   # прогноз руху (або --horizon auto)
python main.py --port COM3 --mode pred_ang --filter taimm  # власний метод компенсації затримки
python main.py --port COM3 --source camera --detector yolo_person --selector memory   # люди + пам'ять про ціль
python main.py --port COM3 --source camera --detector yunet_face --mode pred_ang --filter box --selector memory   # обличчя (основне зблизька)
python main.py --port COM3 --source camera --detector yolox_person --mode pred_ang --filter box   # людина цілком (для експериментів)
python analyze.py camdelay runs/<прогони>   # затримка реальної камери за прогонами -> REAL_CAMERA_DELAY_S / --camera-delay
python main.py --port COM3 --sim-speed 4 --sim-speed-var 0.6   # complex по всій сфері, швидкість гуляє ±60 %
python main.py --port COM3 --scenario complex_front   # та сама складна траєкторія лише в передній півсфері
python viewer.py [runs/серія]             # переглядач прогонів, порівняння, експорт
# GUI «🧪 Тест…» -- серія прогонів на штучних сценах (сценарії × предиктори × швидкість × зміна швидкості × відстань × висота)
python analyze.py export runs/<прогін|серія> [--out файл.xlsx]   # Excel для звіту
python analyze.py summary runs/test_<час>   # перерахувати summary.csv серії тесту GUI (оригінал -> summary.orig.csv)
python tools/run_series.py --port COM3 --scenario complex_front --speeds 2 6 --repeats 5 --duration 60 --accel-var 50 --group runs/<група>   # серія без GUI, предиктор за предиктором
python tools/get_models.py [--list] [імена] [--onnx]   # ваги детекторів у models/
python tools/bench_detectors.py           # швидкість детекторів на фото
```

Кожен запуск `main.py` (і GUI з прапорцем «Записувати прогін») пише прогін у `runs/<run_id>/` (`--no-log` вимикає). Для аналізу: `pip install pandas scipy matplotlib openpyxl`. Для детекції людей: `pip install ultralytics` і для GPU CUDA-збірка torch (`torch==2.15.0+cu132` з download.pytorch.org/whl/cu132 — так встановлено, CUDA на GTX 1660 Ti працює); ваги — `models/` (у .gitignore), `tools/get_models.py`.

Серво завжди справжні: у `main.py` і GUI варіанта віртуальних серво немає (рішення користувача, 26.11.2026), `--port` обов'язковий, джерело кадрів за замовчуванням — симуляція. Тестів, лінтера і збирання немає. Скетчі Arduino заливаються через Arduino IDE. Без обладнання (лише для автоматичної перевірки) — скрипт, що викликає `build_pipeline(PipelineOptions(source="sim", driver="virtual", …))` напряму, далі `start_run_logging`, `pipeline.home()`, `pipeline.run(duration=…)`: `SimCamera.last_truth` дає правду про кожен кадр, `VirtualServoDriver.true_angles_at(t)` — справжній кут камери, отже похибку наведення рахує тимчасовий скрипт як `phi_ref − true_angles_at(t_display)`. GUI без дисплея перевіряється з `QT_QPA_PLATFORM=offscreen` і `QT_QPA_FONTDIR=C:/Windows/Fonts` (без нього кирилиця — квадратики): програмно натиснути `bt_start`, почекати, `window.grab().save(...)`. Для перевірки `SerialServoDriver` без Arduino можна підмінити `serial.Serial` фальшивим портом, що моделює скетч (`READY CAL=1 …`, рядки `A …`). Скетчі компілюються `arduino-cli compile --fqbn arduino:avr:uno` (потрібна бібліотека Servo).

Для перевірки логування `SerialServoDriver` фальшивий порт має моделювати новий протокол: рядки `A` з 7 полями, відповіді на `T<seq>` і echo `E` на команди з `#id`. Метрики аналізу перевірялися синтетичними прогонами з відомою відповіддю (`docs/METRICS.md`, розділ 5), повний ланцюжок — прогонами симуляції C1–C5 з `analyze.py all`.

## Структура файлів

```
main.py                              точка входу CLI: аргументи, build_pipeline, start_run_logging, pipeline.run, вікно відео
gui.py                               GUI на PySide6: панель параметрів, оглядова 3D-сцена, вставка кадру
gui_testmode.py                      режим тесту GUI: TestPlan, PresetPlan/PlanBlock і presets() (кнопка «Пресет»), модальне TestDialog, SeriesWorker, ResultsDialog, summary.csv
identify.py                          ідентифікація затримки: flash (τ_cap), step (τ_act)
analyze.py                           CLI аналізу: run / all / latency
experiments.py                       матриця експериментів: послідовні запуски main.py
viewer.py                            переглядач прогонів (PySide6): python viewer.py [runs_dir]
viewer/     window.py                MainWindow: дерево, вкладки, кеш RunData, експорт у фоні (Job)
            tree.py                  RunTree: серії і прогони, пошук, фільтри, мультивибір
            tabs.py                  SummaryTab, PlotsTab, TablesTab, CompareTab, SeriesTab, PlotPanel
            charts.py                графіки на Figure (без pyplot), події і фази, export_figure (світла тема)
            table_model.py           DataFrameModel -- віртуальна pandas-модель QTableView
            style.py                 тема Qt, кольори графіків DARK/LIGHT
tools/      get_models.py            завантаження ваг детекторів у models/, експорт ONNX
            resync_servo_time.py     офлайн-перерахунок t_mcu_pc / t_cmd_mcu у прогонах з поганою синхронізацією годинника
            run_series.py            серія тесту без GUI (цикл SeriesWorker), предиктор за предиктором; повтори, розгін
            bench_detectors.py       заміри детекторів на фото
models/                              ваги нейромереж (у .gitignore)
analysis/   io.py                    load_run(), find_runs(), Run
            metrics.py               метрики прогону (run_metrics, frame_errors…)
            latency.py               складові затримки, τ_Σ, апроксимація τ_act
            stats.py                 групи, CI, Вілкоксон, гіпотези H1–H4
            plots.py                 графіки PNG 300 dpi + SVG
            identity.py              метрики ідентичності цілі (id_switches, wrong_target_ratio, lock_time_s)
            latency_stability.py     аналіз стійкості контуру з прогнозом (лінеаризація, Найквіст)
            runinfo.py               METRIC_INFO, key_params, load_run_data, scan_runs, read_report (для viewer)
            camdelay.py              estimate_camera_delay(run_dir): затримка камери за гладкістю φ (analyze.py camdelay)
            export.py                export_run / export_series / export_runs_summary -> .xlsx (без Qt)
docs/METRICS.md                      опис усіх файлів прогону, метрик, формул і місць у коді
docs/PREDICTION.md                   прогноз руху: моделі, рівняння фільтрів, pred_img vs pred_ang, результати
docs/LATENCY_COMPENSATION.md         огляд способів компенсації затримки, метод TA-IMM-FF, стійкість, результати
docs/DETECTION.md                    детектори, огляд моделей і датасетів людей, ліцензії, заміри
docs/MEMORY.md                       пам'ять про об'єкт: метод, автомат станів, результати з відволікачами (відволікачі прибрано 01.12.2026)
docs/VIEWER.md                       переглядач прогонів і формат xlsx
docs/BOX_PREDICTOR.md                предиктор box: причини «бігання» камери за людиною (аналіз live-прогонів), метод, перевірка
docs/PEOPLE_MEASUREMENT.md           компенсація затримки на людині й обличчі: вимірювальний фронтенд, результати
docs/REAL_CAMERA.md                  затримка реальної камери, глітчі потенціометрів, різка зміна світла: аналіз, виправлення, перевірка
docs/CLOCK_SYNC.md                   синхронізація годинника Arduino: дрейф часу МК у серії тесту GUI 01.12.2026, причина, виправлення, офлайн-перерахунок, перевірка
docs/FRONT_EXPERIMENTS.md            метрика по сфері, сценарій complex_front, tools/run_series.py, серії 30 с і 60 с × 5 на справжніх серво: параметри, результати, стартовий перехідний процес
docs/SYSTEM_MODEL.md                 модель системи для діаграм: прецеденти, інтерфейси, потоки, контур, алгоритми предикторів, DFD, метрики
docs/img/                            рисунки до документації
tracker/
  __init__.py                        лише docstring з описом конвеєра
  clock.py                           now = time.perf_counter -- єдиний годинник ПК
  lighting.py                        frame_luma(), LightMonitor -- яскравість кадру і різкі зміни світла (FrameContext.luma/light_t)
  registry.py                        Registry: реєстри компонентів, discover(), parse_params()
  geometry.py                        піксель <-> кут серво, pan_scale, absolute_angles / absolute_to_pixel
  config.py                          усі налаштування (константи модуля)
  pipeline.py                        TrackingPipeline (цикл кадру), build_pipeline(), draw_overlay()
  models.py                          Detection, Target — дані між компонентами
  camera.py                          Camera
  detection/  base.py                Detector (ABC), реєстр DETECTORS, pick_primary()
              red_blob.py            RedBlobDetector (red_blob)
              _nn.py                 NNDetector -- база нейромережевих детекторів, letterbox, NMS, розбір YOLO/YOLOX
              yolo.py                YoloDetector (yolo_coco), YoloPersonDetector (yolo_person)
              yolox.py               yolox_person -- YOLOX ONNX через cv2.dnn
              face.py                YuNetFaceDetector (yunet_face) -- обличчя, cv2.FaceDetectorYN, label="face"
              hog.py                 HogPersonDetector (hog_person) -- потребує opencv-contrib
  selection/  base.py                TargetSelector (ABC), реєстр SELECTORS
              primary.py             PrimarySelector (primary) -- pick_primary на кожному кадрі
              memory.py              MemorySelector (memory) -- пам'ять про перший захоплений об'єкт
  prediction/ base.py                Predictor (ABC), реєстр PREDICTORS
              ema.py                 EmaPredictor (ema, reactive)
              modes.py               FilteredPredictor, PredImgPredictor, PredAngPredictor, register_mode()
              horizon.py             recommended_horizon() -- --horizon auto
              box.py                 BoxAwarePredictor (box): краї рамки з урахуванням обрізання кадром, утримання, для людей
              measure.py             TargetMeasure, HoldStage -- вимірювальний фронтенд людини/обличчя для всіх методів компенсації затримки
              filters/ base.py       StateFilter (ABC), реєстр FILTERS
                       ema.py, ab.py, kalman.py   EmaFilter, AlphaBetaFilter, KalmanCVFilter
              taimm/                 TA-IMM-FF: predictor.py, imm.py (AxisImm), delays.py (оцінки τ_cam, L), kinematics.py
  control/    driver.py              ServoDriver (ABC), SerialServoDriver
              glitch.py              AngleGate -- фільтр глітчів потенціометрів («фізичний коридор»)
              clocksync.py           ClockSync: micros() Arduino -> clock.now()
              search.py              RadarSearch, search_rows() -- пошук втраченої цілі змійкою по передній півсфері
              controller.py          PanTiltController, clamp(), apply_deadzone()
  runlog/     fields.py              колонки CSV (FRAME/SERVO/TRUTH/EVENT/CMD_FIELDS)
              writer.py              AsyncCsvWriter: черга + фоновий потік
              run_logger.py          RunLogger, NullLogger, make_run_id(), git_info()
              recorder.py            TrackingRecorder: рядок frames.csv і події з кроку конвеєра
              session.py             run_config(), start_run_logging(), finish_run_logging() — логування для main.py і GUI
  sim/        settings.py            налаштування симуляції, конвенція осей, відображення кутів серво
              render.py              PinholeCamera, Mesh, Ground, Renderer — програмний рендерер (numpy + cv2)
              scene.py               Scene (декорації), drone_mesh(), rig_meshes(), примітиви
              trajectory.py          траєкторії complex, complex_front, C1–C5, …, SpeedProfile, make_trajectory(), reference_angles()
              virtual_driver.py      VirtualServoDriver — модель серво з потенціометрами
              sim_camera.py          SimCamera, SimParams — віртуальна камера замість USB
              overview.py            OrbitCamera, OverviewRenderer — оглядова сцена для GUI
pan_tilt_control/pan_tilt_control.ino        робочий скетч Arduino (C++)
servo_sweep_test_dual/servo_sweep_test_dual.ino  тестовий скетч: качання серво в межах
servo_feedback_test/servo_feedback_test.ino      діагностичний скетч потенціометрів (Serial Monitor)
README.md                            інструкція користувача (підключення, налаштування, експерименти, типові проблеми)
runs/                                прогони (у .gitignore)
run.txt                              особисті нотатки користувача, не частина проєкту
```

Пакети `detection`, `prediction`, `control`, `sim` експортують свої класи через `__init__.py`. Тому в `main.py` імпорти мають вигляд `from tracker.detection import RedBlobDetector, pick_primary`.

## Архітектура

Конвеєр обробки одного кадру:

```
Camera ──► Detector ──► pick_primary ──► Predictor ──► PanTiltController ──► ServoDriver ══ Serial ══► Arduino ──► серво
(кадр, час)  List[Detection]  Detection|None   Target|None   кути pan/tilt, °   "pan,tilt#id\n"      ШІМ-сигнал
                                                                    ▲                │  ◄══ "A t,adc…,pan,tilt\n" ══  АЦП A0/A1
                                                                    └─ angles_at(t) ─┘     (раз на 10 мс)
(у симуляції Camera → SimCamera, ServoDriver → VirtualServoDriver; логування — TrackingRecorder у TrackingPipeline.step)
```

**Розширювані інтерфейси (29.11.2026).** Між детектором і предиктором стоїть селектор цілі: `Camera → Detector (усі об'єкти) → TargetSelector.select(detections, frame, t, ctx) → Predictor.update(detection, t, ctx) → PanTiltController`. Детектори, селектори і предиктори зібрано в реєстри `tracker/registry.py` (`Registry`: `register(name, **meta)`, `create`, `names(**where)`, `meta`, `discover`): `DETECTORS` (`tracker/detection/base.py`; `red_blob`), `SELECTORS` (`tracker/selection/base.py`; `primary` — `pick_primary` на кожному кадрі), `PREDICTORS` (`tracker/prediction/base.py`; `ema` з meta `mode="reactive", filter="ema"`). Пакет у `__init__` викликає `REGISTRY.discover(__name__, __path__)`, тому новий компонент — це новий файл з декоратором, без змін в інших файлах: він з'являється в `main.py` (`--detector`, `--selector`, `--mode/--filter` → `predictor_for(mode, filter)`, `--*-param k=v`), у GUI (група «Конвеєр», списки з meta `title`/`tip`; детектор з `sim_ok=False` у симуляції дає попередження) і в `experiments.py` (`IMPLEMENTED_MODES/FILTERS` виводяться з реєстру). Meta: `title`, `tip`, `sim_ok` (детектори), `mode`, `filter` (предиктори). Модуль-плагін, що не імпортується (немає залежності), лише попереджає (`Registry.failed`). `FrameContext` (`models.py`): `t_cap`, `frame_size`, `theta` (виміряні кути на `t_cap − CAMERA_DELAY_S` або `None`), `cmd` (задані кути), `horizon_s`; рахує `TrackingPipeline.context()`. `tracker/geometry.py`: `pan_scale` (перенесено з контролера, там реекспорт), `pixel_to_angles`, `angles_to_pixel`, `absolute_angles(u, v, theta)` → φ, `absolute_to_pixel(phi, theta)`. `Detection.track_id` (виставляє селектор; у `frames.csv` — `track_id`). `RedBlobDetector` повертає всі плями ≥ `MIN_CONTOUR_AREA` (від найбільшої). Компоненти з атрибутом `event_listener` отримують запис у `events.csv` (`start_run_logging`); `TargetSelector._event(type, details)`. `PipelineOptions`: `detector`, `detector_params`, `selector`, `selector_params`, `predictor`, `predictor_params`, `horizon_s`. `run_config(..., opts=opts)` пише ключі й параметри компонентів у `config.json`. `draw_overlay(..., detections)` — інші детекції тонкою жовтою рамкою. Стан кадру `step()` містить також `detections` і `ctx`.

Принципи:
- **Абстрактні інтерфейси.** `Detector`, `Predictor`, `ServoDriver` — абстрактні класи (ABC). Реалізацію замінюють, змінивши один рядок у `main.py`. Етапи не імпортують один одного, спільна в них лише залежність від `models.py` і `config.py`.
- **Залежності передаються ззовні.** Об'єкти створюються в `main()`. Контролер отримує вже створений драйвер у конструкторі.
- **Кожен етап працює у своїх одиницях.** Детектор і предиктор — у пікселях кадру. Контролер перераховує пікселі в градуси. Драйвер отримує лише абсолютні кути.
- **Один годинник:** усі мітки часу на ПК -- `tracker.clock.now()` (`perf_counter`, с). Час Arduino (`micros()`) переводить у нього `ClockSync`. `time.time()` у коді не використовується.
- **Логування не втручається в конвеєр:** регулятор лише запам'ятовує `t_cmd_ready` і результат `move_to`, а все інше збирає `TrackingRecorder` після кроку; запис у файли -- у фоновому потоці.
- **Час кадру передається через увесь ланцюжок:** `Camera.read()` → `Detection.timestamp` → `Target.timestamp` → `dt` у контролері. Завдяки цьому швидкість повороту залежить від реального часу, а не від частоти кадрів. Цей час також потрібен майбутньому предиктору руху.

## Модулі, класи і функції

### `tracker/models.py` — дані між компонентами

Обидва класи — незмінні `@dataclass(frozen=True)`.

- **`Detection`** — один знайдений об'єкт. Поля: `x, y, w, h: int` — рамка в пікселях (лівий верхній кут, ширина, висота); `timestamp: float` — час кадру, с (`clock.now()`); `confidence: float = 1.0`; `label: Optional[str] = None` — клас об'єкта, зарезервовано для YOLO; `track_id`; `weak: bool = False` — слабка детекція (`conf_low ≤ conf <` поріг), селектор бере її лише як продовження цілі (`TargetSelector._filter_weak` / `_remember`; конвеєр після селектора лишає в `detections` сильні + обрану слабку). Властивості: `center` → `(x + w/2, y + h/2)`, `area` → `w·h`.
- **`Target`** — точка, куди має дивитися камера (вихід предиктора, вхід контролера). Поля: `x, y: float` — пікселі кадру; `timestamp: float`; `vx, vy: float = 0.0` — швидкість, пікс/с (`EmaPredictor` її не рахує — 0); необов'язкові `omega_p`, `omega_t` (°/с) і `ff_gain` — для прямого зв'язку в регуляторі (TA-IMM-FF).

### `tracker/config.py` — налаштування

Звичайні константи модуля, згруповані за темами. Похідні величини: `DEG_PER_PX_X = CAMERA_HFOV_DEG / FRAME_WIDTH`, `DEG_PER_PX_Y = CAMERA_VFOV_DEG / FRAME_HEIGHT` — скільки градусів повороту відповідає одному пікселю.

| Група | Константи (значення) |
|---|---|
| Камера | `FRAME_WIDTH=640`, `FRAME_HEIGHT=480`, `CAMERA_HFOV_DEG=60`, `CAMERA_VFOV_DEG=45` |
| Детекція | `RED_HSV_RANGES` — два діапазони HSV (H 0–10 і 170–180, S ≥ 120, V ≥ 70), бо червоний лежить на обох кінцях шкали H; `MIN_CONTOUR_AREA=100` |
| Згладжування | `POS_SMOOTHING_ALPHA=0.7`, `MAX_MISSED_FRAMES=3` |
| Регулятор | `PAN_DIR=-1`, `TILT_DIR=1`, `TRACK_GAIN=3.0` (1/с, без зворотного зв'язку), `FB_TRACK_GAIN=8.0` (1/с, зі зворотним зв'язком), `MAX_SPEED_DEG_S=150`, `MAX_DT_S=0.1`, `DEADZONE_PX=12`, межі `PAN_MIN/MAX = 0/180`, `TILT_MIN/MAX = 15/180`, `HOME_PAN/HOME_TILT = 90/150` — лише запасні: з реальною камерою домашня позиція береться зі скетча (`HOME=` у `READY`, зараз 90/150 у `pan_tilt_control.ino`), `TILT_LEVEL_DEG=180` (tilt горизонту: 180° — вперед, 90° — зеніт, 0° — назад), `PAN_FORWARD_DEG=90`, `PAN_TILT_COS_MIN=0.25`, `HOME_SETTLE_S=1.5` (очікування без зворотного зв'язку), `HOME_TIMEOUT_S=5.0`, `HOME_TOLERANCE_DEG=3.0` |
| Предиктор `box` | `BOX_*` (у кінці файлу): `CLIP_MARGIN=0.02`, `AIM_FRAC_PERSON=0.3`, `AIM_FRAC=0.5`, `AIM_MAX_FOV=0.3`, `Q=600`, `SIZE_Q=0.6`, `R0_DEG=0.4`, `R_REL=0.04`, `V0=30`, `GATE_SIGMA=4`, `REINIT_S=0.4`, `COAST_S=1`, `VEL_TAU_S=0.25`, `SIZE_MEMORY_S=5`, `MAX_OMEGA=120`, `LEAD_FRAC=0.3`, `LEAD_SIGMA=2`, `HOLD=True`, `HOLD_FRAC=0.35`, `HOLD_MIN_DEG=1.5`, `HOLD_MAX_FOV=0.2`, `SETTLE_FRAC=0.3`, `RELEASE_OMEGA=15` |
| Пам'ять про об'єкт | `MEMORY_*` (у кінці файлу): `MEMORY_CONFIRM_FRAMES=5`, `MEMORY_TIMEOUT_S=3`, `MEMORY_AFTER_TIMEOUT="keep"`, `MEMORY_LOST_FRAMES=3`, строб, ваги вартості, гістограма, злиття рамок, виключення — див. «Пам'ять про об'єкт» |
| Прогноз | `PRED_EMA_ALPHA=0.7`, `PRED_AB_ALPHA=0.5`, `PRED_AB_BETA=None` (Бенедикт–Борднер), `PRED_KALMAN_Q=2000` ((°/с²)²), `PRED_KALMAN_R=0.1` (°²), `PRED_KALMAN_V0=60`, `PRED_MAX_HORIZON_S=1`, `PRED_MAX_SHIFT_DEG=15`, `PRED_MAX_MISSED=10`, `PRED_GATE_DEG=20` |
| Компенсація затримки | `FF_GAIN=0` (прямий зв'язок для всіх режимів), `TAIMM_*`: `FF`, `FF_GAIN=1`, `ALIGN="online"`, `LAG="online"`, `ACT_LAG_S=0.09`, `IMM`, `Q_CV=50`, `SIGMA_M=150`, `TAU_M=0.4`, `R=0.04`, `SIGMA_TAU_S=0.05`, `SIGMA_TAU0_S=0.15`, `COAST_S=0.5`, `GATE_DEG=8`, `LEAD_FOV=0.3`, `MAX_OMEGA=200` |
| Реальна камера, потенціометри, світло | `REAL_CAMERA_DELAY_S=0.16` (CAMERA_DELAY_S для `--source camera`); `CAMERA_DEDUP=True`, `CAMERA_DUP_DIFF=0.5`, `CAMERA_DUP_MAX_WAIT_S=0.5` (на початку файлу); `BOX_SIGMA_TAU_S=0.06`; `FEEDBACK_GLITCH_FILTER=True`, `GLITCH_CMD_TOL_DEG=4`, `GLITCH_NOISE_DEG=1`, `GLITCH_MAX_SPEED_DEG_S=450`, `GLITCH_DRIFT_DEG_S=30`; у кінці файлу `LIGHT_SLOW_TAU_S=1.5`, `LIGHT_ABS=25`, `LIGHT_REL=0.3`, `LIGHT_EVENT_GAP_S=0.3`, `LIGHT_HOLD_S=3`, `DET_NORMALIZE="auto"`, `DET_LUMA_DARK/BRIGHT/TARGET=70/185/115`, `DET_CONF_LOW=0.2`, `DET_WEAK_IOU=0.3`, `DET_WEAK_KEEP_S=1`, `PRED_MAX_COAST_S=0.35` |
| Пошук втраченої цілі | `SEARCH_ENABLED=True`, `SEARCH_DELAY_S=1.0`, `SEARCH_SPEED_DEG_S=40`, `SEARCH_PAN_MIN/MAX=5/175`, `SEARCH_TILT_MAX=180`, `SEARCH_TILT_MIN=110`, `SEARCH_EDGE_FRAC=0.4` (нижній край кадру верхнього пояса нижче горизонту на частку VFOV), `SEARCH_ROW_OVERLAP=0.8` (крок поясів у VFOV) |
| Serial | `SERIAL_BAUD=115200`, `SERIAL_BOOT_TIMEOUT_S=4.0` (максимум очікування `READY`), `SEND_INTERVAL_S=0.03` |
| Зворотний зв'язок | `FEEDBACK_ENABLED=True`, `FEEDBACK_HISTORY_S=1.0`, `FEEDBACK_TIMEOUT_S=0.2`, `CAMERA_DELAY_S=0.05` — на скільки кадр знято раніше за `timestamp`; `OFFSET_SETTLE_S=0.3`, `OFFSET_MOTION_DEG=0.5`, `OFFSET_ALPHA=0.1`, `OFFSET_MAX_DEG=3.0` — оцінка статичної різниці «виміряний − заданий»; `FEEDBACK_FAULT_DEG=30`, `FEEDBACK_FAULT_S=1.0` — захист від хибного зворотного зв'язку; `CALIBRATION_TIMEOUT_S=60`; `CLOCK_SYNC_INITIAL=20`, `CLOCK_SYNC_PERIOD_S=0.25` — синхронізація часу Arduino |

Увага: коментар до `POS_SMOOTHING_ALPHA` у файлі описує дію навпаки. Насправді `α = 1` — без згладжування, `α → 0` — точка майже не рухається (див. формулу в `EmaPredictor`).

### `tracker/camera.py` — `Camera`

- **Повтори кадрів:** `read()` пропускає кадри, що відрізняються від попереднього нового в середньому ≤ `CAMERA_DUP_DIFF = 0.5` рівня на пікселях з кроком 8 (`FrameDeduper`, `CAMERA_DEDUP`); довше `CAMERA_DUP_MAX_WAIT_S = 0.5` без нового — віддає повтор. `Camera.duplicates` → `runtime.json` (`camera_duplicates`). `SimCamera` цього не має (кадри без шуму — нерухома сцена дала б «повтори»).

- `__init__(index=0, width, height)` — відкриває `cv2.VideoCapture(index)`, задає розмір кадру і `CAP_PROP_BUFFERSIZE = 1`, щоб не обробляти застарілі кадри з буфера. Якщо камера не відкрилася — `RuntimeError("Не вдалося відкрити камеру.")`.
- `read()` → `(frame, timestamp)`. Якщо кадр не прочитано, `frame = None`. `timestamp = clock.now()` фіксується після `cap.read()`, тобто це час отримання кадру, а не момент зйомки.
- `close()` — звільняє камеру.

Абстрактного інтерфейсу в `Camera` немає.

### `tracker/detection/` — детекція

- **`Detector` (ABC)**, `base.py`: абстрактний метод `detect(frame, timestamp) -> List[Detection]` повертає всі знайдені об'єкти.
- **`pick_primary(detections) -> Optional[Detection]`**, `base.py`: з кількох об'єктів обирає один. Обирається найбільша `confidence`, при рівності — найбільша `area`. Для порожнього списку повертає `None`.
- **`RedBlobDetector(Detector)`**, `red_blob.py`: конструктор приймає `hsv_ranges`, `min_area`. Алгоритм `detect()`:
  1. перетворює кадр BGR → HSV;
  2. для кожного діапазону будує маску `cv2.inRange` і об'єднує маски через OR;
  3. морфологічна обробка: `erode` (1 ітерація) прибирає дрібний шум, `dilate` (2 ітерації) заповнює розриви;
  4. шукає зовнішні контури (`findContours`, `RETR_EXTERNAL`);
  5. повертає `Detection(boundingRect…, timestamp)` (`confidence = 1.0`) для кожної плями з площею ≥ `min_area`, від найбільшої.

  Один об'єкт з кількох обирає селектор цілі (`tracker/selection/`).

### `tracker/prediction/` — прогнозування

- **`Predictor` (ABC)**, `base.py`: `update(detection: Optional[Detection], timestamp) -> Optional[Target]` викликається на кожному кадрі. `detection = None` означає, що об'єкт не знайдено. Предиктор може повернути прогноз або `None` (тоді камера стоїть). `reset()` скидає внутрішній стан. За задумом, предиктор із прогнозом повертає `Target`, зсунутий уперед на час затримки системи.
- **`EmaPredictor(Predictor)`**, `ema.py`: експоненційне згладжування центру рамки, без прогнозу. Параметри: `alpha`, `max_missed`.
  - Якщо об'єкт знайдено: `_missed = 0`. При першому знаходженні `x = cx`, далі `x ← x + α·(cx − x)`, так само для `y`. Повертає `Target(x, y, detection.timestamp)`.
  - Якщо не знайдено: `_missed += 1`, повертає `None`. Коли `_missed > max_missed`, викликає `reset()`, щоб наступне знаходження не тягнуло стару позицію. Короткі пропуски детекції фільтр не скидають.

### `tracker/control/controller.py` — `PanTiltController`

Допоміжні функції:
- `clamp(value, lo, hi)` — обмежує значення діапазоном.
- `pan_scale(tilt)` — поправка pan на нахил камери (див. крок 3 `update`); її ж використовує `TrackingRecorder` для `alpha_deg`.
- `apply_deadzone(err, deadzone)` — плавна мертва зона: якщо `|err| ≤ deadzone`, повертає 0, інакше `err − sign(err)·deadzone`. Тому на межі зони керування не стрибає.

Клас `PanTiltController` переводить положення цілі в кадрі в кути сервоприводів. Нічого не знає про детекцію чи прогноз.
- `__init__(driver, frame_size, home)` — запам'ятовує драйвер, центр кадру і домашню позицію. Поточні кути `pan`, `tilt` спочатку дорівнюють домашнім.
- `home(wait=True)` — встановлює кути в домашню позицію, надсилає їх `driver.park(...)` (повільний рух), за `wait` чекає і скидає `_last_time`, щоб перший `dt` після цього був 0. `_wait_settled` спершу до `FEEDBACK_TIMEOUT_S` чекає першого вимірювання; якщо його немає — спить `HOME_SETTLE_S`; інакше чекає, поки виміряні кути відрізнятимуться від заданих менше ніж на `HOME_TOLERANCE_DEG`, не довше `HOME_TIMEOUT_S`.
- Захист від хибного зворотного зв'язку (`_check_feedback`, викликається на кожному кадрі з вимірюванням): якщо `|виміряний − offset − заданий| > FEEDBACK_FAULT_DEG` довше `FEEDBACK_FAULT_S` або оцінка `offset` уперлася в `±OFFSET_MAX_DEG`, `_feedback_ok = False` до перезапуску, друкується попередження, далі робота без зворотного зв'язку. Так ловляться переплутані A0/A1 і погане калібрування: інакше з `FB_TRACK_GAIN = 8` контур із затримкою камери нестійкий.
- Атрибут `measured` — виміряні `(pan, tilt)` на момент останнього кадру або `None`; `main.py` показує його на екрані.
- `update(target, now) -> (pan, tilt)` — один крок регулятора:
  1. `dt = min(now − _last_time, MAX_DT_S)`, для першого виклику `dt = 0`. Обмеження потрібне, щоб після зависання не було великого ривка.
  2. Якщо `target` є: похибка `err_x = deadzone(target.x − center_x)`, так само `err_y`.
  3. Зміщення цілі в градусах: `off_pan = PAN_DIR · err_x · DEG_PER_PX_X · pan_scale(tilt)`, `off_tilt = TILT_DIR · err_y · DEG_PER_PX_Y`. `pan_scale(tilt) = 1 / cos(tilt − TILT_LEVEL_DEG)` з `|cos| ≥ PAN_TILT_COS_MIN = 0.25`: поворот pan зсуває картинку на Δ·cos(нахилу) — біля зеніту майже не зсуває, за зенітом (tilt < 90°, камера дивиться назад догори ногами) — у протилежний бік. Без цього за зенітом контур pan розбігається.
  4. `measured = driver.angles_at(target.timestamp − CAMERA_DELAY_S)` — кут камери в момент зйомки кадру (`None`, якщо `_feedback_ok = False`); якщо є — `_check_feedback(now)`.
     - `measured = None` (зворотного зв'язку немає): похибка `pan_err = off_pan`, підсилення `TRACK_GAIN`. Контролер вважає, що серво вже в заданих кутах.
     - Інакше: похибка `pan_err = measured_pan − offset_pan + off_pan − pan`, підсилення `FB_TRACK_GAIN`. `measured_pan + off_pan` — абсолютний кут цілі; віднімається заданий кут, тому рух, який серво ще не завершило, не додається вдруге, і затримка камери в контур не входить. `offset_pan` — статична різниця «виміряний − заданий» (похибка калібрування, мертва зона серво, округлення команди), яку оцінює `_OffsetEstimator`: оновлюється лише коли команда не змінювалася довше `OFFSET_SETTLE_S` і виміряний кут за 0.1 с змінився менше ніж на `OFFSET_MOTION_DEG`, обмежена `±OFFSET_MAX_DEG`. Без неї камера зупинялася б з похибкою, що дорівнює похибці калібрування.
  5. Якщо `err_x ≠ 0`: `pan_speed = clamp(gain · pan_err, ±MAX_SPEED_DEG_S)`, `pan = clamp(pan + pan_speed·dt, PAN_MIN, PAN_MAX)`; так само `tilt`. Ціль у мертвій зоні — вісь стоїть, навіть якщо серво ще не доїхало.
  6. Якщо `target = None`, кути не змінюються — поки ціль ще не бачили або не минуло `SEARCH_DELAY_S`; далі пошук «радаром» (`_search_step`: кути з `RadarSearch.step(dt)`, `searching = True`, подія `search_start`); перша Target закінчує пошук (`_target_seen`, подія `search_found`; запам'ятовує бік `_last_dir` за `omega_p` або положенням у кадрі). `home()` скидає стан пошуку. `event_listener` під'єднує `start_run_logging`.
  7. Записує `t_cmd_ready = clock.now()`, завжди викликає `driver.move_to(pan, tilt)` (результат -- в `last_send` для логування) і повертає кути.

  Параметри регулятора (`TRACK_GAIN`, `FB_TRACK_GAIN`, `DEADZONE_PX`, напрямки осей, межі) контролер бере прямо з `config`, а не через конструктор.

Без калібрування потенціометрів керування розімкнене, як і раніше: зворотний зв'язок дає лише камера. Симуляція (затримка ~0.25 с, ціль — синусоїда 25°, 0.3 Гц) показала, що зі зворотним зв'язком середня похибка стеження зменшується з ~10–11° до ~7.5–8.5°; на кроці 20° час наведення в обох режимах співмірний (0.4–1 с, сильно залежить від прогону), а статична похибка калібрування до 2° компенсується. Замале `CAMERA_DELAY_S` дає перерегулювання (4° при недооцінці на 50 мс), завелике — лише трохи сповільнює.

### `tracker/control/driver.py` — драйвери

- **`ServoDriver` (ABC)**: `move_to(pan, tilt, force=False)` — отримує абсолютні кути в градусах, може повернути `(sent, t_sent, cmd_id)` (None -- драйвер не повідомляє); атрибути-слухачі для логування `sample_listener(dict)`, `echo_listener(cmd_id, t_mcu_us, t_cmd_mcu)`, `event_listener(type, details)` (за замовчуванням None, викликаються з потоку драйвера через `_notify`, помилка слухача лише друкується); `park(pan, tilt)` — повільний рух (не абстрактний, за замовчуванням `move_to(..., force=True)`); `angles_at(t)` — виміряні `(pan, tilt)` на момент `t` або `None` (не абстрактний, за замовчуванням `None`, тому заглушки його не перевизначають); `close()`.
- **`SerialServoDriver(ServoDriver)`**: `__init__(port, baud, send_interval, feedback)` відкриває `serial.Serial(port, baud, timeout=0.05)` і запускає фоновий потік читання (`_read_loop`, daemon). Відкриття порту перезавантажує Arduino, тому драйвер чекає рядок `READY CAL=0/1` (не довше `SERIAL_BOOT_TIMEOUT_S`; якщо не дочекався — друкує попередження і працює далі), запам'ятовує `calibrated` і `home` (поле `HOME=pan,tilt`, `_parse_home`; `None` для старої прошивки або кутів поза межами), порівнює межі з `READY` з `config.PAN/TILT_MIN/MAX` (`_check_limits`, лише попередження), робить 20 запитів часу `T<seq>` (`_initial_sync`), вмикає періодичні запити часу (`_sync_active` — **незалежно від `READY`**: 01.12.2026 `READY` на старті прийшов спотвореним, і нахил `ClockSync` лишався 0 на всю серію, `t_mcu_pc` відстав на 18.6 с за 2 год) і, якщо `feedback`, надсилає `F1`. Одразу після відкриття порту — `reset_input_buffer()` (хвости потоку `A` попереднього процесу). Спотворений `READY` (`…controller rY CAL=1 PAN=…`) розпізнається за полями `CAL=`/`PAN=` (`_ready_part`); `calibrated` стає `True` і з першого рядка `A` з числовими кутами. Запис у порт -- під `_write_lock` (пишуть і основний потік, і потік читання). `park` надсилає `P<pan>,<tilt>` і записує ці кути як останні надіслані, щоб `move_to` з тими самими кутами не перемкнув Arduino на швидкий рух посеред паркування. `move_to` округлює кути до цілих і надсилає `f"{pan},{tilt}#{cmd_id}\n"` в ASCII, повертає `(True, t_sent, cmd_id)` або `(False, None, None)`. `park` теж додає `#id`. Команду не надсилає, якщо вона збігається з попередньою або якщо з останнього надсилання минуло менше `send_interval`; з `force=True` обидві перевірки пропускаються.
  - Потік читання збирає байти в рядки. `A t_us,adc_p,adc_t,cmd_p,cmd_t,pan,tilt` (або старий `A pan,tilt`) → у `deque` історії `(час отримання clock.now(), pan, tilt)` за останні `FEEDBACK_HISTORY_S` (спотворені відкидаються; `nan` в історію не йде, але йде в `sample_listener` разом з АЦП і командою, `t_mcu_pc = sync.to_pc(t_us)`). `T <seq> <micros>` → `sync.add(...)`. `E <id> <micros>` → `echo_listener`. `_periodic`: запит часу раз на `CLOCK_SYNC_PERIOD_S`, сторож синхронізації `_watch_sync` (подія `clock_sync` зі `sync.stats()` раз на `CLOCK_SYNC_LOG_S = 10` с; без відповідей `T` довше `CLOCK_SYNC_STALE_S = 5` с — попередження і подія) і подія `serial_timeout`, коли рядків `A` немає довше `FEEDBACK_TIMEOUT_S` (і коли відновились). Решта рядків друкується з префіксом `[Arduino]`; `READY…` і `CAL OK/CAL FAIL` ще й оновлюють `calibrated` і встановлюють події. `READY` після конструктора — Arduino перезавантажилась: `_on_mcu_reset` (скидання `ClockSync`, `F1` знову, подія `mcu_reset`). Якщо `READY` загубився, перезавантаження ловить `ClockSync.add` (стрибок зсуву > `CLOCK_SYNC_RESET_S = 1` с → скидання, `n_resets`, повертає `True`) — драйвер теж знову надсилає `F1`.
  - `ClockSync` (`clocksync.py`): по одному найкращому за RTT запиту на 1 с часу МК, `n_bins = 60` останніх відносно найновішого, МНК-пряма зсуву; `stats(now)` → `drift_ppm`, `n_bins`, `span_s`, `rtt_min_s`, `n_updates`, `n_resets`, `last_update_age_s` (у `runtime.json` → `clock_sync`). Echo пишеться в `cmds.csv` і сирим `micros()` (`t_cmd_mcu_us`). Вже записані прогони з поганою синхронізацією — `tools/resync_servo_time.py` (`docs/METRICS.md`, розділ 3).
  - Фільтр глітчів (`glitch.AngleGate` на кожну вісь, `FEEDBACK_GLITCH_FILTER`): у `_handle_sample` вимір обрізається до коридору [min(θ_b, cmd − 4°), max(θ_b, cmd + 4°)] ± (1° + 30 °/с·час від останнього прийнятого θ_b) і не швидше 450 °/с; `cmd` — поле команди з рядка `A`. В історію (`angles_at`) іде відфільтрований кут, у `sample_listener` — обидва (`theta_*_meas` сирий, `theta_*_filt`).
  - `angles_at(t)`: `None`, якщо історія порожня або останнє вимірювання старше `FEEDBACK_TIMEOUT_S`; інакше лінійна інтерполяція між сусідніми вимірюваннями (за межами історії — крайнє значення, без екстраполяції).
  - `calibrate(timeout)` надсилає `K`, чекає `CAL OK/CAL FAIL`, повертає `calibrated`; якщо відповіді немає — `RuntimeError`.
  - `close()` надсилає `F0` (щоб Arduino не слала потік `A` у закритий порт), зупиняє потік, викликає `flush()` і закриває порт.

### `tracker/pipeline.py` — конвеєр і збирання компонентів

Спільне для `main.py` і `gui.py`.
- **`TrackingPipeline(camera, detector, predictor, controller, driver=None, recorder=None)`** — атрибути з тими самими назвами і лічильник `frames`. `recorder` — `TrackingRecorder` або `None` (прогін не записується); виставляє `start_run_logging`.
  - `home(wait=True, details="")` — подія `home` у лозі (якщо є `recorder`) і `controller.home(wait)`.
  - `step()` — один кадр: `camera.read()` → `pick_primary(detector.detect(...))` → `predictor.update` → `controller.update` → `recorder.record(...)` з мітками `t_cap`, `t_det_start/end`, `t_est_end` (докладно — «Послідовність роботи»). Повертає `None`, якщо кадру немає, інакше dict: `frame` (кадр без накладок — саме його бачив детектор), `detection`, `target`, `pan`, `tilt` (задані кути), `measured` (`controller.measured`), `t_cap`, `truth` (`camera.last_truth` або `None` для реальної камери).
  - `run(stop_event=None, on_frame=None, duration=None)` — цикл `step()` до `stop_event.set()`, до `duration` секунд (`clock.now()`) або поки `on_frame(state)` не поверне `False`. Повертає кількість кадрів. Кадри `None` пропускає (`continue`).
- **`draw_overlay(frame, detection, target, pan, tilt, measured)`** — повертає **копію** кадру з накладками: зелена рамка детекції, червона точка цілі (вихід предиктора), блакитний хрестик у центрі (з `frame.shape`), текст `pan=… tilt=…` і `fb=…` (виміряні кути або `--`). Сам кадр не змінюється: червоні накладки на ньому обдурили б детектор.
- **`PipelineOptions`** (dataclass): `source` (`"camera"`/`"sim"`), `driver` (`"serial"`/`"virtual"`), `port`, `camera_index`, `calibrate`, `scenario`, `sim_params` (`SimParams` або `None`).
- **`build_pipeline(opts, log=print)`** — створює компоненти в порядку: (для симуляції) `settings.apply_camera_config(...)` → `Camera` (реальна) → драйвер (`VirtualServoDriver(home=SIM_HOME)` або `SerialServoDriver(port)`) → `SimCamera(driver, …)` (симуляція) → детектор, селектор і предиктор з реєстрів за `opts.detector/selector/predictor` (+ `*_params`; для детектора з `sim_ok=False` у симуляції — попередження) → `PanTiltController(driver, frame_size=(config.FRAME_WIDTH, config.FRAME_HEIGHT), home=…)` → за `calibrate` — `driver.calibrate()` → повідомлення, якщо калібрування немає. Домашня позиція: `driver.home` (зі скетча) для Serial-драйвера з реальною камерою (без `HOME=` — `config.HOME_PAN/TILT` з повідомленням), `settings.SIM_HOME = (90, 180)` для симуляції (і HIL) і віртуальних серво — з цього напряму починаються траєкторії. `identify.py` паркує теж у `driver.home`. Для реальної камери повертає в `config` параметри камери з `config.py` (`restore_camera_config`), бо GUI може запускати режими по черзі в одному процесі. Якщо щось не створилося, закриває вже відкрите і прокидає виняток.

### `main.py`

- `MODES`, `IMPLEMENTED_MODES`, `FILTERS`, `IMPLEMENTED_FILTERS` — режими і фільтри з ТЗ плюс зареєстровані в `PREDICTORS` (зараз реалізовано всі з ТЗ і `taimm`); пару (`--mode`, `--filter`) у предиктор перетворює `predictor_for`.
- `parse_args(argv=None)` — аргументи: `--source {sim,camera}` (за замовч. `sim`), `--port` (обов'язковий, серво завжди справжні; `--driver` немає), `--camera`, `--calibrate`; симуляція: `--scenario {complex,complex_front,C1..C5,sweep,overhead,dome,random}` (за замовч. `complex` для `sim`; для реальної камери — лише мітка в `config.json`), `--sim-res WxH`, `--sim-hfov` (°), `--sim-speed` (м/с), `--sim-distance` (м), `--sim-height` (м), `--sim-latency` (с), `--target-size` (м), `--sim-speed-var` (0–1, зміна швидкості в процесі руху); компоненти: `--detector`, `--detector-param`, `--selector`, `--selector-param` (списки з реєстрів); експеримент і логування: `--mode`, `--horizon` (число або `auto`), `--filter`, `--filter-q/-r` (→ `q=`, `r=` предиктора), `--predictor-param`, `--repeat`, `--run-id`, `--runs-dir`, `--no-log`, `--duration` (с, потім вихід), `--no-display`, `--note`. Нереалізований режим чи фільтр → `parser.error`.
- `main(argv=None)` — `PipelineOptions` → `build_pipeline` → (без `--no-log`) `run_config` + `start_run_logging` → `pipeline.home(details="старт")` → `pipeline.run(on_frame=show, duration=…)`; `show` малює `draw_overlay` і `cv2.imshow` (крім `--no-display`), клавіша `q` — вихід. Наприкінці друкує кількість кадрів і кадр/с, шлях до прогону.

### `tracker/sim/` — симуляція

Мета — перевірити весь конвеєр без камери (і за бажанням без серво). Нових залежностей немає: рендер на numpy + cv2.

**Конвенція осей і відображення кутів** (`settings.py`). Світ — права трійка, метри: x праворуч, y вперед (від установки в бік сцени), z вгору. Установка в початку координат, центр обертання камери на висоті `PIVOT_HEIGHT_M = 1.2`; оптичний центр збігається з центром обертання. Орієнтація камери — `yaw` (0 = вздовж +y, додатний — ліворуч, проти годинникової стрілки згори) і `pitch` (0 = горизонт, додатний — вгору). Орти камери: `d = (−sin yaw·cos pitch, cos yaw·cos pitch, sin pitch)`, `r = (cos yaw, sin yaw, 0)`, `u = r × d`. Кути серво → камера (`map_servo_to_camera`):
```
yaw   = −PAN_DIR  · (pan  − PAN_FORWARD_DEG)     PAN_FORWARD_DEG = 90
pitch = −TILT_DIR · (tilt − TILT_LEVEL_DEG)      TILT_LEVEL_DEG  = 180
```
Знаки виведено з регулятора: ціль праворуч від центру (`x > cx`) → `off_pan = PAN_DIR·(x−cx)·DEG_PER_PX_X` → такий зсув pan повертає камеру праворуч (yaw зменшується); ціль нижче центру (y кадру росте донизу) → tilt змінюється на `TILT_DIR·(y−cy)·DEG_PER_PX_Y` → камера опускається. Тобто контур збігається за будь-яких знаків `PAN_DIR/TILT_DIR`. З поточними `PAN_DIR = −1`, `TILT_DIR = 1`: pan росте — камера ліворуч; tilt росте — камера вниз. `TILT_LEVEL_DEG = 180` — як на реальній установці (від користувача, 26.11.2026): tilt 180° — прямо вперед на горизонт, 90° — у зеніт, 0° — назад; нижче горизонту камера не опускається (`TILT_MAX = 180`), тож траєкторії мають бути вище камери (висота ≥ ~2.5 м; GUI не дає менше, `build_pipeline` попереджає через `_warn_unreachable`, якщо `reachable_range` виходить за `PAN/TILT_MIN..MAX`). `phi_ref` — кути серво, при яких ціль точно в центрі: `atan2` від центру обертання до цілі (`direction_to_yaw_pitch`) і обернене відображення (`map_camera_to_servo`). Домашня позиція симуляції `SIM_HOME = (90, 180)` — прямо вперед на горизонт.

**Узгодження з `config`.** `apply_camera_config(width, height, hfov)` записує в модуль `config` `FRAME_WIDTH/HEIGHT`, `CAMERA_HFOV_DEG`, `CAMERA_VFOV_DEG = 2·atan(tan(HFOV/2)·H/W)` (пінхол, VFOV з пропорції) і `DEG_PER_PX_X/Y`. Викликається в `build_pipeline` до створення контролера; контролер читає `DEG_PER_PX_*` з `config` на кожному кроці, а `frame_size` йому передається явно (значення за замовчуванням зчитано при імпорті). `CAMERA_DELAY_S` не змінюється: `--sim-latency` за замовчуванням дорівнює йому, а різні значення дозволяють перевірити вплив помилки його оцінки.

- **`render.py`.** `PinholeCamera(width, height, hfov_deg, position, yaw, pitch)`: `f = (W/2)/tan(HFOV/2)`, центр `(W/2, H/2)` (неперервні координати: піксель i займає [i, i+1), як у контролері); `to_camera`, `project`, `pixel_ray(x, y)` — промінь через піксель (для зеленої лінії в GUI). `Mesh(verts, faces, colors, two_sided, shade)` — плоскі грані, нормалі опуклих тіл орієнтуються від центроїда; `transformed(rot, offset)`; `Mesh.merge` зливає сітки в спільні масиви. `Ground` — площина z = 0 (±300 м) і сітка ліній (крок 2 м, ±60 м). `Renderer.render(cam, meshes, lines)`: небо — градієнт за кутом місця кожного рядка (нижче горизонту — серпанок кольору землі), земля і сітка, грані (світ → камера, відкидання задніх граней, відсікання площиною `NEAR = 0.1` м за Сазерлендом–Годжменом, проєкція, сортування за середньою глибиною — алгоритм художника, `cv2.fillPoly` з `LINE_AA` і 2 субпіксельними бітами, захисне 2D-відсікання завеликих полігонів), потім лінії (`draw_segments`: векторне відсікання ближньою площиною, один виклик `cv2.polylines`). Затінення пласке: `колір·(0.55 + 0.45·max(0, n·L))`.
- **`scene.py`.** `Scene` — злиті статичні декорації: сіро-сині бруси-будівлі (25–85 м), ялинки (конус + коричневий стовбур), бежеві стовпи, земля оливково-зелена з темнішою сіткою. Декорації стоять далі за траєкторії або збоку/позаду, щоб не затуляти ціль. Кольори перевірено: жоден піксель сцени без цілі не потрапляє в `RED_HSV_RANGES` (повний оберт yaw з кроком 15°, pitch −60…60°); стовбур BGR (50, 80, 110) має H = 15. `drone_mesh(size)` — ціль: червоний корпус (два бруси), темні промені й мотори, білі двобічні диски-пропелери; `size` — розмах. `rig_meshes(yaw, pitch, scale=1.6)` — установка для GUI: темна кругла основа, стійка, вилка, корпус камери з синім пояском і об'єктивом (головка збільшена для наочності, центр обертання на місці).
- **`trajectory.py`.** Траєкторія — `sample(t, frame) → TrajSample(pos, visible, segment)`; задається азимутом (той самий знак, що yaw), горизонтальною відстанню і висотою (`polar`), тому завжди перед установкою (|yaw| ≤ 60°). Параметри `distance` (м), `speed` (середня лінійна швидкість, м/с; гладкі криві масштабуються за чисельно порахованою довжиною дуги), `height` (м), `speed_var` (0–1). **Зміна швидкості** (`SpeedProfile`): кожні 1.5–4 с новий множник з [1 − var, 1 + var], косинусний перехід, траєкторія береться в момент s(t) = ∫f dt (форма шляху та сама), розклад детермінований (seed 11) — однаковий у всіх прогонах; C1 не використовує. **`complex`** (`ComplexTrajectory`, `_ServoSpace`) — по всій сфері камери: pan і tilt — коливання на весь діапазон з частотною модуляцією (періоди 19/31, модуляції 47/37, несумірні — шлях не повторюється), петлі-маневри 7° (період 3.7, обвідна sin² з періодом 23), відстань ±30 %; segment `"front"/"zenith"/"back"` (tilt ≥ 110 / 70–110 / < 70); при 2 м/с покриває ~45 % сфери за 1 хв, ~90 % за 4 хв; швидкість серво при 2 м/с ≤ ~30 °/с. **`complex_front`** (`ComplexFrontTrajectory(ComplexTrajectory)`, лише `TILT_RANGE = (110, 178)`) — та сама траєкторія лише в передній півсфері: tilt 110–178° разом із петлями (70°…2° над горизонтом; 110° — межа `front` у complex, `pan_scale` = 1/cos 70° ≈ 2.9 ще не впирається в `PAN_TILT_COS_MIN`, φ_ref — завжди пара «спереду»), pan 5–175°, старт pan 90°, tilt ≈ 170°; segment завжди `"front"`; шлях у кутах коротший, тож τ іде швидше — середня лінійна швидкість та сама (перевірено: 2 / 4 / 6 / 10 м/с → 1.9 / 3.9 / 6.2 / 10.0 м/с на 12 м); макс. швидкість серво pan / tilt на 12 м: 2 м/с — 20 / 9 °/с, 6 м/с — 65 / 30 °/с, 10 м/с — 108 / 53 °/с (на 8 м і 10 м/с — 162 / 80 °/с, понад `MAX_SPEED_DEG_S = 150` ненадовго, як і в complex — 144 / 122); покриття передньої півсфери (|yaw| ≤ 85°, висота 2–70°, комірки ~5°) при 2 м/с — 33 % за 1 хв, 81 % за 4 хв; при 6 м/с — 73 % і 96 %. Перевірка на віртуальних серво (12 м, 40 с, `analysis.metrics` нової версії): ema 2 / 10 м/с — e 3.6 / 11.7°, pred_ang_kalman — 1.2 / 5.4°; ціль у кадрі 100 %, втрат 0, старт у кадрі, min tilt φ_ref 110.9°. `FigureEightTrajectory` — колишня complex: 3D-«вісімка» Ліссажу (азимут ±45°·sin θ, висота ±1.2 м·sin 2θ, відстань ±25 %·sin 3θ), лише основа C4/C5. `C1` — дуга на відстані `distance`, |yaw| ≤ 60° трикутною хвилею, ω = 10, 20, … 90 °/с по 6 с, далі цикл; `speed` не використовується; segment = ω (число). `C2` — гармонічно по азимуту (±40°) і висоті (±1.2 м) з різними періодами, `"harmonic"`. `C3` — ламана з 7 вершин з постійною швидкістю, різка зміна напрямку, `"leg<i>"`. `C4` — «вісімка» з зупинками: 3 с руху, 2 с стоїть, `"move"/"stop"`. `C5` — «вісімка», ціль зникає на 3–10 кадрів кожні 20–45 кадрів (розклад за номером кадру, seed 1), `"visible"/"hidden"`. Траєкторії на весь діапазон кутів (`_ServoSpace`: задані прямо в кутах серво `angles(τ) → (pan, tilt, множник відстані)`, точка — `servo_point(pan, tilt, dist)`; `height` не використовують): `sweep` — pan 5–175°, tilt 150–178°; `overhead` — tilt 178° → 90° (зеніт) → 20° (позаду), pan 60–120°; `dome` — Ліссажу pan 5–175° × tilt 20–178°; `random` — 14 випадкових точок (seed 7) по `FULL_PAN × FULL_TILT`, лінійно в кутах, segment `"wp<i>"`. Усі стартують біля домашньої позиції (pan 90°, tilt 164–178°; complex — 168°, complex_front — 170°). `reference_angles(pos)` → `(phi_ref_p, phi_ref_t)`: з двох пар кутів одного напряму — «спереду» `(yaw, pitch)` і «через зеніт» `(yaw + 180°, 180° − pitch)` — обирає ту, що в межах `PAN/TILT_MIN..MAX` (ціль позаду досяжна лише через зеніт); `reachable_range(traj)` — діапазон потрібних кутів.
- **`virtual_driver.py` — `VirtualServoDriver(ServoDriver)`.** `move_to` як у `SerialServoDriver`: округлення до цілих, без дублікатів, не частіше `SEND_INTERVAL_S` (`force=True` — одразу); `park` — повільний рух. Модель кожної осі у фоновому потоці 100 Гц (`VSERVO_*` у `settings.py`): транспортна затримка команди 30 мс → обмеження швидкості 250 °/с (park — 50 °/с) → інерція першого порядку τ = 50 мс → межі `config.PAN/TILT_MIN/MAX`; вимірювання = справжній кут + гаусів шум σ = 0.3°. Історія за `FEEDBACK_HISTORY_S`; `angles_at(t)` — виміряні кути (інтерполяція, за межами історії — крайнє значення, `None` після `close()` або якщо історія застаріла); `true_angles_at(t)` — справжні, без шуму. `calibrated = True`, `last_command` — остання надіслана команда.
- **`sim_camera.py` — `SimCamera(driver, scenario, params, home=SIM_HOME)`.** Duck-typing як `Camera`: `read()` тримає `params.fps` (30; якщо відстає більше ніж на кадр — не наздоганяє), `close()`. Кадр показує сцену в момент `t_display = t_cap − latency_s`: ціль у цей момент і орієнтацію камери з `driver.true_angles_at(t_display)` (якщо є), інакше `driver.angles_at`, інакше остання команда (`last_command` / `_last_sent` у `SerialServoDriver`), інакше `home`. Повертає `(frame, t_cap)`, `t_cap = clock.now()`. Сценарій стартує з першого `read()`. `scene_state()` — знімок для GUI: `t_scen`, `target_pos`, `visible`, `segment`, `cam_angles`, `trail` (слід за 6 с). `last_render_s` — тривалість рендеру. `SimParams` (frozen dataclass): `width, height, hfov_deg, fps, distance_m, speed_m_s, height_m, target_size_m, latency_s, speed_var`.
- **`overview.py`.** `OrbitCamera` — орбіта навколо фокуса (`orbit`, `zoom`, `shift`, пресети `back`/`top`/`side`). `OverviewRenderer.render(orbit, w, h, state)` — та сама сцена + установка з виміряними (або заданими) кутами, фрустум камери трекера синім каркасом, ціль (у 1.5 раза більша для наочності) з тінню і вертикальною лінією до землі, слід, лінії від центру обертання: зелена — оцінка фільтра (ширша, під низом), фіолетова — уставка, синя — вісь камери за виміряним кутом, червона — справжній напрям на ціль (поверх усіх). `estimate_direction(target_xy, cam_angles, w, h, hfov)` — Target предиктора в напрям у світі.

**Контракт з гілкою журналу/метрик (дотримуватися точно).**
- Годинник: усі часи — `clock.now()`.
- `SimCamera.last_truth` (dict, оновлюється в кожному `read()`): `t_display` (момент, який показує кадр, = `t_cap − latency_s`), `scen_frame` (номер кадру сценарію з 0), `x_screen_px`, `y_screen_px` (точна проєкція центру цілі на кадр трекера, px; `None`, якщо поза кадром), `phi_ref_p`, `phi_ref_t` (кути серво 0–180°, при яких ціль у центрі), `visible` (1/0; 0 у фазах зникнення C5 — ціль не намальовано), `segment` (мітка фази; для C1 — ω, °/с, число), `x_world`, `y_world`, `z_world` (м). Додатково: `t_cap`, `cam_pan`, `cam_tilt` (кути серво, з якими відрендерено кадр), `speed_m_s` (справжня швидкість цілі, м/с; є і в `truth.csv`).
- `VirtualServoDriver.move_to` повертає `(sent, t_sent, cmd_id)`, як `SerialServoDriver` (для `cmds.csv`; echo немає, тож `t_cmd_mcu` порожній).
- `VirtualServoDriver.sample_listener` — callable або `None` (за замовчуванням). Викликається на кожному кроці моделі (100 Гц) з dict: `t_mcu` (`None`), `t_pc_recv` (`clock.now()`), `t_mcu_pc` (= `t_pc_recv`), `theta_p_cmd`, `theta_t_cmd` (уставка, що вже дійшла до «MCU», тобто після транспортної затримки), `adc_p`, `adc_t` (`None`), `theta_p_meas`, `theta_t_meas`. Виклик у `try/except`: помилку слухача друкує один раз, потік живе далі.

### `gui.py` — графічний інтерфейс (PySide6)

- **`MainWindow`**: ліва панель (`QScrollArea`, `PANEL_WIDTH = 350` px, вертикальна смуга завжди; списки через `compact_combo` — вузькі, розкритий список на всю ширину пунктів, інакше найдовший пункт розпирав панель і поля обрізались; горизонтальна прокрутка заблокована — інакше після Старт/Стоп фокус підсував вміст убік; `_fit_panel_width` у `showEvent` розширює панель, якщо мінімум вмісту з системним шрифтом більший; довгі пояснення прапорців — у підказках, бо текст прапорця не переноситься): «Джерело відео» (Реальна камера / Симуляція (віртуальна камера) — за замовчуванням, індекс камери, «Затримка камери» `sp_cam_delay` — як `--camera-delay`, за замовчуванням `REAL_CAMERA_DELAY_S`, лише для реальної камери), «Сервоприводи (Arduino)» (лише справжні серво: COM-порт — редагований `QComboBox` зі `serial.tools.list_ports` і кнопкою ⟳, «Калібрувати при старті»), «Параметри симуляції» (роздільність 640×480 / 800×600 / 1280×720, сценарій (підказки `SCENARIO_TIPS`), швидкість 0.2–`MAX_SPEED_M_S = 30` м/с, відстань м, висота м, HFOV з підписом VFOV, розмір цілі м, «Зміна швидкості ±» `sp_speed_var` 0–100 % (→ `speed_var`, неактивна для C1), латентність мс; плашка сцени показує справжню швидкість цілі `v` і фазу), Старт/Стоп, рядок стану (`Ignored` по ширині — шлях прогону не розпирає панель). Вікно відкривається `show_fitted()`: `WINDOW_SIZE = 1440×860`, але не більше доступної площі екрана (на меншому за мінімум — розгорнуте); мінімум вікна ≈ 860×380. Параметри симуляції неактивні для реальної камери, усе — під час роботи. Кожне поле має підказку (`setToolTip`). Опис ліній легенди під сценою лишається. Праворуч: заголовок «Віртуальна сцена: супровід цілі поворотною камерою», `SceneView`, рядок-пояснення позначок. Темна тема — Fusion + `STYLE`.
- **`SceneView`**: зображення `OverviewRenderer` у розмір віджета (ширше `MAX_RENDER_WIDTH = 1400` — масштабується); поверх — плашка «t = … с» + режим + фаза/ω, наявність цілі, кадр/с (ліворуч угорі), легенда чотирьох ліній (праворуч унизу), кнопки «Ззаду», «Зверху», «Збоку», «+», «−» (ліворуч унизу). `layout_children` не дає їм перекриватися: легенда, що не вміщується поруч із кнопками, піднімається над ними; вставка — не нижче легенди і не ширша за `w − PLAQUE_MIN_W − 3·MARGIN` (менша за `INSET_MIN_H` ховається); плашка переносить рядки в межах місця ліворуч від вставки. Мінімум віджета 480×300. Миша: ЛКМ — орбіта, колесо — зум, ПКМ (або середня) — зсув фокуса.
- **`InsetView`** — «Кадр камери» вгорі праворуч (≈ 1/3 ширини, синя заокруглена рамка, вкладка-підпис): кадр трекера з `draw_overlay`; клік — збільшити до ≈ 0.62 ширини і назад.
- **Як у `main.py`:** `MainWindow.options()` збирає `PipelineOptions` з панелі (той самий `build_pipeline`, тож затримка камери, фільтр глітчів, світло, слабкі детекції і домашня позиція зі скетча діють і в GUI). Група «Конвеєр»: детектор і прогноз (без `HIDDEN_DETECTORS`/`HIDDEN_PREDICTORS` — усе про людей і обличчя), горизонт, «IMM: модель маневру» `ch_imm` (`imm`, лише TA-IMM-FF); `predictor_params()` передає лише параметри, які приймає конструктор обраного предиктора (`inspect.signature(PREDICTORS.factory(...))`). Вибору цілі в GUI немає — `selector="primary"`. (До 01.12.2026 тут були ще «Вибір цілі», «Вимірювання цілі», «Утримувати людину», «Шум рамки».) `pipeline_warning` попереджає про затримку камери < 100 мс. Рядок стану під час роботи: «Працює · затримка камери N мс · запис: …». `draw_overlay(..., ctx=)`: слабка детекція — помаранчева рамка з `weak <conf>`, після зміни світла — напис `light change (luma N) - holding target` (латиницею: у шрифтах Hershey немає кирилиці); так само у вікні `main.py`.
- **`PipelineWorker(QObject)`**: `build_pipeline` → (якщо `log_dir`, тобто прапорець «Записувати прогін у runs/» `ch_log`, увімкнений за замовчуванням) `run_config(..., note="gui")` + `start_run_logging` → `pipeline.home(details="старт")` → `pipeline.run(stop_event, on_frame)` у `threading.Thread`; у `finally` — як у `main.py`: `pipeline.home(wait=False)`, `finish_run_logging`, `driver.close()`, `camera.close()`. Шлях прогону показується в рядку стану під час роботи і після зупинки. Сигнали `frame_ready(dict)` (стан кадру + `overlay`, `scene` (`scene_state()` або `None`), `meas_scene` — `driver.angles_at(t_display)` (для реальної камери — зараз), `frame_angles` — кути, з якими знято кадр, `frame_size`, `hfov`, `fps`), `status(str)`, `finished(str помилки)`. GUI-таймер 33 мс перемальовує сцену, лише якщо прийшов новий кадр або змінився вигляд. До старту — попередній перегляд: установка в `SIM_HOME`, ціль у t = 0 і її шлях за 4 с.
- Режим реальної камери: вставка — живе відео, сцена — установка з поточними кутами (без цілі), зелена лінія — оцінка фільтра з `config.CAMERA_HFOV_DEG`.

### Прогноз руху (`tracker/prediction/`, `docs/PREDICTION.md`)

- **Режим × фільтр.** `filters/`: `StateFilter` (ABC) для z = (z1, z2): `update(z, t, r_scale=None)`, `coast(t)`, `predict(t_future)`, `position`, `velocity`, `reset()`; реєстр `FILTERS`. `EmaFilter(alpha)` — без швидкості; `AlphaBetaFilter(alpha, beta=None, q=None, r=None)` — змінний dt, β за Бенедиктом–Борднером, з `q`/`r` — коефіцієнти Калати (= усталений Калман); `KalmanCVFilter(q, r, v0)` — модель CV з дискретним білим шумом прискорення, дві незалежні осі.
- **`FilteredPredictor(Predictor)`** (`modes.py`): параметри `max_missed`, `max_horizon_s`, `max_shift_deg`, `gate_deg`, `camera_delay_s`, решта `**filter_params` — фільтру. Вимірювання подається з моментом `t_cap − CAMERA_DELAY_S`, прогноз — на `t_cap + h` (`h = ctx.horizon_s`), зсув від поточної оцінки ≤ `max_shift_deg`. Пропуск детекції → `coast` до `max_missed` кадрів, далі `reset` і подія `pred_reset`; стрибок нев'язки > `gate_deg` або зміна `track_id` → перезапуск. Атрибути `omega`, `phi_pred` після кожного `update`.
  - `PredAngPredictor` (`pred_ang`): z = φ = `absolute_angles(u, v, ctx.angles)`, `r_scale = (pan_scale(θ_t)², 1)`, прогноз обмежено межами серво, Target = `absolute_to_pixel(φ_pred, θ)` — регулятор без змін.
  - `PredImgPredictor` (`pred_img`): фільтр у пікселях (в кутових одиницях), наївний: рух камери сприймається як рух цілі.
  - `register_mode(mode, клас, title, tip)` реєструє `<mode>_<фільтр>` для кожного фільтра з `FILTERS`: `pred_img_ema/ab/kalman`, `pred_ang_ema/ab/kalman`. Новий фільтр — файл у `filters/`, і він з'являється в усіх режимах.
- `horizon.recommended_horizon(runs_dir)` — `--horizon auto` з `runs/_latency/latency.json`.
- `experiments.py`: `PRED_FILTER = "kalman"`, `--pred-filter` — фільтр для `pred_img` і розгортки горизонту `pred_ang`; `reactive` завжди з `ema`. `analysis/stats.py`: `_main_filter` — H1–H4 беруть фільтр розгортки горизонту, не змішують фільтри.

### TA-IMM-FF — власний метод компенсації затримки (`tracker/prediction/taimm/`, `docs/LATENCY_COMPENSATION.md`)

Часоузгоджений IMM-предиктор із самокалібруванням затримок і прямим зв'язком за швидкістю цілі; реєстр `taimm` (`mode="pred_ang"`, `filter="taimm"`). Прогноз абсолютного кута φ = θ̄(t_cap − τ̂_cam) + (α, β) у шкалі часу подій (θ̄ — історія `ctx.theta_at` = `driver.angles_at`, передискретизована на 5 мс і згладжена); онлайн-оцінка затримки камери τ_cam (мінімум «шорсткості» φ_d по сітці d 0–250 мс, `delays.CameraDelayEstimator`) і запізнення приводу L (min Var[θ − u(t−L)], `ActuatorLagEstimator`); адаптивний горизонт t* = t_now + L̂; IMM CV + Зінгер (`imm.AxisImm`, дискретизація Ван Лоана) з R = R₀ + (σ_τ·θ̇)² і «обережним стартом» σ_τ0 до збіжності τ̂_cam; обмеження випередження `lead_fov`; ведення наосліп `coast_s`; прямий зв'язок за ω̂. Виставляє `omega` = ω̂(t*), `phi_pred` = φ̂(t_cap + horizon_s) (тобто `--horizon` задає лише момент для `pred_err_rms`), атрибут `diag`, події `latency_estimate` (раз на 5 с) і `track_reinit`. ≈ 2 мс на кадр. Параметри — група `TAIMM_*` у кінці `config.py`, `--predictor-param` (align, lag, imm, ff, horizon=число — фіксований горизонт від t_cap, sigma_tau…), `--filter-q/-r` → q_cv / r. Стійкість — `analysis/latency_stability.py` (критична похибка прив'язки: реактивний 190 мс, прогноз 90 мс, маневрова модель 48 мс).
- **Прямий зв'язок у регуляторі.** `Target` має необов'язкові поля `omega_p`, `omega_t` (°/с, шкала серво) і `ff_gain`. `controller.feedforward(target)` = k_ff·ω додається до швидкості повороту (діє і в мертвій зоні); k_ff = `target.ff_gain` або `config.FF_GAIN` (= 0 — інші режими без змін). `FrameContext.theta_at` = `driver.angles_at` (передає `TrackingPipeline.context()`).

### Детекція людей (`tracker/detection/`, `docs/DETECTION.md`)

Лише реальна камера (усі детектори людей і облич `sim_ok=False`; GUI в симуляції попереджає). **Обличчя** (`yunet_face`, `face.py`, нащадок `NNDetector`, `names=("face",)`): YuNet з байтів (`FaceDetectorYN.create("onnx", buf, …)` — кирилиця в шляху), вхід зменшується до `input_width=320` (5–7 мс), `conf=0.6`, `conf_low=0.3`, `nms=0.3`, `pad` (розширення рамки), `last_landmarks` (5 точок); предиктор `box` для `label="face"` наводить на центр рамки (`BOX_AIM_FRAC`); предиктори для `label="face"`/`"person"` використовують вимірювальний фронтенд (`measure.py`). Синтетична перевірка (тіло vs обличчя, `docs/DETECTION.md`): голова в кадрі 0.89 → 1.00, втрат 1/хв → 0, похибка 13.9° → 4.7°. `_nn.py` (не плагін — модуль на `_`): `NNDetector(Detector)` — нащадок реалізує `_infer(frame) -> (xyxy, score, cls)`, база робить `conf`, `classes` (номери/назви/рядок "0,2"), `max_det`, `aim` ("center" | "upper" — верхні `upper_frac = 0.4` рамки), `Detection(..., confidence, label=назва класу)`, `warmup()`, `last_infer_s`; утиліти `letterbox/unletterbox`, `decode_yolo` (v5, v8/11 84×8400, end-to-end YOLO26), `decode_yolox`, `nms`, `torch_device("auto")`, `onnx_net` (читає байти: cv2 у Windows не відкриває кириличні шляхи), `resolve_model` (ім'я без теки → `models/`), `COCO_CLASSES`. Детектори: `yolo_person` / `yolo_coco` (`model=yolo11n.pt`, `backend` auto|ultralytics|onnx, `conf=0.4`, `iou=0.5`, `imgsz=640`, `device=auto`; torch/ultralytics імпортуються лише в конструкторі), `yolox_person` (Megvii YOLOX ONNX, Apache-2.0, без torch), `hog_person` (у OpenCV 5.0 pip немає `HOGDescriptor` → у списку «недоступний»; потрібен opencv-contrib-python). Ліцензія Ultralytics (код і ваги) — AGPL-3.0. Заміри під навантаженим CPU: YOLO11n на GPU 26–45 мс, YOLOX-Nano на CPU 41–114 мс, ONNX YOLO11n через cv2.dnn 240–508 мс.

### Пам'ять про об'єкт (`tracker/selection/memory.py`, `docs/MEMORY.md`)

Селектор `memory` супроводжує ПЕРШИЙ зафіксований об'єкт серед кількох. Автомат `state`: `SEARCH → TENTATIVE` (кандидати зі своїми фільтрами; до захоплення повертає провідного кандидата, `track_id = 0`) `→ LOCKED` (зіставлено `MEMORY_CONFIRM_FRAMES = 5` кадрів поспіль; `track_id = 1, 2, …`) `⇄ LOST` (`MEMORY_LOST_FRAMES = 3` кадри без пари; повертає `None` — камера стоїть, на інші об'єкти не перемикається) `→` повторна ідентифікація або після `MEMORY_TIMEOUT_S = 3` с політика `after_timeout`: `keep` (за замовч.) / `reacquire` (`track_released`, знову SEARCH). Модель цілі: `_CVKalman` по pan/tilt в абсолютних кутах φ = θ + (α, β) (дисперсії pan × `pan_scale²`, під час LOST швидкість затухає `MEMORY_VEL_TAU_S`); кутові ширина/висота рамки (EMA в log); вигляд — 2D H-S гістограма 16×8 з ядром Єпанечникова, відстань Бхаттачар'ї. Зіставлення: лише той самий `Detection.label`; строб Махаланобіса `d² ≤ 13.8` або ≤ 1.5° (у LOST радіус `min(1.5 + 30·t_lost, 25)°`), розмір ≤ ×2, вигляд ≤ 0.6 (LOST ≤ 0.4); вартість `w_pos·c_pos + w_size·c_size + w_app·c_app`. Злиття рамок (ширина/висота > ×1.35 моделі): детекція повертається, фільтр не оновлюється (до 0.5 с). Принцип виключення: інші детекції ведуться простими CV-фільтрами, і ту, яку краще пояснює об'єкт, що був у кадрі одночасно з ціллю, ціль не забирає. Події: `track_locked`, `track_lost`, `track_reidentified`, `switch_rejected`, `track_released`. Параметри — група `MEMORY_*` у `config.py`, `--selector memory --selector-param ключ=значення`.
- **Відволікачі в симуляції (прибрано 01.12.2026, останній коміт з ними — `63345be`; опис для відтворення експериментів `docs/MEMORY.md`):** `SimParams.distractors` (0–`MAX_DISTRACTORS = 8`), `SimParams.distractor_seed` (None — фіксований набір), `--distractors N`, `--distractor-seed S`, GUI «Відволікачі» + «Розстановка» + «Seed»; `trajectory.DistractorSpec`/`DISTRACTOR_SPECS`/`distractor_specs`/`random_distractor_specs`/`make_distractors(..., seed)`. Фіксований набір: 1 — дзеркальний, перетинає ціль, як ціль на вигляд; 2 — та сама траєкторія на 2 с позаду, відтінок crimson; 3 — дзеркальний зі зсувом 4 с, ближче; 4–8 — випадкові з seed 0. Випадкові (seed): поведінки `cross` (назустріч), `follow` (слідом/попереду 1–3.5 с), `hover` (зависає біля точки шляху цілі, `DistractorSpec.hover`), `own` (власний шлях іншого сценарію тієї самої родини, `base`); розмір ×0.8–1.25, відтінки red/crimson/scarlet/maroon (`scene.DISTRACTOR_COLORS`, усі в `RED_HSV_RANGES` і після затінення), третина блимає (`on_s`/`off_s`); генерується завжди 8, береться перші N — більше N з тим самим seed додає нових, не змінюючи попередніх. З'являються з 1.5 с по черзі, на першому кадрі в полі зору лише ціль; z ≥ 1 м. `DistractorSpec.describe()` — опис для підказки GUI. `last_truth`/`truth.csv` — `d1_x_px … d8_y_px`; оглядова сцена малює їх. Перевірка (complex, 30 с, 8 випадкових, seed 5, віртуальні серво): `primary` — основна ціль 26 % кадрів, 80 перескоків; `memory` — 98 %, 0 перескоків.
- **Метрики:** `analysis/identity.py` (з `run_metrics` у try): `wrong_target_ratio`, `id_switches` (за еталоном), `main_selected_ratio`, `track_id_changes`, `lock_time_s`, `n_track_*`, `n_switch_rejected` (`docs/METRICS.md`, розділ 5, «Ідентичність цілі»).

### Переглядач прогонів (`viewer.py`, `viewer/`, `analysis/export.py`, `docs/VIEWER.md`)

Дерево `RunTree` (`analysis.runinfo.scan_runs`: прогін — папка з `config.json`, серія — папка з прогонами, до 4 рівнів) з пошуком і фільтрами. Вкладки «Підсумок» (`METRIC_INFO`), «Графіки» (`charts.RUN_PLOTS`; події, фази `truth.segment`), «Таблиці» (`DataFrameModel` сортує й фільтрує numpy-масивами), «Порівняння», «Серія» (`_report/` або «Порахувати зараз»). `load_run_data` бере `summary.json`, якщо він не старший за файли прогону, інакше `run_metrics`; помилки показуються червоним рядком; переглядач нічого не пише в папки прогонів. `analysis/export.py`: заморожений заголовок, автофільтр, автоширина, формати; > 1 048 575 рядків — аркуші «назва (2)»…; дані пишуться прямо в XML аркуша (~270 тис. клітинок/с). Нова метрика — рядок у `METRIC_INFO` (`analysis/runinfo.py`).

## Послідовність роботи

**Запуск** (`build_pipeline`, далі `main.py`).
0. Симуляція: `settings.apply_camera_config(...)` — роздільність і FOV віртуальної камери в `config`.
1. Реальна камера: створюється `Camera`.
2. Драйвер. `SerialServoDriver`: відкриття порту → Arduino перезавантажується → очікування `READY` → `F1`. Або `VirtualServoDriver(home=SIM_HOME)` — потік моделі стартує одразу.
3. Симуляція: `SimCamera(driver, scenario, params)`.
4. Створюються детектор, селектор і предиктор з реєстрів, `PanTiltController(driver, frame_size, home)`.
5. Якщо `--calibrate` — `driver.calibrate()`. Якщо калібрування немає — повідомлення, далі робота без зворотного зв'язку.
6. Без `--no-log` (або з прапорцем у GUI): `run_config` + `start_run_logging` — `RunLogger` (папка прогону, `config.json` зі знімком `config` уже з параметрами віртуальної камери) і `TrackingRecorder`, який підписується на слухачі драйвера (`servo.csv` пишеться з цього моменту) і пише подію `mode_switch`.
7. `pipeline.home(details="старт")` → подія `home` і `controller.home()`: надсилає `P<home>#id` (реальна камера — домашня позиція скетча з `READY`, зараз `"P90,150"`; симуляція — `"P90,180"`) і чекає, поки серво доїдуть (не довше `HOME_TIMEOUT_S`). Скетч на старті вже сам повільно їде додому від виміряного положення.

**Цикл обробки кадру** (`TrackingPipeline.step`, викликається з `run`; до `--duration`, `stop_event` або `q`).
1. `camera.read()` → `frame, t_cap`. Якщо кадру немає — `recorder.frame_dropped(t_cap)`, `None` (у `run` — `continue`).
2. `t_det_start`, `ctx = context(frame, t_cap)` (θ на `t_cap − CAMERA_DELAY_S`), `detector.detect(frame, t_cap)` → `detections`, `selector.select(detections, frame, t_cap, ctx)` → `detection`, `t_det_end`.
3. `predictor.update(detection, t_cap, ctx)` → `target`, `t_est_end`.
4. `controller.update(target, t_cap)` → `pan, tilt`, усередині — `t_cmd_ready` і `driver.move_to` (→ `controller.last_send`).
5. Якщо є `recorder`: `recorder.record(times, detections, detection, target, predictor, controller)` — рядок `frames.csv`, `cmds.csv`, `truth.csv` (з `camera.last_truth`), події.
6. `on_frame(state)`: у `main.py` — `draw_overlay` (на копії) → `cv2.imshow`, клавіша `q` — вихід; у GUI — сигнал `frame_ready`.

**Завершення** (блок `finally`, виконується також після помилки; у GUI — те саме в `PipelineWorker`): друк кадр/с → `pipeline.home(wait=False, details="вихід")` (подія `home`; повільно, Arduino доїжджає вже після закриття порту) → `finish_run_logging(pipeline, logger)` (`recorder.close()` — підсумки, `logger.close()` — дописує черги і `runtime.json`) → `driver.close()` → `camera.close()` → `cv2.destroyAllWindows()`.

## Взаємодія Python ↔ Arduino (C++)

**Канал:** USB-Serial, 115200 бод, текстовий протокол, кожне повідомлення — рядок, що закінчується `\n`.

ПК → Arduino:

| Команда | Дія на Arduino | Чи використовує Python |
|---|---|---|
| `<pan>,<tilt>\n`, напр. `95,120\n` | задати цільові кути (з обмеженням меж), швидкий рух | так, основна команда (завжди з міткою `#id`) |
| `<pan>,<tilt>#<id>\n`, `P…#<id>\n` | те саме + одразу після розбору відповідь `E <id> <micros>` (echo) | так, для τ_tx у `cmds.csv` |
| `T<seq>\n` | відповідь `T <seq> <micros>` | так, синхронізація часу (`ClockSync`) |
| `P<pan>,<tilt>\n` | те саме, повільний рух (`PARK_DELAY_MS`) | `park()` → `home()` |
| `F1\n` / `F0\n` | увімкнути / вимкнути потік виміряних кутів | `F1` на старті |
| `K\n` або `k\n` | калібрування потенціометрів (блокує скетч ~10–20 с) | `--calibrate` |
| `C\n` або `c\n` | ціль = домашня позиція, повільно | ні (`home()` надсилає `P<HOME>#id`) |
| `?\n` | друкує `PAN=… TILT=…` (задані) і виміряні кути | ні |

Arduino → ПК (розбирає `SerialServoDriver._handle_line`):

| Рядок | Коли |
|---|---|
| `READY CAL=1 PAN=0-180 TILT=15-180 HOME=90,150` | наприкінці `setup()`; `CAL` — чи є калібрування в EEPROM, далі межі кутів і домашня позиція зі скетча (її використовує Python з реальною камерою) |
| `A <t_us>,<adc_p>,<adc_t>,<cmd_p>,<cmd_t>,<pan>,<tilt>`, напр. `A 51234567,306.4,483.2,90,5,93.4,88.0` | раз на `FEEDBACK_PERIOD_MS = 10` мс після `F1`; `t_us` — `micros()` у середині читання АЦП, `cmd` — `currentPan/Tilt`, кути `nan` без калібрування. Драйвер розуміє і старий `A <pan>,<tilt>` |
| `T <seq> <micros>` | відповідь на `T<seq>` |
| `E <id> <micros>` | echo команди з міткою `#id` |
| `CAL OK` / `CAL FAIL` | наприкінці калібрування |
| інші | повідомлення для людини, Python лише друкує їх |

**Хто за що відповідає:**

| Функція | Python | Arduino |
|---|---|---|
| Розрахунок кутів | `PanTiltController` | — |
| Обмеження швидкості | `MAX_SPEED_DEG_S = 150 °/с` | 1° кожні 4 мс ≈ 250 °/с |
| Межі кутів | `config.PAN/TILT_MIN/MAX` | `constrain()` — головна перевірка; межі надсилаються в `READY` |
| Старт без ривка | — | читає потенціометри до `attach()` |
| Частота надсилання | раз на ≥ 30 мс, без повторів | — |
| Плавність руху | — | наближення до цілі по 1° |
| Генерація ШІМ | — | бібліотека `Servo`, імпульс 500–2500 мкс |
| Вимірювання кута | `angles_at(t)` — інтерполяція на момент кадру | АЦП A0/A1, 8 відліків, калібрування → градуси |
| Компенсація затримки | регулятор зі зворотним зв'язком | — |
| Час | `clock.now()`; `ClockSync` переводить `micros()` у час ПК | `micros()` у рядках `A`, `T`, `E` |
| Логування | `tracker/runlog` → `runs/<run_id>/` | — |

**Скетч `pan_tilt_control.ino`:**
- Константи: межі `PAN_MIN/MAX = 0/180`, `TILT_MIN/MAX = 15/180`, `HOME_PAN/TILT = 90/150` (джерело домашньої позиції для Python), `STEP_DELAY_MS = 4` (трекінг), `PARK_DELAY_MS = 20` (≈ 50°/с, паркування і калібрування), `START_TOLERANCE_DEG = 90`.
- Глобальні змінні: `currentPan/Tilt` — кут, на який серво зараз виставлено; `targetPan/Tilt` — цільовий кут; `slowMove` — рух зі швидкістю паркування; `inputBuffer` (`String`) — символи поточної команди; `cal` (`CalData`: `magic`, `angle[2][7]` і `raw[2][7]` — кути точок калібрування і показ АЦП у них для pan і tilt), `calibrated`, `streamFeedback`.
- Показ потенціометра однаковий для серво під керуванням і відпущеного (перевірено: різниця ≤ 0.4 відліку), тому `startAngle()` до `attach()` і режим `m` використовують ту саму таблицю. Виміряно ~2.08 відліку АЦП на градус, показ спадає з ростом кута (45° ≈ 400, 135° ≈ 210).
- `setup()`: `Serial.begin(115200)`; `loadCal()` з EEPROM; якщо калібрування є — `startAngle()` для кожної осі: виміряний кут, обмежений межами — якщо вал за межами, серво стрибає лише до найближчої межі (якщо він далі ніж `START_TOLERANCE_DEG = 90` від меж — HOME, напр. серво без живлення дає АЦП ≈ 0). `write(start)` викликається до `attach()`, щоб перший імпульс одразу вів у цей кут без ривка через 1500 мкс; `attach(pin, 500, 2500)` розширює діапазон імпульсу. Далі ціль = HOME з `slowMove = true`, вітальний рядок і `READY CAL=… PAN=…-… TILT=…-… HOME=…,…`. `delay(1000)` прибрано: Python сам чекає, поки серво доїдуть.
- `loop()`: викликає `readSerialCommands()`, `stepTowardsTarget()` і `sendFeedback()`. Цикл не блокується (крім калібрування).
- `readSerialCommands()`: збирає символи до `\n`, пропускає `\r`, викликає `processLine()`.
- `processLine(line)`: `trim()`; розпізнає `C/c`, `?`, `K/k`, `F1`, `F0`; `T<seq>` → `T <seq> <micros>`; якщо є `#`, одразу друкує `E <id> <micros>` і відкидає мітку; префікс `P/p` → `slowMove = true`, інакше `false`; для `a,b` — `toInt()` обох частин і `constrain()` у межах; рядок без коми ігнорується.
- `stepTowardsTarget()`: не частіше ніж раз на `STEP_DELAY_MS` (або `PARK_DELAY_MS`, якщо `slowMove`) зсуває кожну вісь на `STEP_SIZE = 1°` у бік цілі і викликає `servo.write()`. Таймінг через `millis()`.
- `sendFeedback()`: якщо `streamFeedback`, раз на `FEEDBACK_PERIOD_MS = 10` мс читає обидва канали (`readRaw`: одне холосте читання після перемикання каналу АЦП + усереднення 8 відліків, ≈ 1 мс на вісь), час — середина читання за `micros()`, переводить у градуси (`rawToAngle`: кусково-лінійна інтерполяція за 7 точками `cal.angle`/`cal.raw`, за межами — екстраполяція крайнім відрізком; без калібрування — `nan`) і друкує `A t_us,adc_p,adc_t,currentPan,currentTilt,pan,tilt` (АЦП і кути з одним знаком після коми). Рядок ~45 байт, ~40 % пропускної здатності 115200 бод.
- `calibrate()`: `calibrateAxis` спершу для pan, потім для tilt (друга вісь стоїть). Для осі: повільно (`moveAxisBlocking`, `PARK_DELAY_MS`) у 7 точок рівномірно від `MIN` до `MAX`, після паузи 600 мс усереднює 64 відліки АЦП. Наприкінці повертає вісь у HOME. Помилка, якщо діапазон АЦП < 50 (якщо при цьому змінився показ іншої осі > 50 — повідомлення про переплутані A0/A1) або будь-який відрізок не в той бік чи коротший за 30 % середнього (серво уперлося). Успіх → запис у EEPROM з `CAL_MAGIC = 0x50544604` (старі формати не завантажуються; дані після `raw` від попередньої версії ігноруються). Невдача → `calibrated = false` до перезавантаження. Наприкінці `CAL OK`/`CAL FAIL`.

**Скетч `servo_sweep_test_dual.ino`** — незалежна перевірка живлення, підключення і механіки. З Python не взаємодіє. Обидва серво синхронно проходять `MIN → MAX → MIN` (ті самі межі, що й у робочому скетчі) за 101 крок через `map()`, з паузою 15 мс (≈ 1.5 с в один бік). Використовує стандартні межі імпульсу `attach()`.

**Скетч `servo_feedback_test.ino`** — діагностика потенціометрів через Serial Monitor, з Python не взаємодіє. Адаптований під дві осі код користувача: `a` — перемкнути активну вісь, `c` — калібрування обох осей (той самий алгоритм, що й у робочому скетчі), `l` — живий показ кута і швидкості, `m` — відпустити серво (крутити рукою; так шукають упори кронштейна), `p` — Serial Plotter (обидві осі), `s` — розгортка «команда vs виміряно» в межах осі з кроком 10°, `t` — ступінчаста реакція від `MIN` на `min(90°, MAX − MIN)` (єдиний рух стрибком; затримка початку руху, час встановлення ±3° — корисно для оцінки затримки системи), число — плавно повернути активну вісь (обмежено межами). Без калібрування `l/m/p` показують сирий АЦП. Усі рухи плавні (`MOVE_DELAY_MS = 20`); `attachServo` вмикає серво у виміряному куті (`startAngle`), тому після ручного режиму і на старті ривка немає. Межі, HOME, формат `CalData` і `CAL_MAGIC` спільні з `pan_tilt_control.ino`. Серво керуються `write()` після `attach(pin, 500, 2500)`, як і в робочому скетчі.

**Налаштування, задані в обох мовах:** межі кутів є і в `config.py`, і в обох `.ino` (робочий скетч надсилає межі в `READY`, драйвер попереджає про розбіжність). `HOME_PAN/HOME_TILT` — головні в `pan_tilt_control.ino` (надсилаються в `READY`), у `config.py` — запасні; у `servo_feedback_test.ino` HOME_TILT = 180 (не синхронізовано). Так само `FEEDBACK_PERIOD_MS` у скетчі пов'язаний з `FEEDBACK_TIMEOUT_S` у `config.py` (таймаут має бути в кілька разів більшим за період). Формат `CalData` спільний для двох скетчів. Синхронізуються вручну; після зміни скетч треба заново залити на плату.

## Затримка системи

Затримку від зйомки до руху серво оцінено в ~0.2–0.3 с. Затримка самої камери (кадр знято раніше, ніж отримано) за живими прогонами ≈ 160 мс (130–240), `REAL_CAMERA_DELAY_S`; `build_pipeline` ставить її в `CAMERA_DELAY_S` для реальної камери (`--camera-delay` перевизначає), для симуляції — 0.05 з `config.py`. Вона складається з таких частин: буфер і експозиція камери, обробка кадру, очікування `SEND_INTERVAL_S` (до 30 мс), передача по Serial (≈ 1 мс на команду), поступовий рух на Arduino, інерція MG995. Без зворотного зв'язку через цю затримку діє обмеження `TRACK_GAIN · затримка < ~0.5`. Якщо його порушити, камера проскакує центр і розгойдується. Тому `SEND_INTERVAL_S` збільшувати не можна. Зі зворотним зв'язком затримка в контур майже не входить (лише похибка синхронізації кадру й вимірювання, яку задає `CAMERA_DELAY_S`), тому `FB_TRACK_GAIN` більший. Запізнення камери відносно рухомої цілі компенсує прогноз `pred_ang` (`docs/PREDICTION.md`) і власний метод TA-IMM-FF (`docs/LATENCY_COMPENSATION.md`), який ще й оцінює затримку камери онлайн. Він повинен рахувати швидкість в абсолютних кутах (кут серво в момент зйомки плюс зміщення в кадрі), а не в пікселях: поворот самої камери зсуває об'єкт у кадрі. Виміряний кут на момент кадру дає `driver.angles_at(ts − CAMERA_DELAY_S)`; щоб предиктор не залежав від драйвера, цей кут варто передавати йому ззовні (напр. полем у `Detection` або окремим аргументом). Ступінчасту реакцію серво можна виміряти командою `t` у `servo_feedback_test.ino` або, з логом і статистикою, `identify.py step`. Складові затримки (τ_cap, τ_det, τ_proc, τ_tx, τ_act) і τ_Σ тепер вимірюються (`identify.py`, `analyze.py latency`), див. `docs/METRICS.md`, розділ 4.

## Логування, затримка і метрики

Повний опис — `docs/METRICS.md` (файли прогону з кожною колонкою, формули, функції, гіпотези). Коротко:
- **Прогін** `runs/<run_id>/`: `config.json` (параметри, git hash, знімок `config`), `frames.csv` (кадр: мітки `t_cap…t_cmd_sent`, детекція, `α/β`, `θ` на `t_cap − CAMERA_DELAY_S`, `φ = θ + α`, `omega/phi_pred` з атрибутів предиктора, команда), `servo.csv` (кожен рядок `A`), `truth.csv` (`camera.last_truth` — лише симуляція), `events.csv`, `cmds.csv` (команда + `t_cmd_mcu` з echo), `runtime.json`.
- **Нові предиктори** для логування мають лише виставляти атрибути `omega = (ω_p, ω_t)` і `phi_pred = (φ_p, φ_t)`; нові режими і фільтри треба додати в `IMPLEMENTED_MODES/FILTERS` у `main.py`.
- **Контракт з гілкою симуляції** (`feature/simulation-gui`): джерело кадрів з атрибутом `last_truth` (ключі `TRUTH_FIELDS`, `phi_ref` у шкалі серво, `segment` = ω для С1, `move/stop` для С4), віртуальний драйвер з `sample_listener`, назви сценаріїв `complex`, `C1…C5`.
- **Аналіз**: `analysis/metrics.py` (e = ∠(dir φ_ref(t_cap), dir θ(t_cap)) — кутова відстань по сфері, θ по `servo.csv`; складові в кадрі e_x = atan2(a·r, a·d), e_y = atan2(a·u, a·d); ціль у кадрі — `truth.csv: x_screen_px` кадру, без нього |e_x| ≤ HFOV/2 і |e_y| ≤ VFOV/2; втрати лише на кадрах з `visible = 1`; з 02.12.2026, до того — різниця кутів серво по осях, хибна біля зеніту й позаду), `analysis/latency.py` (τ_Σ бутстрепом, рекомендований горизонт = mean), `analysis/stats.py` (групи з 95 % CI, парний Вілкоксон за `repeat`, H1–H4).

## Відомі обмеження (не виправлено)

- **Порожня або нечислова половина команди дає 0°.** `toInt()` повертає 0 для порожнього чи нечислового рядка, тому `"95,\n"` або спотворений байт після коми відправить серво в 0°.
- **Немає підтвердження прийому команд і контрольної суми.** Готовність Arduino перевіряється рядком `READY`, але якщо його немає, драйвер лише друкує попередження і працює далі.
- **Регулятор бере час вимірювання кута за часом отримання рядка на ПК**, без урахування усереднення АЦП і затримки USB (кілька мс); рядки з одного блоку `read()` отримують однаковий час. Точний час (`micros()` → `t_mcu_pc`) є лише в `servo.csv` і використовується аналізом, `angles_at` його не використовує, щоб не змінювати налаштований `CAMERA_DELAY_S`.
- **`--scenario` у `main.py` без гілки симуляції — лише мітка** в `config.json`; сценарії рухає симуляція.
- **τ_cap з `identify.py flash` включає затримку монітора**, а `t_flash` — момент передачі кадру віконній системі, не появи на екрані.
- **Затримка камери оцінена лише за 7 прогонами однієї камери** (`analyze.py camdelay`, 130–240 мс, взято 160). Залежить від експозиції (світла) і драйвера; онлайн-оцінка `taimm` на установці не збігалась (`contrast=0.00`).
- **Під час калібрування (`K`) скетч заблокований ~10–20 с** і не приймає команд.
- **Сміття і спотворений `READY` на старті порту** (01.12.2026, після `identify.py` і повторного відкриття COM3): тисячі хвостів рядків `A` і вітальний рядок, обірваний ~12 разів поспіль (схоже на кілька перезапусків Arduino підряд). Причина на боці плати/USB-моста не з'ясована; драйвер тепер стійкий до цього (див. `SerialServoDriver`). Серія тесту GUI `runs/test_20261201-213354` записана до виправлення: `t_mcu_pc` і `t_cmd_mcu` у ній хибні, поки не виконано `tools/resync_servo_time.py`.
- **Метрики беруть сирий `theta_*_meas` з `servo.csv`, а не відфільтрований `theta_*_filt`:** глітч потенціометра дає викид `e_max` (напр. 115° → 40° → 119° за 30 мс) і розбіжність геометричної `in_fov` з правдою кадру (`fov_ratio_geom` 0.91 при `fov_ratio` 0.999 у прогоні 006 серії `test_20261202-002647`); `fov_ratio` від цього не залежить (береться з `truth.csv`).
- **Метрики прогонів до 02.12.2026 пораховано старими формулами** (різниця кутів серво): `summary.csv` тесту GUI, `results.csv`, `summary.json` треба перерахувати (`analyze.py summary|all|run`; переглядач сам не бере кешу без `metrics_version = 2`). Серію `runs/test_20261201-213354` (C1) — лише після `tools/resync_servo_time.py` (станом на 02.12.2026 не застосовано).
- **Невдале калібрування (`CAL FAIL`) вимикає зворотний зв'язок до перезавантаження,** хоча в EEPROM лишається попереднє вдале.
- **Без калібрування серво на старті стрибають у HOME:** положення вала невідоме. Те саме, якщо живлення серво ввімкнули після USB (потенціометри без живлення).
- **Механіка (від користувача, 22.10.2026):** кронштейн обертається на 360° без упорів. Домашнє положення: pan — камера прямо, рух ±90°; tilt — камера внизу біля стіни, рух лише вгору до 180°. З ростом кута tilt камера йде вгору (стіна була на −26° шкали серво, а 45–135° проходились вільно). Шкала серво — лише 0–180°, тому домашнє положення задається перевстановленням качалки на шліцах (крок ~14°), а точні `HOME`/межі — вимірюванням у режимі `m`. Значення 90/5 і межі за замовчуванням — до цього вимірювання. З 29.11.2026 (рішення користувача) домашня позиція — pan 90°, tilt 180° (камера прямо вперед на горизонт, на верхній межі tilt); потім користувач змінив `HOME_TILT` у `pan_tilt_control.ino` на 150 і попросив, щоб камера на старті стояла саме в домашній позиції скетча — тому Python бере її з `READY`. `TILT_LEVEL_DEG` лишився 180.
- **Захист від хибного зворотного зв'язку не ловить неправильний знак `PAN_DIR`/`TILT_DIR`:** тоді камера тікає від цілі в обох режимах.
- **`inputBuffer` на Arduino росте без обмеження,** якщо дані приходять без `\n`.
- **Серво рухається кроками ~5° раз на 20 мс, а не по 1°.** Бібліотека `Servo` оновлює імпульс раз на 20 мс, тому кроки по 1° кожні 4 мс фактично зливаються.
- **Перерахунок пікселів у градуси лінійний** (`FOV / ширина`), без `atan`. Похибка на краю кадру — кілька відсотків.
- **Час кадру — це час отримання, а не зйомки.** `CAP_PROP_BUFFERSIZE = 1` підтримують не всі драйвери камер у Windows.
- **Програма зависає, якщо камера перестала віддавати кадри.** Цикл виконується без `waitKey`, вікно не відповідає.
- **Неоднакова передача налаштувань.** Параметри регулятора читаються прямо з `config`. Значення за замовчуванням у конструкторах зчитуються з `config` один раз, під час імпорту.
- **Без pyserial не працює навіть заглушка.** `tracker.control` при імпорті тягне `pyserial` через `driver.py`.
- **Симуляція — ідеалізація.** Оптичний центр камери в центрі обертання (без зміщення об'єктива), камера без дисторсії, шуму, розмиття й експозиції; освітлення пласке, тіней немає (крім умовної тіні цілі в оглядовій сцені). Алгоритм художника сортує грані за середньою глибиною — на перетинах великих граней можливі артефакти (у поточній сцені не трапляються). `LINE_AA` лишає ледь помітні шви між сусідніми гранями.
- **Кадр симуляції рендериться з `true_angles_at`** (справжній кут без шуму), а не з `angles_at`. У HIL кадр рендериться з виміряного кута, тому шум потенціометрів трохи «трусить» картинку.
- **`t_display` у `last_truth` — момент, який показує кадр** (`t_cap − latency_s`), а не момент фактичного виклику рендеру: так ціль, `phi_ref` і кут камери в записі узгоджені в часі.
- **Режими GUI змінюють `config` глобально.** `apply_camera_config` переписує параметри камери в `config`, `restore_camera_config` повертає значення з `config.py` для реальної камери; два конвеєри в одному процесі одночасно не запускаються.
- **У GUI відкриття реальної камери може тривати кілька секунд** (`cv2.VideoCapture` у Windows); Стоп спрацює після цього. Якщо камери немає — у рядку стану «Помилка: RuntimeError: Не вдалося відкрити камеру.»
- **Похибка стеження в симуляції** (віртуальні серво, параметри за замовчуванням, 30 с, середня `|phi_ref − справжній кут|` після 2 с; complex — ще стара «вісімка», до 01.12.2026): complex ≈ 4.2°, C2 ≈ 5.3°, C3 ≈ 5.4°, C4 ≈ 3.0° (на зупинках 1.6°), C5 ≈ 4.6° (147 прихованих кадрів, хибних детекцій 0); C1 росте з ω: 4.4° (10 °/с) … 14.6° (60 °/с), тобто запізнення ≈ 0.25–0.45 с без предиктора. На ω ≥ 70 °/с ціль може виходити з кадру (половина кута огляду — 30°).

- **Прогноз `pred_*` — модель сталої швидкості, осі незалежні.** Після різкого маневру (розворот C1, вершини C3) прогноз помиляється, поки фільтр не оновить швидкість; IMM є лише в TA-IMM-FF.
- **Горизонт `pred_*` відлічується від `t_cap`, а `CAMERA_DELAY_S` компенсується завжди**, тож при h = 0 прогноз уже екстраполює на δ. `--horizon auto` = mean(τ_Σ), що не містить запізнення регулятора 1/K.
- **Параметри фільтрів і TA-IMM-FF підібрано в симуляції** (шум θ σ = 0.3°); на реальній установці їх варто переналаштувати офлайн за `frames.csv`.
- **TA-IMM-FF:** оцінка τ_cam потребує власних ривків приводу (зміщення 5–10 мс); на миттєвих розворотах ≥ 70 °/с камера проскакує і ціль зникає на 0.07–0.15 с (ω_max нижча, ніж у pred_ang/kalman); перерегулювання після зупинки ~1.4°.
- **Пам'ять:** однакові на вигляд об'єкти розрізняються лише рухом і розміром; зіставлення жадібне; поки ціль втрачена, камера стоїть.
- **Детекція людей не перевірена з людиною перед живою камерою**; HOG недоступний у pip-збірці OpenCV 5.0; `cv2.dnn` у pip-збірці лише на CPU; ONNX-моделі мають фіксований вхід.
- **Переглядач:** свіжість `summary.json` — за часом файлів (зміна лише коду метрик кеш не скидає); діаграми Excel — за прорідженими даними (≤ 4000 точок).
- **`analysis.metrics.omega_table`:** C1 зациклюється після 54 с, тож у прогоні 60 с ступінь 10 °/с трапляється двічі.

- **Предиктор `box`** (`docs/BOX_PREDICTOR.md`): не компенсує затримку (на дроні — як `ema`); утримання допускає зсув людини до 0.2 пів кута огляду; без детекції камера стоїть; наведення на груди (`aim_frac=0.3`) крупним планом задирає камеру, і людину, що різко йде вбік, можна втратити (`aim_frac=0.5` — без втрат, але голову видно рідше). Перевірено лише відтворенням живих прогонів і синтетичною людиною (скрипт поза проєктом).

- **Стабільність на реальній установці** (`docs/REAL_CAMERA.md`): фільтр глітчів спирається на команду з рядка `A` (зі старим форматом — лише обмеження швидкості); модель світла в симуляції умовна; корекцію експозиції перевірено на двох фото (ultralytics assets), а не на відео веб-камери; `LightMonitor` реагує і на поворот камери до вікна (це справжня зміна експозиції). У симуляції дрона хибних подій `light_change` немає (яскравість 148–195).

## Як розширювати

- **Новий детектор:** файл у `tracker/detection/` з `@DETECTORS.register(...)`; нейромережевий — нащадок `NNDetector` з `_infer`.
- **Новий фільтр прогнозу:** файл у `tracker/prediction/filters/` з `@FILTERS.register(...)` — з'явиться в усіх режимах (`pred_img_<назва>`, `pred_ang_<назва>`). **Новий предиктор:** файл у `tracker/prediction/` з `@PREDICTORS.register(name, mode=..., filter=...)`, атрибути `omega`, `phi_pred`.
- **Новий селектор цілі:** файл у `tracker/selection/` з `@SELECTORS.register(...)`.
- **Інше обладнання** (PCA9685, GPIO Raspberry Pi) або заглушка для тестів: нащадок `ServoDriver`. Для перевірки без заліза вже є `VirtualServoDriver`.
- **Новий сценарій симуляції**: клас у `tracker/sim/trajectory.py` з `sample(t, frame) → TrajSample`, ключ у `_CLASSES` і назва в `settings.SCENARIOS` (тоді він з'явиться в `--scenario`, у GUI і у вікні тесту; підпис і підказка — `SCENARIO_NAMES`/`SCENARIO_TIPS` у `gui.py`, обидва обов'язкові; тривалість для `experiments.py` — `DURATIONS`).
- **Нові об'єкти сцени**: примітиви в `tracker/sim/scene.py` (`box`, `prism`, `cone`, `disc`); кольори — поза червоним діапазоном детектора (перевірити HSV після затінення).
- **Неправильний напрямок руху**: змінити знак `PAN_DIR` або `TILT_DIR`.
