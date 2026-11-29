# Модель системи: вихідні дані для діаграм і опису

Документ зібрано для агента (людини чи ШІ), який будуватиме діаграми й описи системи
для пояснювальної записки: діаграму прецедентів, діаграми потоків (діяльності й послідовності),
діаграми алгоритмів предикторів, загальну діаграму контуру керування, опис інтерфейсів,
потоків даних і метрик. Кожен розділ — це готовий перелік елементів (акторів, блоків,
сигналів, кроків, рішень) з точними назвами з коду, одиницями й числами.

**Як користуватися.**
- Назви класів, файлів, полів і подій наведено так, як вони є в коді; на діаграмах їх
  можна підписувати українськими назвами з колонки «Назва», а код давати в дужках.
- Ескізи Mermaid / PlantUML — лише відправна точка; їх можна перемальовувати в будь-якій нотації (UML, IDEF0, DFD Йордона–Демарко).
- **Не малювати того, чого немає.** Розділ 10 перелічує, чого в системі немає або що
  перевірено лише в симуляції.
- Звірено з кодом станом на 30.11.2026 (коміт `a97e37e`). Докладні описи окремих
  частин: [METRICS.md](METRICS.md), [PREDICTION.md](PREDICTION.md),
  [LATENCY_COMPENSATION.md](LATENCY_COMPENSATION.md), [BOX_PREDICTOR.md](BOX_PREDICTOR.md),
  [PEOPLE_MEASUREMENT.md](PEOPLE_MEASUREMENT.md), [MEMORY.md](MEMORY.md),
  [DETECTION.md](DETECTION.md), [REAL_CAMERA.md](REAL_CAMERA.md), [VIEWER.md](VIEWER.md).

## Зміст

1. [Система в цілому](#1-система-в-цілому)
2. [Прецеденти](#2-прецеденти)
3. [Інтерфейси](#3-інтерфейси)
4. [Потоки керування: діяльність і послідовність](#4-потоки-керування-діяльність-і-послідовність)
5. [Загальна схема контуру керування](#5-загальна-схема-контуру-керування)
6. [Алгоритми предикторів (і селектора цілі)](#6-алгоритми-предикторів-і-селектора-цілі)
7. [Потоки даних](#7-потоки-даних)
8. [Метрики](#8-метрики)
9. [Позначення і глосарій](#9-позначення-і-глосарій)
10. [Чого в системі немає](#10-чого-в-системі-немає)

---

## 1. Система в цілому

**Призначення.** Автоматичне наведення поворотної (pan-tilt) камери на рухомий об'єкт,
щоб об'єкт лишався в центрі кадру, і компенсація затримки контуру прогнозом руху цілі.
Основна задача магістерської роботи — саме компенсація затримки.

**Склад (фізично).**

| Вузол | Що це | Роль |
|---|---|---|
| ПК (Windows, Python 3) | `main.py`, `gui.py`, пакет `tracker/` | обробка відео, детекція, вибір цілі, прогноз, регулятор, логування, аналіз |
| USB-камера | `cv2.VideoCapture` (`tracker/camera.py`) | джерело кадрів; затримка ≈ 160 мс (`REAL_CAMERA_DELAY_S`) |
| Віртуальна камера | `SimCamera` (`tracker/sim/`) | джерело кадрів за замовчуванням: програмний 3D-рендер сцени з ціллю |
| Arduino Uno | скетч `pan_tilt_control.ino` | приймає кути, плавно рухає серво, вимірює кут вала АЦП, повертає вимірювання |
| 2 × MG995 | pan (пін D10, потенціометр A0), tilt (пін D9, потенціометр A1) | поворот камери; від повзунка потенціометра — провід на АЦП (1 кОм + 100 нФ) |
| Канал USB-Serial | 115200 бод, текстовий протокол | команди ПК → Arduino, вимірювання й echo Arduino → ПК |

**Режими джерела кадрів.**
- Симуляція + справжні серво (HIL, за замовчуванням): кадр рендериться з виміряного кута серво.
- Реальна камера + справжні серво: `--source camera`.
- Віртуальні серво (`VirtualServoDriver`) — лише для автоматичної перевірки скриптом;
  з `main.py` і GUI недоступні (рішення користувача).

**Конвеєр одного кадру (логічно).**

```
Camera ─► Detector ─► TargetSelector ─► Predictor ─► PanTiltController ─► ServoDriver ═► Arduino ─► серво
 кадр,t_cap  List[Detection]  Detection|None  Target|None   кути pan/tilt, °   "pan,tilt#id\n"
                                                    ▲                               │
                                                    └──── angles_at(t) ◄── "A …" ◄──┘ (100 Гц)
```

---

## 2. Прецеденти

### 2.1. Актори

| Актор | Тип | Опис |
|---|---|---|
| Оператор-дослідник | людина, основний | запускає супровід, налаштовує, калібрує, спостерігає, зупиняє, запускає серії тестів |
| Аналітик | людина (та сама особа в іншій ролі) | рахує метрики, агрегує серії, перевіряє гіпотези, переглядає й експортує прогони |
| Arduino з серво | зовнішня система | виконує команди кутів, повертає виміряні кути, відповідає на запити часу й echo |
| USB-камера | зовнішня система (сенсор) | дає кадри для режиму реальної камери і для `identify.py flash` |
| Ціль | пасивний учасник (не актор UML) | червоний «дрон» у симуляції, людина або обличчя перед реальною камерою |

### 2.2. Перелік прецедентів

Точка входу — команда або елемент інтерфейсу, через який прецедент виконується.

| ID | Прецедент | Актори | Точка входу | Зв'язки |
|---|---|---|---|---|
| UC-01 | Супроводжувати ціль | Оператор, Arduino, (камера) | `main.py`, GUI «▶ Старт» | include UC-07, UC-08; extend UC-09 (якщо логування увімкнене), UC-05 (якщо `--calibrate`) |
| UC-02 | Обрати джерело кадрів (симуляція / реальна камера) | Оператор | `--source`, GUI «Джерело відео» | частина налаштування UC-01 |
| UC-03 | Налаштувати конвеєр (детектор, вибір цілі, прогноз, горизонт, вимірювання людини, утримання, шум рамки, IMM) | Оператор | `--detector`, `--selector`, `--mode/--filter`, `--horizon`, `--*-param`; GUI група «Конвеєр» | частина UC-01 |
| UC-04 | Налаштувати сцену симуляції (сценарій, роздільність, HFOV, швидкість, відстань, висота, розмір цілі, латентність, відволікачі, seed) | Оператор | `--scenario`, `--sim-*`, `--distractors`; GUI «Параметри симуляції» | частина UC-01 |
| UC-05 | Калібрувати потенціометри серво | Оператор, Arduino | `--calibrate`, GUI «Калібрувати при старті» | extend UC-01; ~10–20 с, результат в EEPROM |
| UC-06 | Спостерігати супровід | Оператор | вікно OpenCV (`main.py`), GUI: оглядова 3D-сцена, вставка «Кадр камери», рядок стану | під час UC-01 |
| UC-07 | Повернути установку в домашню позицію | Arduino | автоматично на старті й на виході | included в UC-01 |
| UC-08 | Зупинити супровід | Оператор | клавіша `q`, GUI «■ Стоп», `--duration` | included в UC-01 (виклик UC-07) |
| UC-09 | Записати прогін | — (система) | без `--no-log`; GUI «Записувати прогін у runs/» | extend UC-01 |
| UC-10 | Виконати серію тестів на штучних сценах | Оператор, Arduino | GUI «🧪 Тест…» → `TestDialog` | include UC-01 (багато разів), UC-09, UC-11 |
| UC-11 | Переглянути результати серії тестів | Оператор/Аналітик | `ResultsDialog` (після серії) | include UC-12 |
| UC-12 | Порахувати метрики прогону | Аналітик | `analyze.py run <прогін> [--plot]` | — |
| UC-13 | Агрегувати серію і перевірити гіпотези H1–H4 | Аналітик | `analyze.py all <серія>` | include UC-12 |
| UC-14 | Ідентифікувати затримку (спалахи τ_cap, ступінчасті входи τ_act) | Оператор, Arduino, камера | `identify.py flash`, `identify.py step` | — |
| UC-15 | Оцінити складові затримки і затримку камери | Аналітик | `analyze.py latency`, `analyze.py camdelay` | використовує результати UC-14, UC-09 |
| UC-16 | Запустити матрицю експериментів | Оператор, Arduino | `experiments.py --tau … --main-args "--port COM3"` | include UC-01 (послідовні запуски `main.py`) |
| UC-17 | Переглянути і порівняти прогони | Аналітик | `viewer.py [папка]` | include UC-12 |
| UC-18 | Експортувати прогін/серію в Excel | Аналітик | `analyze.py export`, кнопка в переглядачі | — |
| UC-19 | Завантажити ваги детекторів, заміряти швидкість | Оператор | `tools/get_models.py`, `tools/bench_detectors.py` | передумова для детекторів людей/облич |
| UC-20 | Діагностувати серво і потенціометри | Оператор, Arduino | скетчі `servo_sweep_test_dual`, `servo_feedback_test` (Serial Monitor Arduino IDE) | поза Python-програмою |

### 2.3. Ескіз (PlantUML)

```plantuml
@startuml
left to right direction
actor "Оператор" as Op
actor "Аналітик" as An
actor "Arduino + серво" as Ard <<system>>
actor "USB-камера" as Cam <<system>>
rectangle "Система наведення камери" {
  usecase "UC-01 Супроводжувати ціль" as UC1
  usecase "UC-05 Калібрувати потенціометри" as UC5
  usecase "UC-07 Повернути в домашню позицію" as UC7
  usecase "UC-08 Зупинити супровід" as UC8
  usecase "UC-09 Записати прогін" as UC9
  usecase "UC-10 Серія тестів" as UC10
  usecase "UC-11 Результати серії" as UC11
  usecase "UC-12 Метрики прогону" as UC12
  usecase "UC-13 Агрегація, гіпотези" as UC13
  usecase "UC-14 Ідентифікація затримки" as UC14
  usecase "UC-16 Матриця експериментів" as UC16
  usecase "UC-17 Переглядач прогонів" as UC17
  usecase "UC-18 Експорт в Excel" as UC18
}
Op --> UC1
Op --> UC10
Op --> UC14
Op --> UC16
An --> UC12
An --> UC13
An --> UC17
An --> UC18
UC1 --> Ard
UC1 --> Cam
UC14 --> Ard
UC14 --> Cam
UC1 ..> UC7 : <<include>>
UC1 ..> UC8 : <<include>>
UC5 ..> UC1 : <<extend>>
UC9 ..> UC1 : <<extend>>
UC10 ..> UC1 : <<include>>
UC10 ..> UC11 : <<include>>
UC11 ..> UC12 : <<include>>
UC13 ..> UC12 : <<include>>
UC16 ..> UC1 : <<include>>
UC17 ..> UC12 : <<include>>
@enduml
```

### 2.4. Сценарій основного прецеденту UC-01 (для опису в тексті)

1. Оператор обирає джерело, порт Arduino, компоненти конвеєра і (для симуляції) сцену.
2. Система відкриває порт; Arduino перезавантажується і надсилає `READY CAL=… HOME=…`.
3. Система вмикає потік вимірювань (`F1`), синхронізує годинник (20 запитів `T`).
4. (Розширення UC-05) Якщо задано калібрування — Arduino проходить 7 точок на кожній осі.
5. (Розширення UC-09) Створюється папка прогону, записується `config.json`.
6. Установка повільно їде в домашню позицію (UC-07).
7. Цикл: кадр → детекція → вибір цілі → прогноз → регулятор → команда серво; показ кадру.
8. Оператор зупиняє (UC-08) → установка їде додому → підсумки прогону записуються → порт і камера закриваються.

Альтернативи: немає `READY` за 4 с — попередження і робота далі; немає калібрування —
робота без зворотного зв'язку за кутом; камера не відкрилась — помилка
«Не вдалося відкрити камеру.»; зворотний зв'язок хибний (переплутані A0/A1) — регулятор
сам вимикає його до перезапуску.

---

## 3. Інтерфейси

### 3.1. Користувацький інтерфейс: командний рядок

**`main.py`** — супровід цілі.

| Група | Аргументи |
|---|---|
| Обладнання | `--port` (обов'язковий), `--source {sim,camera}` (за замовч. `sim`), `--camera N`, `--camera-delay С`, `--calibrate` |
| Симуляція | `--scenario {complex,C1..C5,sweep,overhead,dome,random}`, `--sim-res WxH`, `--sim-hfov`, `--sim-speed` (м/с), `--sim-distance` (м), `--sim-height` (м), `--sim-latency` (с), `--target-size` (м), `--distractors 0..8`, `--distractor-seed S` |
| Компоненти | `--detector {red_blob,yolo_person,yolo_coco,yolox_person,yunet_face,hog_person}`, `--detector-param k=v`, `--selector {primary,memory}`, `--selector-param k=v` |
| Прогноз | `--mode {reactive,pred_img,pred_ang}`, `--filter {ema,ab,kalman,taimm,box}`, `--horizon <с>|auto`, `--filter-q`, `--filter-r`, `--predictor-param k=v` |
| Прогін | `--duration`, `--no-display`, `--no-log`, `--run-id`, `--runs-dir`, `--repeat`, `--note` |

Пара (`--mode`, `--filter`) перетворюється в ім'я предиктора з реєстру: `reactive`+`ema` →
`ema`; `pred_img`/`pred_ang` + `ema|ab|kalman` → `pred_img_kalman` тощо; `pred_ang`+`taimm` →
`taimm`; `pred_ang`+`box` → `box`.

**Інші утиліти.**

| Команда | Призначення | Вихід |
|---|---|---|
| `identify.py flash --camera N --n 100` | τ_cap: білий спалах на моніторі перед камерою | `runs/<id>/flash.csv` |
| `identify.py step --port COM3 --axis pan tilt --amps 5 10 20 40 --reps 20` | τ_act: ступінчасті входи серво | `steps.csv`, `servo.csv`, `cmds.csv` |
| `analyze.py run <прогони> [--plot] [--center-deg]` | метрики прогону | `summary.json`, `omega.csv`, `drift.csv`, `figures/` |
| `analyze.py all <серія> [--latency|--tau]` | агрегація, порівняння, гіпотези | `_report/…` |
| `analyze.py latency --runs … --flash … --steps …` | складові затримки, τ_Σ | `runs/_latency/…` |
| `analyze.py camdelay <прогони>` | затримка реальної камери за прогонами | друк оцінки |
| `analyze.py export <прогін|серія> [--out]` | Excel для звіту | `.xlsx` |
| `experiments.py --tau --repeats --scenarios --main-args --dry-run --pred-filter` | матриця експериментів | `runs/<серія>/…` |
| `viewer.py [папка]` | переглядач прогонів (вікно Qt) | — |
| `tools/get_models.py [--list] [імена] [--onnx]`, `tools/bench_detectors.py` | ваги детекторів, заміри | `models/` |

### 3.2. Користувацький інтерфейс: GUI (`gui.py`, PySide6, темна тема)

**Головне вікно `MainWindow`** (1440×860, не більше екрана):

| Зона | Елементи |
|---|---|
| Ліва панель (прокрутка, ширина 350 px) → «Джерело відео» | перемикач Реальна камера / Симуляція; індекс камери; «Затримка камери» (мс, лише реальна камера) |
| → «Сервоприводи (Arduino)» | COM-порт (редагований список + кнопка ⟳), «Калібрувати потенціометри при старті», «Записувати прогін у runs/» |
| → «Параметри симуляції» | роздільність (640×480 / 800×600 / 1280×720), сценарій, швидкість (0.2–30 м/с), відстань, висота, HFOV (з підписом VFOV), розмір цілі, латентність (мс), відволікачі 0–8, розстановка (фіксована/випадкова), seed + 🎲 |
| → «Конвеєр» | детектор, вибір цілі, прогноз руху (списки з реєстрів), горизонт (мс), «Вимірювання цілі» (авто / для всіх / вимкнено), «Утримувати людину, що стоїть», «Шум рамки» (%), «IMM: модель маневру»; попередження (детектор не для симуляції, затримка камери < 100 мс) |
| → кнопки | «▶ Старт», «■ Стоп», «🧪 Тест…»; рядок стану («Працює · затримка камери N мс · запис: …», помилки) |
| Права частина → `SceneView` | оглядова 3D-сцена: установка, фрустум камери, ціль, слід, 4 лінії (зелена — оцінка фільтра, фіолетова — уставка, синя — вісь камери, червона — справжній напрям); плашка «t = … с», режим, фаза, кадр/с; кнопки «Ззаду», «Зверху», «Збоку», «+», «−»; миша: ЛКМ — орбіта, колесо — зум, ПКМ — зсув |
| → `InsetView` | «Кадр камери» вгорі праворуч: кадр з накладками (зелена рамка цілі, жовті — інші детекції, помаранчева — слабка, червона точка — Target, блакитний хрест — центр, текст кутів); клік — збільшити |

Усі поля мають підказки; під час роботи панель неактивна; параметри симуляції неактивні для реальної камери.

**Режим тесту** (`gui_testmode.py`):
- `TestDialog` (модальне): сценарії, предиктори з горизонтом, кількість відволікачів, розстановка і seed, селектор, списки швидкостей / відстаней / висот, тривалість, повтори; план = декартів добуток (`TestPlan.runs`) і оцінка часу.
- `SeriesWorker`: серія у фоновому потоці, драйвер відкривається один раз; головне вікно показує поточний прогін; «Стоп» перериває.
- `ResultsDialog`: таблиця «середнє за групою» з вибором параметра групування (предиктор, сценарій, відволікачі, швидкість, відстань, висота, вибір цілі), таблиця всіх прогонів, кнопка відкриття переглядача.

**Переглядач** (`viewer.py`): дерево серій і прогонів (пошук, фільтри, мультивибір) і вкладки
«Підсумок», «Графіки», «Таблиці», «Порівняння», «Серія»; експорт у Excel і рисунків у фоні.

### 3.3. Програмні інтерфейси (абстрактні класи і дані)

Нові компоненти підключаються реєстрами (`tracker/registry.py`): файл з декоратором
`@<РЕЄСТР>.register(name, **meta)` автоматично з'являється в CLI, GUI і `experiments.py`.

| Інтерфейс | Файл | Методи / контракт | Реалізації |
|---|---|---|---|
| `Detector` (ABC), реєстр `DETECTORS` | `tracker/detection/base.py` | `detect(frame, timestamp) -> List[Detection]` | `red_blob`; `yolo_person`, `yolo_coco` (Ultralytics), `yolox_person` (ONNX), `yunet_face` (OpenCV YuNet), `hog_person` (потребує opencv-contrib); база нейромереж `NNDetector._infer` |
| `TargetSelector` (ABC), `SELECTORS` | `tracker/selection/base.py` | `select(detections, frame, t, ctx) -> Detection|None`, `reset()` | `primary` (найбільша впевненість, потім площа), `memory` (пам'ять про першу ціль) |
| `Predictor` (ABC), `PREDICTORS` | `tracker/prediction/base.py` | `update(detection|None, t_cap, ctx) -> Target|None`, `reset()`; для логування атрибути `omega`, `phi_pred` | `ema`; `pred_img_{ema,ab,kalman}`, `pred_ang_{ema,ab,kalman}`; `box`; `taimm` |
| `StateFilter` (ABC), `FILTERS` | `tracker/prediction/filters/base.py` | `update(z, t, r_scale)`, `coast(t)`, `predict(t_future)`, `position`, `velocity`, `reset()` | `ema`, `ab`, `kalman` |
| `ServoDriver` (ABC) | `tracker/control/driver.py` | `move_to(pan, tilt, force) -> (sent, t_sent, cmd_id)`, `park(pan, tilt)`, `angles_at(t) -> (pan, tilt)|None`, `close()`; слухачі `sample_listener`, `echo_listener`, `event_listener` | `SerialServoDriver`, `VirtualServoDriver` |
| Камера (duck typing) | `tracker/camera.py`, `tracker/sim/sim_camera.py` | `read() -> (frame|None, t_cap)`, `close()`; у симуляції ще `last_truth`, `scene_state()` | `Camera`, `SimCamera` |
| Регулятор | `tracker/control/controller.py` | `PanTiltController.update(target, now) -> (pan, tilt)`, `home(wait)`, атрибути `measured`, `t_cmd_ready`, `last_send` | один клас |
| Конвеєр | `tracker/pipeline.py` | `build_pipeline(PipelineOptions) -> TrackingPipeline`; `step()`, `run(stop_event, on_frame, duration)`, `home()` | — |

**Об'єкти даних між компонентами** (`tracker/models.py`, незмінні dataclass):

| Об'єкт | Поля |
|---|---|
| `Detection` | `x, y, w, h` (px), `timestamp` (с), `confidence`, `label` (`None` / `person` / `face` / клас COCO), `track_id`, `weak`; властивості `center`, `area` |
| `Target` | `x, y` (px кадру), `timestamp`, `vx, vy` (px/с), `omega_p, omega_t` (°/с, необов'язково), `ff_gain` |
| `FrameContext` | `t_cap`, `frame_size`, `theta` (виміряний кут на `t_cap − CAMERA_DELAY_S` або `None`), `cmd` (задані кути), `horizon_s`, `theta_at` (функція `angles_at`), `luma`, `light_t`, `light_changed` |
| `PipelineOptions` | `source`, `driver`, `port`, `camera_index`, `calibrate`, `scenario`, `sim_params`, `detector(_params)`, `selector(_params)`, `predictor(_params)`, `horizon_s`, `camera_delay_s` |

### 3.4. Апаратний інтерфейс: протокол Serial (115200 бод, рядки з `\n`)

ПК → Arduino:

| Команда | Дія |
|---|---|
| `<pan>,<tilt>#<id>` | задати кути, швидкий рух (1° / 4 мс); одразу echo `E <id> <micros>` |
| `P<pan>,<tilt>#<id>` | те саме, повільно (1° / 20 мс ≈ 50 °/с) — паркування |
| `T<seq>` | запит часу → `T <seq> <micros>` |
| `F1` / `F0` | увімкнути / вимкнути потік вимірювань |
| `K` | калібрування потенціометрів (блокує скетч 10–20 с) → `CAL OK` / `CAL FAIL` |
| `C`, `?` | домашня позиція; друк стану (Python не використовує) |

Arduino → ПК:

| Рядок | Коли |
|---|---|
| `READY CAL=1 PAN=0-180 TILT=15-180 HOME=90,150` | кінець `setup()` |
| `A <t_us>,<adc_p>,<adc_t>,<cmd_p>,<cmd_t>,<pan>,<tilt>` | кожні 10 мс після `F1` (100 Гц) |
| `T <seq> <micros>`, `E <id> <micros>` | відповіді на запит часу і на команду з міткою |
| `CAL OK` / `CAL FAIL`, інші | калібрування; повідомлення для людини |

### 3.5. Файловий інтерфейс

Папка прогону `runs/<run_id>/`: `config.json`, `frames.csv`, `servo.csv`, `truth.csv` (лише
симуляція), `events.csv`, `cmds.csv`, `runtime.json`; після аналізу — `summary.json`,
`omega.csv`, `drift.csv`, `figures/`. Серія: `runs/<серія>/` з прогонами, `_report/`
(аналіз), для тесту GUI ще `plan.json`, `summary.csv`. Колонки — розділ 7.4.

---

## 4. Потоки керування: діяльність і послідовність

### 4.1. Запуск (`build_pipeline` → `main.py` / `PipelineWorker`)

```mermaid
flowchart TD
  A([Старт]) --> B{Джерело?}
  B -- симуляція --> C[apply_camera_config: роздільність, HFOV у config]
  B -- реальна камера --> D[Camera: відкрити VideoCapture]
  C --> E[SerialServoDriver: відкрити порт]
  D --> E
  E --> F[Чекати READY ≤ 4 с; межі, HOME]
  F --> G[20 запитів T — синхронізація годинника; F1]
  G --> H{Симуляція?}
  H -- так --> I[SimCamera driver, сценарій, SimParams]
  H -- ні --> J
  I --> J[Детектор, селектор, предиктор з реєстрів]
  J --> K[PanTiltController home = HOME зі скетча або SIM_HOME 90,180]
  K --> L{--calibrate?}
  L -- так --> M[driver.calibrate: K → CAL OK/FAIL]
  L -- ні --> N
  M --> N{Логування?}
  N -- так --> O[run_config + start_run_logging: папка, config.json, слухачі драйвера]
  N -- ні --> P
  O --> P[pipeline.home: P&lt;home&gt;, чекати доїзду ≤ 5 с]
  P --> Q([Цикл кадрів])
```

### 4.2. Цикл одного кадру (`TrackingPipeline.step`)

```mermaid
flowchart TD
  S([step]) --> R[camera.read → frame, t_cap]
  R --> X{frame є?}
  X -- ні --> XD[recorder.frame_dropped] --> E1([None])
  X -- так --> T0[t_det_start]
  T0 --> C1[context: θ = angles_at t_cap − δ, cmd, luma, зміна світла]
  C1 --> D1[detector.detect → усі детекції]
  D1 --> S1[selector.select → одна детекція або None]
  S1 --> T1[t_det_end; лишити сильні + обрану слабку]
  T1 --> P1[predictor.update → Target або None; t_est_end]
  P1 --> K1[controller.update → pan, tilt; t_cmd_ready; driver.move_to]
  K1 --> L1{recorder?}
  L1 -- так --> L2[record: frames.csv, cmds.csv, truth.csv, події]
  L1 -- ні --> O1
  L2 --> O1[on_frame: накладки, показ / сигнал GUI]
  O1 --> E2([стан кадру])
```

Цикл `run()` повторює `step()` до `stop_event`, `duration` або `on_frame(...) == False`.

### 4.3. Завершення (блок `finally`)

друк кадр/с → `pipeline.home(wait=False)` (подія `home`, «вихід») → `finish_run_logging`
(підсумки, `runtime.json`, дописати черги) → `driver.close()` → `camera.close()` →
закрити вікна.

### 4.4. Діаграма послідовності одного кадру (учасники і повідомлення)

```mermaid
sequenceDiagram
  participant Cam as Camera/SimCamera
  participant Pipe as TrackingPipeline
  participant Det as Detector
  participant Sel as TargetSelector
  participant Pred as Predictor
  participant Ctl as PanTiltController
  participant Drv as SerialServoDriver
  participant MCU as Arduino
  participant Rec as TrackingRecorder
  Pipe->>Cam: read()
  Cam-->>Pipe: frame, t_cap
  Pipe->>Drv: angles_at(t_cap − δ)
  Drv-->>Pipe: θ (або None)
  Pipe->>Det: detect(frame, t_cap)
  Det-->>Pipe: List[Detection]
  Pipe->>Sel: select(detections, frame, t_cap, ctx)
  Sel-->>Pipe: Detection | None
  Pipe->>Pred: update(detection, t_cap, ctx)
  Pred->>Drv: ctx.theta_at(t) (TA-IMM-FF, фронтенд)
  Pred-->>Pipe: Target | None
  Pipe->>Ctl: update(target, t_cap)
  Ctl->>Drv: angles_at(t_cap − δ)
  Ctl->>Drv: move_to(pan, tilt)
  Drv->>MCU: "pan,tilt#id\n" (не частіше 30 мс, без повторів)
  MCU-->>Drv: "E id micros"
  Ctl-->>Pipe: pan, tilt
  Pipe->>Rec: record(часи, детекції, target, predictor, controller, ctx)
  loop кожні 10 мс, асинхронно
    MCU-->>Drv: "A t_us,adc…,cmd…,pan,tilt"
    Drv->>Rec: sample_listener → servo.csv
  end
```

### 4.5. Потоки виконання (паралелізм)

| Потік | Де | Що робить |
|---|---|---|
| Основний / робочий | `main.py` або `threading.Thread` у `PipelineWorker` (GUI) | цикл `step()` |
| Потік GUI (Qt) | `gui.py` | приймає сигнал `frame_ready`, таймер 33 мс перемальовує сцену |
| Читання Serial | `SerialServoDriver._read_loop` (daemon) | розбір `A`/`T`/`E`/`READY`, історія кутів, фільтр глітчів, запит часу раз на 0.25 с, подія `serial_timeout` |
| Запис CSV | `AsyncCsvWriter` («csv-writer») | черга рядків → файли, скидання раз на 0.5 с |
| Модель серво | `VirtualServoDriver` (лише автоперевірка) | крок моделі 100 Гц |
| Серія тестів | `SeriesWorker` (GUI) | послідовні прогони плану |
| Експорт | `Job` у переглядачі | Excel / рисунки у фоні |
| Arduino `loop()` | мікроконтролер | читання команд, крок серво, вимірювання — без блокування (крім калібрування) |

### 4.6. Серія тестів GUI

`TestDialog` → `TestPlan.runs` (декартів добуток × повтори) → для кожного прогону:
`build_pipeline(opts, driver=спільний)` → `start_run_logging` → `home` → `run(duration)` →
`finish_run_logging` → наступний → після серії `run_metrics` кожного прогону →
`summary.csv`, `plan.json` → `ResultsDialog`.

### 4.7. Скетч Arduino (`loop()`)

`readSerialCommands()` (символи до `\n` → `processLine`) → `stepTowardsTarget()` (раз на 4 мс
або 20 мс для `P`: на 1° до цілі, `servo.write`) → `sendFeedback()` (раз на 10 мс: АЦП A0/A1 по 8
відліків, кусково-лінійна калібровка 7 точок → градуси, рядок `A`). На старті: `loadCal()` з
EEPROM, `startAngle()` — серво вмикається у виміряному куті, повільний рух додому, `READY`.

---

## 5. Загальна схема контуру керування

### 5.1. Блоки і сигнали

```
φ_ref(t) ─►[Сцена/Ціль]─► зображення ─►[Камера: затримка τ_cam ≈ 160 мс (реальна) / latency_s (сим.)]
   ─► кадр, t_cap ─►[Детектор τ_det]─► рамки ─►[Селектор]─► рамка цілі (u, v)
   ─►[Предиктор: φ̂ = θ(t_cap − δ) + (α, β), прогноз на h]─► Target (u*, v*), ω̂
   ─►[Регулятор P(+FF), мертва зона, обмеження]─► cmd (pan, tilt), °
   ─►[Драйвер: округлення, ≤ 1 раз / 30 мс]─►[Serial τ_tx ≈ 1 мс]─►[Arduino: 1°/4 мс]─►[MG995: інерція]─► θ (кут вала)
                       ▲                                                                          │
                       │      ┌─────────── орієнтація камери = θ ─────────────────────────────────┤
                       │      ▼                                                                   │
                       │  (замикає оптичний контур через кадр: α, β = зміщення цілі в кадрі)       │
                       └──[angles_at(t_cap − δ)]◄──[історія 1 с]◄──[фільтр глітчів]◄──[АЦП A0/A1, 100 Гц]
```

Два контури зворотного зв'язку:
1. **Оптичний (зовнішній):** кут камери θ змінює положення цілі в кадрі (α, β). Містить затримку камери і детекції.
2. **За кутом вала (внутрішній):** потенціометр → АЦП → `A`-рядок → `angles_at`. Дає регулятору кут камери саме в момент зйомки кадру, тому затримка камери не входить у петлю (лише похибка δ).

Пряме посилання (feedforward) — лише в TA-IMM-FF: ω̂ цілі додається до швидкості повороту.

### 5.2. Рівняння регулятора (`PanTiltController.update`)

```
dt        = min(t_now − t_prev, MAX_DT_S = 0.1 с)
err_x     = deadzone(u* − W/2, DEADZONE_PX = 12)            # плавна мертва зона
off_pan   = PAN_DIR · err_x · DEG_PER_PX_X · pan_scale(tilt) # pan_scale = 1/cos(tilt − 180°), |cos| ≥ 0.25
off_tilt  = TILT_DIR · err_y · DEG_PER_PX_Y
θm        = angles_at(t_cap − CAMERA_DELAY_S)
якщо θm немає:  e_pan = off_pan,                         K = TRACK_GAIN = 3 1/с
інакше:         e_pan = θm_pan − offset_pan + off_pan − pan, K = FB_TRACK_GAIN = 8 1/с
ω_cmd     = clamp(K·e_pan·[err_x≠0] + k_ff·ω̂_pan, ±MAX_SPEED_DEG_S = 150 °/с)
pan       = clamp(pan + ω_cmd·dt, PAN_MIN = 0, PAN_MAX = 180)       # tilt: 15…180
driver.move_to(pan, tilt)
```

`offset` — оцінка статичної різниці «виміряний − заданий» (оновлюється, коли команда стоїть
> 0.3 с і кут змінився < 0.5°; |offset| ≤ 3°). Захист: |похибка| > 30° довше 1 с або offset на межі →
зворотний зв'язок вимикається до перезапуску. `k_ff = Target.ff_gain` (TA-IMM-FF: 1) або `FF_GAIN = 0`.

### 5.3. Затримки контуру (числа для підписів)

| Ланка | Позначення | Значення / як вимірюється |
|---|---|---|
| Камера (від події до отримання кадру) | τ_cam, τ_cap | реальна ≈ 160 мс (130–240), `identify.py flash`, `analyze.py camdelay`; симуляція — `--sim-latency` (за замовч. 50 мс) |
| Детекція + вибір цілі | τ_det | `t_det_end − t_det_start`; red_blob — одиниці мс, YOLO11n на GPU 26–45 мс, YuNet 5–7 мс |
| Оцінка стану + регулятор | τ_proc | `t_cmd_ready − t_det_end`; TA-IMM-FF ≈ 2 мс |
| Очікування надсилання | — | до `SEND_INTERVAL_S = 30` мс |
| Передача Serial | τ_tx | echo: `t_cmd_mcu − t_cmd_ready`, ≈ 1 мс |
| Відпрацювання серво | τ_act | `a + b·|Δθ|`, `identify.py step`; Arduino ≈ 250 °/с, фактично кроки ~5° / 20 мс (ШІМ 50 Гц) |
| Сумарна | τ_Σ | ≈ 0.2–0.3 с; бутстреп суми складових (`analyze.py latency`) → рекомендований горизонт |

Віртуальні серво (автоперевірка): транспортна затримка 30 мс → обмеження 250 °/с (паркування 50 °/с) →
інерція 1-го порядку τ = 50 мс → межі; шум вимірювання σ = 0.3°.

### 5.4. Ескіз (Mermaid)

```mermaid
flowchart LR
  REF((φ_ref ціль)) --> SCENE[Сцена]
  SCENE --> CAM[Камера τ_cam]
  CAM --> DET[Детектор τ_det]
  DET --> SEL[Селектор цілі]
  SEL --> PRED[Предиктор: φ = θ + α,β; прогноз h]
  PRED -- Target u*,v* --> CTL[Регулятор K, мертва зона]
  PRED -. ω̂ feedforward .-> CTL
  CTL -- cmd --> DRV[Драйвер ≤30 мс]
  DRV -- Serial --> MCU[Arduino 1°/4 мс]
  MCU --> SERVO[MG995]
  SERVO -- θ орієнтація камери --> SCENE
  SERVO -- потенціометр --> ADC[АЦП 100 Гц]
  ADC -- рядок A --> HIST[історія кутів, фільтр глітчів]
  HIST -- angles_at t_cap−δ --> CTL
  HIST -- θ, theta_at --> PRED
```

---

## 6. Алгоритми предикторів (і селектора цілі)

Спільне для всіх: на вході `Detection | None`, `t_cap`, `FrameContext`; на виході `Target |
None` (точка в пікселях **цього** кадру, яку регулятор поставить у центр; `None` — камера
стоїть). Позначення: δ = `CAMERA_DELAY_S`, θ = `ctx.theta`, h = `ctx.horizon_s`,
φ = θ + (α, β) — абсолютний кут цілі в шкалі серво (`geometry.absolute_angles`).

Огляд для діаграми класифікації:

| Ім'я в реєстрі | Режим | Простір оцінки | Модель руху | Компенсує затримку |
|---|---|---|---|---|
| `ema` | reactive | пікселі кадру | без моделі (EMA положення) | ні (базова лінія) |
| `pred_img_ema/ab/kalman` | pred_img | пікселі (в кутових одиницях), без θ | CV (крім ema) | так, наївно (рух камери = рух цілі) |
| `pred_ang_ema/ab/kalman` | pred_ang | абсолютні кути φ | CV (крім ema) | так |
| `box` | pred_ang | краї рамки в абсолютних кутах | Калман (c, ω, s) по осі | частково (обмежене випередження) |
| `taimm` | pred_ang | φ з часовою прив'язкою t_cap − τ̂_cam | IMM: CV + Зінгер | так, з онлайн-оцінкою затримок і прямим зв'язком |

### 6.1. Вимірювальний фронтенд (`measure.TargetMeasure`) і утримання (`HoldStage`)

Діє в `ema`, усіх `pred_*`, `taimm` для `label` ∈ {person, face} (`people=auto`); для
дрона (label None) — вимкнено, вимірювання = центр рамки.

Алгоритм `measure(detection, θ, frame_size, t, θ̇)` для кожної осі (pan, tilt):
1. Перевести краї рамки в абсолютні кути: lo, hi.
2. Позначити обрізані краї: відстань до краю кадру ≤ `BOX_CLIP_MARGIN` = 2 %.
3. Якщо обидва краї видно: піврозмір s = (hi − lo)/2, оновити пам'ять розміру (EMA в log, α = 0.2); центр = (lo + hi)/2, дисперсія σ_edge²/2.
4. Один край обрізано: s = max(видимий, з пам'яті ≤ 5 с); центр = видимий край ∓ s; дисперсія σ_edge² + (0.3·s)² (або (0.5·s)² без пам'яті).
5. Обидва обрізано (ціль більша за кадр): по осі вимірювання **немає** (`None`).
6. Tilt: зсув точки наведення до `aim_frac` висоти від верху (person 0.5, face 0.5), обмежений `BOX_AIM_MAX_FOV`·пів VFOV.
7. σ_edge = r0 (0.4°, × pan_scale для pan) + r_rel (0.04)·2s; додати (σ_τ·θ̇)², σ_τ = 0.06 с.
8. Повернути `AimMeasurement(phi, var, size, clip, people)`.

`HoldStage.apply` (гістерезис по кожній осі): e_out = clamp(0.35·s, 1.5°, 0.2·пів FOV);
якщо вісь стоїть і |φ − cmd| > e_out (або |ω| > 15 °/с і |похибка| > 0.3·e_out) → рушає;
якщо рухається і |похибка| < 0.3·e_out (і не швидко) → стоїть. Вісь, що стоїть, отримує центр
кадру (регулятор її не рухає) і без прямого зв'язку.

### 6.2. `ema` — реактивний режим (`EmaPredictor`)

1. Детекції немає → `missed += 1`; якщо `missed > MAX_MISSED_FRAMES` (3) → `reset()`; повернути `None`.
2. Детекція є → `missed = 0`; точка (cx, cy) = центр рамки (для людини — точка фронтенду, переведена в пікселі; вісь без інформації — попереднє значення).
3. Перша точка → x = cx; інакше x ← x + α·(cx − x), α = `POS_SMOOTHING_ALPHA` = 0.7 (α = 1 — без згладжування).
4. Для людини — `HoldStage`. Повернути `Target(x, y)`. Швидкості не оцінює, `omega`/`phi_pred` порожні.

### 6.3. `pred_img_*` і `pred_ang_*` (`FilteredPredictor`, `modes.py`)

Спільний алгоритм `update`:
1. t_meas = t_cap − δ.
2. **Немає детекції:** фільтр не ініціалізований → `None`. Інакше `missed += 1`; якщо `missed > PRED_MAX_MISSED` (10) або наосліп довше `PRED_MAX_COAST_S` (0.35 с) → подія `pred_reset`, `reset()`, `None`. Інакше `filter.coast(t_meas)`.
3. **Є детекція:** змінився `track_id` → `pred_reset`, скинути фільтр. Обчислити z і r_scale (`_measure`, див. нижче). Якщо стрибок |z − прогноз(t_meas)| > `PRED_GATE_DEG` (20°) → `pred_reset`, скинути. Не ініціалізовано → заповнити відсутню вісь напрямом камери. `filter.update(z, t_meas, r_scale)`.
4. h = clamp(h, 0, `PRED_MAX_HORIZON_S` = 1 с); z_pred = `filter.predict(t_cap + h)`; зсув від поточної оцінки ≤ `PRED_MAX_SHIFT_DEG` (15°) по осі; обмеження простором (`_limit`).
5. `_output` → Target, `phi_pred`, `omega`; для людини — `HoldStage`.

Відмінність режимів:

| | `pred_ang` | `pred_img` |
|---|---|---|
| z | φ = θ + (α, β) (або точка фронтенду) | ((u − W/2)·DEG_PER_PX_X, (v − H/2)·DEG_PER_PX_Y) |
| r_scale | (pan_scale(θ_t)², 1) + var фронтенду / r | 1 + var / r |
| обмеження | межі серво PAN/TILT_MIN..MAX | межі кадру |
| вихід | `absolute_to_pixel(φ_pred, θ)` | центр кадру + z_pred / DEG_PER_PX |
| суть | рух камери не плутається з рухом цілі | рух камери сприймається як рух цілі |

Фільтри стану (незалежно по осях, змінний dt):
- **`ema`** — x ← x + α(z − x), α = 0.7; швидкість 0 → прогноз = оцінка.
- **`ab`** — прогноз x⁻ = x + v·dt; нев'язка e = z − x⁻; x = x⁻ + α·e; v = v + (β/dt)·e. α = 0.5, β = α²/(2 − α) (Бенедикт–Борднер); з `q`/`r` — α, β за Калатою з фактичного dt (усталений Калман). Ініціалізація за двома точками.
- **`kalman`** — модель CV з дискретним білим шумом прискорення: F = [[1, dt], [0, 1]], Q = q·[[dt⁴/4, dt³/2], [dt³/2, dt²]], H = [1, 0]; q = `PRED_KALMAN_Q` = 2000 (°/с²)², r = 0.1 °², P₀ = diag(r, v0²), v0 = 60 °/с. Прогноз — z + v·Δt.

### 6.4. `box` — рамка людини частково в кадрі (`BoxAwarePredictor`)

1. t_meas = t_cap − δ; θ̇ з `theta_at`.
2. **Немає детекції:** трек не ініціалізовано → `None`. Ліміт ведення = `BOX_COAST_S` (1 с), після різкої зміни світла — `LIGHT_HOLD_S` (3 с). Перевищено → `pred_reset`, `None`. Інакше прогноз кожної осі із затуханням швидкості (`VEL_TAU_S` = 0.25 с).
3. **Є детекція:** зміна `track_id` → `track_reinit`. Виміряти краї рамки в абсолютних кутах, позначити обрізані. Нема треку → ініціалізація (з пам'яттю розміру). Інакше на кожній осі: прогноз до t_meas, оновлення Калмана зі станом (c, ω, s) за необрізаними краями lo = c − s, hi = c + s, шум R = (r0 + r_rel·2s)², край з нев'язкою > 4σ відкидається; обидва краї обрізано → лише центр з дисперсією (s − s_вид)²/3. Усі краї відкидаються довше 0.4 с → `track_reinit`.
4. **Вихід (по осі):** точка наведення = c + зсув aim_frac (tilt, якщо не обидва краї обрізано); швидкість у прогнозі — лише якщо |ω| > 2σ_ω; випередження ≤ `LEAD_FRAC`·s (0.3); обмеження межами серво; утримання з гістерезисом (як `HoldStage`). Target — у пікселях кадру.

### 6.5. `taimm` — TA-IMM-FF, власний метод компенсації затримки

Параметри: `TAIMM_*` у `config.py`. Стан кожної осі x = [φ, ω, a].

```
update(detection, t_cap, ctx):
  now ← clock.now()
  ThetaBuffer.update(ctx.theta_at, now)              # θ̄(t) на сітці 5 мс, згладжено
  LagEst.add_command(t_prev, ctx.cmd); LagEst.update # L̂ = argmin Var[θ − u(t − L)], сітка 0–300 мс
  якщо detection:
     якщо рамку не обрізано: DelayEst.add(t_cap, u, v)   # τ̂_cam = argmin «шорсткості» φ_d, d ∈ 0–250 мс
     t_s ← t_cap − τ̂_cam;  z ← θ̄(t_s) + (α, β)  (для людини — точка фронтенду)
     σ_τ ← σ_τ0 + (σ_τ∞ − σ_τ0)·c (c — довіра до τ̂_cam);  R ← R₀ + (σ_τ·θ̄̇)² (+ var фронтенду)
     немає треку → IMM.init(z)
     |ν| > max(gate = 8°, 6·√S): перший викид → лише прогноз; другий поспіль → track_reinit
     інакше IMM.step(t_s − t_filt, z, R)            # вісь без вимірювання не оновлюється
  інакше:
     now − t_last_det > coast_s (0.5 с) → reset, None
     IMM.step(t_cap − τ̂_cam − t_filt)              # ведення наосліп
  t* ← now + L̂ + (1 − k_ff)/K   (або t_cap + horizon, якщо задано фіксований)
  x* ← Σ μ_j F_j(t* − t_filt) x_j
  φ* ← обмежити x*_φ в межах φ̂ ± lead_fov·FOV/2 (0.3);  ω* ← clamp(x*_ω, ±200 °/с)
  phi_pred ← φ̂(t_cap + ctx.horizon_s);  omega ← ω*  (для frames.csv)
  раз на 5 с подія latency_estimate
  Target(pixel(φ*, θ), omega_p/t = ω*, ff_gain = 1); для людини — HoldStage
```

IMM одного кроку (`AxisImm.step`): (1) ймовірності переходу π_ij(T) = 1 − exp(−λ_ij·T);
(2) змішування c_j = Σ π_ij μ_i, x0_j, P0_j; (3) прогноз і оновлення кожної моделі; (4) μ_j ∝ c_j·N(ν_j; 0, S_j).
Моделі: CV (шум прискорення q_cv = 50 °²/с³) і Зінгер (σ_m = 150 °/с², τ_m = 0.4 с),
дискретизація Ван Лоана на нерівний крок; μ₀ = (0.8, 0.2).

### 6.6. Селектор `memory` (автомат станів, для діаграми станів)

```mermaid
stateDiagram-v2
  [*] --> SEARCH
  SEARCH --> TENTATIVE: є детекції (кандидати)
  TENTATIVE --> SEARCH: кандидати пропали
  TENTATIVE --> LOCKED: кандидат зіставлено 5 кадрів поспіль / track_locked
  LOCKED --> LOCKED: зіставлено (або злита рамка)
  LOCKED --> LOST: 3 кадри без зіставлення / track_lost
  LOST --> LOCKED: повторна ідентифікація / track_reidentified
  LOST --> LOST: тайм-аут 3 с, keep (строб на весь кадр)
  LOST --> SEARCH: тайм-аут, reacquire / track_released
  LOCKED --> SEARCH: reset / track_released
```

Зіставлення: той самий `label`; строб Махаланобіса d² ≤ 13.8 (або ≤ 1.5°; у LOST радіус
min(1.5 + 30·t_lost, 25)°), розмір ≤ ×2, вигляд (H-S гістограма, відстань Бхаттачар'ї) ≤ 0.6
(LOST ≤ 0.4); вартість w_pos·c_pos + w_size·c_size + w_app·c_app. У LOST повертає `None` —
камера стоїть. Інші об'єкти ведуться простими CV-фільтрами (принцип виключення).
Перед автоматом — `_filter_weak`: слабка детекція проходить лише як продовження останньої цілі.

---

## 7. Потоки даних

### 7.1. Контекстна діаграма (DFD рівня 0)

Зовнішні сутності ↔ процес «Система наведення»:
- Оператор → параметри запуску, команди Старт/Стоп; ← відео з накладками, 3D-сцена, стан, результати.
- USB-камера → кадри (BGR, 640×480).
- Arduino → рядки `READY`, `A`, `T`, `E`, `CAL`; ← команди кутів, `P`, `T`, `F1`, `K`.
- Файлова система (сховище «Прогони») ← CSV/JSON прогону; → дані для аналізу і переглядача.
- Сховище «Ваги моделей» (`models/`) → детектори людей/облич.
- Сховище «EEPROM Arduino» ↔ таблиця калібрування (`CalData`, 7 точок на вісь).

### 7.2. DFD рівня 1 (процеси, потоки, сховища)

| № | Процес | Вхідні потоки | Вихідні потоки |
|---|---|---|---|
| P1 | Отримати кадр (`Camera`/`SimCamera`) | зображення камери або сцена + θ (сим.) | кадр, t_cap; `last_truth` (сим.) |
| P2 | Сформувати контекст кадру | t_cap, кадр, історія кутів, cmd | `FrameContext` (θ, cmd, luma, light_t, theta_at) |
| P3 | Детектувати об'єкти | кадр | `List[Detection]` |
| P4 | Вибрати ціль | детекції, кадр, ctx | `Detection | None` (з track_id), події селектора |
| P5 | Оцінити і спрогнозувати рух | детекція, ctx, історія кутів | `Target`, `omega`, `phi_pred`, події `pred_reset`/`track_reinit`/`latency_estimate` |
| P6 | Розрахувати команду | Target, виміряний кут | cmd (pan, tilt), t_cmd_ready |
| P7 | Передати команду (драйвер) | cmd | рядок `pan,tilt#id`, (sent, t_sent, cmd_id) |
| P8 | Прийняти вимірювання (потік Serial) | рядки `A`/`T`/`E` | сховище «Історія кутів» (1 с), ClockSync, sample/echo/event для логера |
| P9 | Записати прогін (`TrackingRecorder` → `RunLogger` → `AsyncCsvWriter`) | стан кадру, слухачі драйвера, `last_truth` | сховище «Прогони» |
| P10 | Показати (вікно / GUI) | стан кадру, `scene_state()` | зображення для оператора |
| P11 | Аналізувати (`analysis/`) | сховище «Прогони» | `summary.json`, `_report/`, рисунки, `.xlsx` |

Сховища: D1 «Історія кутів» (`deque` у драйвері, ~1 с, (t_pc_recv, pan, tilt)); D2 «Прогони»
(`runs/`); D3 «Конфігурація» (`tracker/config.py`, знімок у `config.json`); D4 «Ваги» (`models/`);
D5 «EEPROM»; D6 «Реєстри компонентів» (у пам'яті).

### 7.3. Словник даних потоку одного кадру

| Дані | Одиниці | Звідки → куди |
|---|---|---|
| frame | BGR, W×H px | P1 → P3, P4 (гістограма вигляду), P10 |
| t_cap | с, `clock.now()` | P1 → усі |
| θ = (θ_p, θ_t) | ° шкали серво 0–180 | D1 → P2 → P5, P6 |
| Detection (x, y, w, h, conf, label, track_id, weak) | px | P3 → P4 → P5 |
| α, β | ° (лінійно: px · FOV/ширина) | P5, рекордер |
| φ = θ + (α, β) | ° | P5 (pred_ang, taimm, box, memory) |
| Target (x, y, vx, vy, omega_p/t, ff_gain) | px, px/с, °/с | P5 → P6 |
| cmd (pan, tilt) | ° (дійсні; надсилаються цілими) | P6 → P7 |
| рядок `A` | мкс, відліки АЦП, ° | Arduino → P8 → D1, servo.csv |
| last_truth (phi_ref, visible, segment, позиції) | °, px, м | P1 (сим.) → truth.csv |

**Синхронізація часу.** Усі мітки ПК — `clock.now()` (`perf_counter`). `micros()` Arduino
переводить `ClockSync`: найменший RTT за секунду, пряма МНК зсуву й дрейфу, розгортання
переповнення; похибка ≤ 0.32 мс.

### 7.4. Склад файлів прогону (сховище D2)

| Файл | Частота | Ключові колонки |
|---|---|---|
| `config.json` | раз на старті | `run_id`, git, `mode`, `horizon_s`, `scenario`, `filter`, `controller`, `detector`, компоненти і параметри, знімок `config` |
| `frames.csv` | кадр | `t_cap, t_det_start, t_det_end, t_est_end, t_cmd_ready, t_cmd_sent`, `detected, n_det, bbox_*, conf, u_px, v_px, alpha_deg, beta_deg`, `theta_*_meas, t_theta, phi_*, omega_*, phi_pred_*`, `cmd_*`, `missed_count, track_id, cmd_id, luma, weak` |
| `servo.csv` | 100 Гц | `t_mcu, t_pc_recv, t_mcu_pc, theta_*_cmd, adc_*, theta_*_meas, theta_*_filt` |
| `truth.csv` | кадр (лише симуляція) | `t_display, scen_frame, x/y_screen_px, phi_ref_p/t, visible, segment, x/y/z_world, d1..d8_x/y_px` |
| `events.csv` | подія | `t, type, details`; типи: `mode_switch, home, target_lost, target_reacquired, frame_drop, serial_timeout, track_locked, track_lost, track_reidentified, switch_rejected, track_released, light_change, pred_reset, track_reinit, latency_estimate` |
| `cmds.csv` | надіслана команда | `cmd_id, frame_idx, t_cmd_ready, t_cmd_sent, t_cmd_mcu, cmd_p, cmd_t` |
| `runtime.json` | раз наприкінці | `duration_s, cpu_process_s, cpu_load, rows, frames, median_frame_period_s, clock_sync, camera_duplicates` |

### 7.5. Потік аналізу

```
runs/<прогін>/ ──load_run──► frame_errors (вирівнювання за t_cap: φ_ref з truth, θ з servo)
   ──run_metrics──► summary.json, omega.csv, drift.csv ──► results.csv ──group_table──► groups.csv
                                                     └──comparison_table (Вілкоксон)──► comparisons.csv
                                                     └──hypotheses──► hypotheses.md/.json
flash.csv, steps.csv, frames.csv, cmds.csv ──latency──► latency.json (τ_Σ, горизонт) ──► --horizon auto, --tau
```

---

## 8. Метрики

Код — `analysis/metrics.py` (`run_metrics`), `analysis/identity.py`, `analysis/latency.py`,
`analysis/stats.py`. Повні формули — [METRICS.md](METRICS.md), розділи 4–9.

### 8.1. Похибка наведення (потребує еталона — лише симуляція)

Для кожного кадру k: e_p,k = φ_ref,p(t_cap,k) − θ_p(t_cap,k) (так само tilt), e_k = √(e_p² + e_t²).

| Метрика | Визначення | Од. |
|---|---|---|
| `e_rms` | √mean(e_k²) — **головна метрика** (формула 2.1 роботи) | ° |
| `e_mean_abs`, `e_p95`, `e_max` | середнє, 95-й перцентиль, максимум e_k | ° |
| `e_rms_p/t`, `e_mean_abs_p/t`, `e_p95_p/t`, `e_max_p/t` | те саме по осях | ° |
| `center_ratio` | частка кадрів з e_k ≤ 5° (`--center-deg`, або HFOV/6) | 0–1 |
| `fov_ratio` | частка кадрів з видимою ціллю в полі зору (|e_p| ≤ HFOV/2, |e_t| ≤ VFOV/2) | 0–1 |
| `pred_err_rms` | √mean|φ_pred(t_cap) − φ_ref(t_cap + h)|² — якість самого прогнозу | ° |

### 8.2. Втрати й повторне захоплення

| Метрика | Визначення | Од. |
|---|---|---|
| `n_losses` | епізоди втрати: ціль видима, але поза полем зору або не детектується > 3 кадри поспіль | шт. |
| `t_reacq_mean` | середня тривалість епізоду втрати | с |
| `n_not_reacquired` | епізоди до кінця прогону | шт. |
| `t_reappear_detect_mean` | C5: від появи схованої цілі до першої детекції | с |
| `detect_ratio` | частка кадрів з детекцією | 0–1 |

### 8.3. Динаміка (сценарії C1, C4, тривалі прогони)

| Метрика | Визначення | Од. |
|---|---|---|
| `omega_max` | C1: найбільша ступінь ω (10…90 °/с), до якої включно немає втрат; `omega.csv` — e_rms і втрати за ступенями | °/с |
| `n_stops`, `overshoot_deg`, `overshoot_max_deg` | C4: зупинки цілі; середнє і макс. перерегулювання | шт., ° |
| `settle_s`, `settle_failed` | час встановлення в ±1° після зупинки; невдалі | с, шт. |
| `n_osc` | перетини нуля похибкою після зупинки (гістерезис 0.2°) | шт. |
| `e_rms_drift_per_min` | ≥ 2 хв: нахил e_rms по хвилинах (`drift.csv`) | °/хв |

### 8.4. Метрики з детекції (є і для реальної камери)

`e_img_rms`, `e_img_mean`, `e_img_p95` — статистики e_img = √(α² + β²) (кутова відстань
цілі від центру кадру), °.

### 8.5. Ідентичність цілі (відволікачі, `identity.py`)

| Метрика | Визначення | Од. |
|---|---|---|
| `wrong_target_ratio` | частка кадрів з детекцією, де обрана рамка ближча до відволікача | 0–1 |
| `id_switches` | перескоки main ↔ d_i між однозначними кадрами (за еталоном) | шт. |
| `main_selected_ratio` | частка кадрів, де обрано основну ціль | 0–1 |
| `track_id_changes` | зміни ненульового `track_id` | шт. |
| `lock_time_s` | від старту до першої `track_locked` | с |
| `n_track_locked`, `n_track_lost`, `n_reidentified`, `n_switch_rejected`, `n_track_released`, `n_distractors` | лічильники подій / відволікачів | шт. |

### 8.6. Технічні метрики і затримка прогону

| Метрика | Визначення | Од. |
|---|---|---|
| `fps` | фактична частота кадрів | Гц |
| `loop_hz` | 1 / mean(t_cmd_ready − t_det_start) | Гц |
| `frame_drops`, `serial_timeouts` | події втрати кадру / потоку вимірювань | шт. |
| `cmd_rate_hz`, `servo_rate_hz` | частота команд і вимірювань | Гц |
| `cpu_load` | процесорний час / тривалість (частка ядра) | — |
| `tau_det_mean/_p95`, `tau_proc_mean/_p95`, `tau_tx_mean/_p95` | складові затримки прогону | с |
| `has_truth`, `n_frames`, `duration_s` | службові | — |

### 8.7. Затримка контуру (`analyze.py latency`)

Для τ_cap, τ_det, τ_proc, τ_tx, τ_act (апроксимація a + b·|Δθ|, мертвий час) і τ_Σ
(бутстреп 20 000 сум): `mean, std, median, p95, min, max, N`; `horizon_recommended_s = mean(τ_Σ)`,
`horizon_p95_s`.

### 8.8. Агрегація і гіпотези (`analyze.py all`)

- Групи (scenario, mode, horizon_s, filter): mean, std, 95 % CI (t-розподіл), n.
- Порівняння `pred_ang` проти `reactive` і `pred_img`: Δ %, парний тест Вілкоксона (однобічний і двобічний) за `e_rms`, `pred_err_rms`, `omega_max`.
- Гіпотези (α = 0.05): H1 — e_rms pred_ang < reactive; H2 — pred_ang < pred_img, різниця росте з ω (Спірмен на C1); H3 — omega_max pred_ang > reactive; H4 — мінімум e_rms(h) біля τ.

### 8.9. Що показує вікно результатів тесту GUI

`e_mean_abs` («Похибка, °»), `e_p95`, `fov_ratio` («Ціль у кадрі»), `center_ratio` («У центрі»),
`n_losses`, `detect_ratio`, `main_selected_ratio` («Основна ціль»), `id_switches` («Перескоків»).

---

## 9. Позначення і глосарій

| Позначення | Значення |
|---|---|
| pan / tilt | горизонтальний поворот (нижнє серво) / нахил (верхнє серво); шкала 0–180° |
| θ | виміряний потенціометром кут вала серво |
| cmd | заданий регулятором кут |
| α, β | кутове зміщення цілі від оптичної осі в кадрі |
| φ = θ + (α, β) | абсолютний кут цілі (не залежить від повороту камери) |
| φ_ref | еталонний кут, за якого ціль у центрі (симуляція) |
| δ, τ_cam | затримка камери: кадр знято раніше за t_cap |
| h | горизонт прогнозу |
| ω | кутова швидкість цілі, °/с |
| L | запізнення приводу «команда → виміряний кут» |
| CV, IMM, Зінгер | модель сталої швидкості; набір взаємодіючих моделей; модель маневру з прискоренням Орнштейна–Уленбека |
| FF | прямий зв'язок за швидкістю цілі |
| HIL | віртуальна камера + справжні серво |
| Сценарії | `complex` (3D-вісімка), C1 (ступені ω 10…90 °/с), C2 (гармонічний), C3 (ламана), C4 (рух із зупинками), C5 (зникнення цілі), `sweep`, `overhead`, `dome`, `random` |

---

## 10. Чого в системі немає

Щоб не намалювати неіснуючого:
- Немає віртуальних серво в `main.py` і GUI — лише справжні (віртуальні — у скриптах перевірки).
- Немає підтвердження прийому команд і контрольної суми; echo `E` використовується лише для вимірювання τ_tx.
- Немає моделі людини в симуляції; детектори людей/облич працюють лише з реальною камерою, з людиною перед живою камерою не перевірені.
- Методи прогнозу і пам'ять перевірено лише в симуляції (на установці — HIL і відтворення живих прогонів).
- Немає тестів, лінтера і збирання; немає бази даних — лише файли `runs/`.
- Еталон (`truth.csv`) і метрики e_* — лише в симуляції; для живого відео — e_img, втрати за пропусками і технічні.
- Регулятор — пропорційний (P) з мертвою зоною і необов'язковим прямим зв'язком; ПІД і MPC не реалізовано.
- HOG у pip-збірці OpenCV 5.0 недоступний.
- Arduino не рахує керування — лише плавний рух, межі, вимірювання.
