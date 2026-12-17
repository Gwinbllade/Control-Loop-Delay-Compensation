# Детекція об'єктів, людей і облич

Документ описує інтерфейс детектора, наявні детектори (червона пляма, обличчя YuNet, люди на готових
нейромережах, HOG), як додати новий детектор, огляд готових моделей і датасетів для
детекції людей без донавчання, ліцензії, встановлення, отримання моделей і виміряну
швидкість.

## Зміст

1. [Інтерфейс детектора і реєстр](#1-інтерфейс-детектора-і-реєстр)
2. [Наявні детектори](#2-наявні-детектори)
3. [Параметри](#3-параметри)
4. [Як додати новий детектор](#4-як-додати-новий-детектор)
5. [Огляд готових моделей і датасетів](#5-огляд-готових-моделей-і-датасетів)
6. [Рекомендація](#6-рекомендація)
7. [Ліцензії](#7-ліцензії)
8. [Встановлення](#8-встановлення)
9. [Отримання моделей](#9-отримання-моделей)
10. [Виміряна швидкість і перевірка](#10-виміряна-швидкість-і-перевірка)
11. [Обмеження](#11-обмеження)
12. [Джерела](#12-джерела)

## 1. Інтерфейс детектора і реєстр

```python
class Detector(ABC):                       # tracker/detection/base.py
    def detect(self, frame, timestamp) -> List[Detection]: ...
```

Детектор отримує кадр BGR (`numpy`, 640×480 з камери) і час кадру `t_cap` і повертає
**усі** знайдені об'єкти: одну ціль серед них обирає селектор (`tracker/selection`).
`Detection(x, y, w, h, timestamp, confidence, label, track_id)` — рамка в пікселях кадру,
впевненість 0…1, клас (`"person"`), номер супроводу (виставляє селектор, не детектор).

Детектори зібрано в реєстр `DETECTORS` (`tracker/registry.py`). Пакет
`tracker/detection` під час імпорту викликає `DETECTORS.discover(...)`, тобто імпортує всі
свої модулі (крім тих, що починаються з `_`), і декоратори реєструють класи:

```python
@DETECTORS.register("yolo_person", title="YOLO: люди", tip="...", sim_ok=False)
class YoloPersonDetector(YoloDetector): ...
```

Meta: `title` — назва в GUI і в `--help`, `tip` — підказка GUI, `sim_ok=False` — детектор
має сенс лише з реальною камерою (у симуляції GUI показує попередження, а
`build_pipeline` друкує його в консоль). Звідси детектор потрапляє в `main.py`
(`--detector`, `--detector-param ключ=значення` — аргументи конструктора), у GUI (група
«Конвеєр») і в `config.json` прогону. Модуль, що не імпортується, записується в
`DETECTORS.failed` і лише попереджає — тому **важкі залежності (torch, ultralytics)
імпортуються в конструкторі**, а не на рівні модуля.

## 2. Наявні детектори

| Ключ | Клас, файл | Що шукає | Бекенд, залежності | Ліцензія моделі | sim_ok |
|---|---|---|---|---|---|
| `red_blob` | `RedBlobDetector`, `red_blob.py` | червоні плями (HSV) | OpenCV | — | так |
| `yunet_face` | `YuNetFaceDetector`, `face.py` | **обличчя** (основний для людини зблизька) | `cv2.FaceDetectorYN`, ONNX 0.2 МБ, CPU 5–7 мс | MIT (OpenCV Zoo) | ні |
| `yolo_person` | `YoloPersonDetector`, `yolo.py` | люди (клас 0 COCO) | ultralytics + torch (GPU) або ONNX через `cv2.dnn` (CPU) | AGPL-3.0 | ні |
| `yolo_coco` | `YoloDetector`, `yolo.py` | будь-які з 80 класів COCO (`classes`) | те саме | AGPL-3.0 | ні |
| `yolox_person` | `YoloxPersonDetector`, `yolox.py` | люди | ONNX через `cv2.dnn`, без torch | Apache-2.0 | ні |
| `hog_person` | `HogPersonDetector`, `hog.py` | пішоходи на повний зріст | OpenCV HOG + SVM, без моделей | — (OpenCV, Apache-2.0) | ні |

### Обличчя: `yunet_face` (основний детектор для роботи з людиною зблизька)

Рішення користувача (29.11.2026): установка працює з людиною з близької відстані, тому
основна ціль — **обличчя**, а не вся людина. Детектори людей (`yolo_person`, `yolox_person`,
`hog_person`) лишаються в реєстрі для наступних експериментів.

Чому обличчя краще зблизька:
- Людина (1.7 м) за 0.5–3 м займає 30–90° по вертикалі при VFOV ≈ 47°, і рамку людини майже
  завжди обрізає край кадру. У живих прогонах верх обрізано в 50–100 % кадрів, низ — у 30–100 %
  ([BOX_PREDICTOR.md](BOX_PREDICTOR.md)). Обличчя (≈ 0.16 × 0.22 м) за 0.8 м займає ≈ 11 × 16°,
  тобто цілком у кадрі, а рамка тісна й стабільна.
- Модель крихітна: YuNet має ≈ 75 тис. параметрів, файл 0.2 МБ. Вона працює на CPU за 5–7 мс на кадр
  з входом 320 px, тоді як YOLOX на CPU — за 41–114 мс. Менша затримка — стійкіший контур
  ([REAL_CAMERA.md](REAL_CAMERA.md)).
- Ліцензія MIT (OpenCV Zoo), без torch і ultralytics, через вбудований `cv2.FaceDetectorYN`.

| Параметр (`--detector-param`) | За замовч. | Зміст |
|---|---|---|
| `model` | `face_detection_yunet_2023mar.onnx` | файл у `models/` (`python tools/get_models.py yunet`) |
| `conf` | 0.6 | поріг бала: на фото справжні обличчя мають 0.6–0.93, хибні — 0.33–0.46 |
| `conf_low` | 0.3 | слабкі рамки — лише як продовження вже знайденого обличчя (`Detection.weak`) |
| `nms`, `top_k`, `max_det` | 0.3, 50, 20 | придушення немаксимумів і кількість рамок |
| `input_width` | 320 | ширина входу мережі, px (кадр зменшується зі збереженням пропорцій) |
| `pad` | 0 | розширити рамку на частку з кожного боку (0.3 — голова з волоссям) |
| `normalize`, `aim` | `auto`, `center` | як в усіх `NNDetector` |

Після `detect()` атрибут `last_landmarks` містить 5 точок обличчя (очі, ніс, кути рота) для рамок
останнього кадру; конвеєр їх поки не використовує.

**Заміри на цьому ПК** (фото `bus.jpg`, `zidane.jpg` з assets `ultralytics`, кадр 640×480):

| | Вхід 640 | Вхід 320 | Вхід 240 |
|---|---|---|---|
| Час на кадр | 16–35 мс | 5–11 мс | 3–14 мс |
| Обличчя на 25 / 45 / 65 / 85 % висоти кадру | 0.90 / 0.93 / 0.92 / 0.91 | 0.91 / 0.92 / 0.92 / 0.92 | 0.90 / 0.92 / 0.91 / 0.92 |

У таблиці — бал для першого обличчя `zidane.jpg`, кадр обрізано так, щоб обличчя займало вказану частку
висоти. Для другого обличчя бали 0.81–0.92. Експозиція від ×0.03 до ×8 не заважає: справжні обличчя
мають 0.64–0.91. Обличчя, наполовину обрізане краєм кадру, YuNet зазвичай не знаходить. Тоді предиктор
`box` тримає оцінку, а камера стоїть.

**Замкнений контур, синтетична людина** (як у [BOX_PREDICTOR.md](BOX_PREDICTOR.md), розділ 3.2).
Однакова модель шуму рамки і пропусків, затримка камери 0.16 с, предиктор `box`, 3 seed по 60 с.
Еталон для тіла — груди, для обличчя — центр обличчя.

| Ціль | Голова в кадрі | Втрат > 2 с, /хв | Похибка: середня / p90 | Змін напрямку pan, /хв |
|---|---:|---:|---:|---:|
| тіло людини, 8 кадр/с (як YOLOX на CPU) | 0.89 | 1.0 | 13.9° / 34.5° | 22.5 |
| обличчя, 8 кадр/с | 1.00 | 0 | 4.7° / 12.8° | 28.1 |
| обличчя, 25 кадр/с (YuNet) | 1.00 | 0 | 3.9° / 10.3° | 24.6 |

У GUI з підміненою камерою (фото, з 3-ї по 5-ту с затемнене до 25 %) і справжнім YuNet обличчя
знайдено в 135 з 135 кадрів, бал 0.8 і в темряві, камера не зрушила. Детектор людей у тому самому
тесті зсував камеру на 10°.

Обмеження: обличчя не видно, коли людина відвернулась або стоїть далі ніж ~3–4 м (обличчя менше
≈ 12 px на вході 320). Для таких експериментів лишаються детектори людей. Ідея на майбутнє —
комбінований детектор: обличчя, а без нього голова з рамки людини.

Рішення користувача: **людина в симуляції не моделюється**, детектори людей працюють
лише з реальною USB-камерою (`--source camera` або «Реальна камера» в GUI).

Спільні будівельні блоки — `tracker/detection/_nn.py`:

- `NNDetector(Detector)` — базовий клас: поріг `conf`, NMS `iou`, відбір `classes`
  (номери або назви), `max_det`, точка наведення `aim`, прогрів `warmup()` (`warmup_frame()`), перетворення
  рамок у `Detection` з `label` (назва класу), сортування за спаданням впевненості;
  атрибути `backend`, `device`, `last_infer_s`, метод `describe()`;
- `letterbox` / `unletterbox` — масштабування кадру в квадратний вхід мережі зі
  збереженням пропорцій і повернення рамок у пікселі кадру;
- `decode_yolo` — вихід ONNX YOLOv5 (1×25200×85), YOLOv8/11/26 (1×84×8400) і
  end-to-end YOLO26/YOLOv10 (1×300×6); `decode_yolox` — вихід YOLOX (сітка, exp);
- `filter_and_nms`, `nms` (`cv2.dnn.NMSBoxesBatched` — окремо в кожному класі);
- `torch_device("auto")` → `cuda:0`, якщо torch бачить GPU; `onnx_net` — `cv2.dnn` з
  читанням файлу через Python (OpenCV у Windows не відкриває шляхи з кирилицею);
- `COCO_CLASSES`, `class_ids`, `resolve_model` (ім'я без теки шукається в `models/`),
  `MODELS_DIR`.

**Точка наведення (`aim`).** За замовчуванням (`center`) ціль — центр рамки, для людини
це приблизно пояс. Для людини зблизька рамка займає більшу частину висоти кадру, її низ
часто обрізаний краєм кадру, і центр рамки «стрибає», коли людина підходить або
відходить; камера при цьому опускається і голова виходить за верх кадру. З `aim=upper`
детектор повертає верхню частину рамки (`upper_frac = 0.4` висоти — голова і плечі),
тож камера тримає в центрі торс і обличчя. Рамка в `Detection` тоді теж верхня
(це видно на накладці), площа — менша. Параметр однаковий для всіх детекторів на
`NNDetector`; для `yolo_coco` з іншими класами залишайте `center`.

## 3. Параметри

Усі параметри — аргументи конструктора: `--detector-param ключ=значення` (кілька разів),
значення перетворюються в int/float/bool (`tracker.registry.parse_params`).

`yolo_person`, `yolo_coco`:

| Параметр | За замовч. | Зміст |
|---|---|---|
| `model` | `yolo11n.pt` | ваги: ім'я (шукається в `models/`) або шлях; `.pt` — ultralytics, `.onnx` — `cv2.dnn` |
| `backend` | `auto` | `auto` / `ultralytics` / `onnx`. `auto`: `.onnx` → onnx; `.pt` і ultralytics є → ultralytics; `.pt` без ultralytics → `models/<та сама назва>.onnx` |
| `conf` | 0.4 | поріг впевненості |
| `iou` | 0.5 | поріг NMS |
| `imgsz` | 640 | розмір входу мережі; для ONNX — той, з яким експортовано |
| `classes` | `0` (`yolo_person`), усі (`yolo_coco`) | номери або назви: `classes=person,car`, `classes=0,2` |
| `device` | `auto` | `auto` (GPU, якщо є), `cpu`, `cuda:0`; для ONNX у pip-збірці OpenCV — лише CPU |
| `half` | `False` | FP16 на GPU (ultralytics) |
| `max_det` | 100 | найбільше рамок на кадр |
| `aim`, `upper_frac` | `center`, 0.4 | точка наведення, див. вище |
| `warmup` | `True` | три прогони в конструкторі на кадрі з людьми (`bus.jpg` з пакета ultralytics, без нього — шум), щоб перший кадр не давав стрибка τ_det |

`yolox_person`: `model` (`yolox_tiny.onnx`), `conf`, `iou`, `imgsz` (`None` — 416 для
nano/tiny, 640 для решти), `classes` (`(0,)`), `device`, `max_det`, `aim`, `upper_frac`,
`warmup`.

`hog_person`: `conf` (0.3 — мінімальна відстань до площини SVM; `confidence` у
`Detection` — її сигмоїда, не ймовірність), `iou` (0.4), `win_stride` (8 px), `scale`
(1.05), `upscale` (1.0; 2.0 — люди від ~64 px, у ~4 рази повільніше), `max_det`, `aim`,
`upper_frac`.

Приклади:

```
python main.py --port COM3 --source camera --detector yolo_person
python main.py --port COM3 --source camera --detector yolo_person --detector-param model=yolo26n.pt --detector-param aim=upper
python main.py --port COM3 --source camera --detector yolo_person --detector-param model=yolo11n.onnx   # без torch
python main.py --port COM3 --source camera --detector yolox_person --detector-param model=yolox_nano.onnx
python main.py --port COM3 --source camera --detector yolo_coco --detector-param classes=person,dog
```

## 4. Як додати новий детектор

**Інша модель того самого формату** (YOLO від Ultralytics, навчена на іншому датасеті,
напр. CrowdHuman) — нового коду не треба: `--detector yolo_coco --detector-param
model=models/crowdhuman_yolov8n.pt`. Назви класів ultralytics бере з самих ваг
(`classes=person` працює, якщо в моделі є такий клас). Для ONNX назви класів — COCO.

**Окрема назва в списку** — кілька рядків у новому файлі `tracker/detection/<ім'я>.py`:

```python
from .base import DETECTORS
from .yolo import YoloDetector


@DETECTORS.register("yolo_vehicles", title="YOLO: транспорт", sim_ok=False,
                    tip="Автомобілі, автобуси, вантажівки, мотоцикли (COCO)")
class YoloVehicleDetector(YoloDetector):
    def __init__(self, classes="car,bus,truck,motorcycle", **params):
        super().__init__(classes=classes, **params)
```

**Нова нейромережа з іншим форматом виходу** — нащадок `NNDetector`, якому треба лише
завантажити модель і реалізувати `_infer(frame) -> (xyxy, score, cls)` у пікселях
кадру; рамки в `Detection`, `label`, `aim`, сортування і прогрів зробить базовий клас:

```python
import cv2
from .base import DETECTORS
from ._nn import NNDetector, filter_and_nms, letterbox, onnx_net, resolve_model, unletterbox


@DETECTORS.register("my_net", title="Моя мережа", tip="...", sim_ok=False)
class MyNetDetector(NNDetector):
    names = ("person", "head")          # назви класів моделі (для label і classes=...)

    def __init__(self, model="my_net.onnx", conf=0.4, iou=0.5, classes=None, **kw):
        super().__init__(conf, iou, classes, **kw)
        self.net, self.backend = onnx_net(resolve_model(model))   # важке -- тут, не на рівні модуля
        self.warmup()

    def _infer(self, frame):
        img, scale, pad = letterbox(frame, 640)
        self.net.setInput(cv2.dnn.blobFromImage(img, 1 / 255, swapRB=True))
        xyxy, score, cls = my_decode(self.net.forward())          # формат конкретної моделі
        xyxy, score, cls = filter_and_nms(xyxy, score, cls, self.conf, self.iou, self.classes)
        return unletterbox(xyxy, scale, pad, frame.shape[1], frame.shape[0]), score, cls
```

Детектор без нейромережі — нащадок `Detector` з методом `detect` (як `red_blob.py`).
Після цього новий ключ сам з'являється в `--detector`, у GUI і в `config.json`; інші файли
змінювати не треба. Вимоги: повертати всі об'єкти (не лише один), `timestamp` —
переданий час кадру, `label` — назва класу; не змінювати сам кадр.

## 5. Огляд готових моделей і датасетів

Цифри — з джерел (розділ 12), не перевірялися тут, крім швидкості в розділі 10.
mAP — COCO val2017, mAP50-95 по всіх 80 класах (окремого AP для класу person
виробники не публікують). Час CPU — з таблиць Ultralytics: ONNX Runtime на CPU
інстансу Amazon EC2 P4d; T4 — TensorRT FP16.

| Модель | Датасет | mAP50-95 | Параметри | CPU ONNX, мс | T4 TensorRT, мс | Формат | Ліцензія | Як отримати |
|---|---|---|---|---|---|---|---|---|
| YOLO26n | COCO | 40.9 (e2e 40.1) | 2.4 M | 38.9 | 1.7 | pt → onnx; NMS-free | AGPL-3.0 / Enterprise | ultralytics, `get_models.py yolo26n` |
| YOLO26s | COCO | 48.6 | 9.5 M | 87.2 | 2.5 | pt → onnx | AGPL-3.0 | те саме |
| **YOLO11n** | COCO | 39.5 | 2.6 M | 56.1 | 1.5 | pt → onnx | AGPL-3.0 / Enterprise | `get_models.py yolo11n` |
| YOLO11s | COCO | 47.0 | 9.4 M | 90.0 | 2.5 | pt → onnx | AGPL-3.0 | те саме |
| YOLOv8n | COCO | 37.3 | 3.2 M | 80.4 | 0.99 (A100) | pt → onnx | AGPL-3.0 | `get_models.py yolov8n` |
| YOLOv5nu / YOLOv5n | COCO | — | — | — | — | pt → onnx | AGPL-3.0 | ultralytics (підтримується `decode_yolo`) |
| RT-DETR-L | COCO | 53.0 | — | — | 114 кадр/с на T4 | pt (ultralytics) | AGPL-3.0 (ваги Ultralytics), Apache-2.0 (код Baidu) | ultralytics `rtdetr-l.pt` |
| YOLO-NAS S | COCO | — | — | — | — | super-gradients | ваги — некомерційна ліцензія Deci | не рекомендовано |
| YOLOX-Nano | COCO | 25.8 (вхід 416) | 0.91 M | — | — | onnx (готовий) | Apache-2.0 | `get_models.py yolox_nano` |
| **YOLOX-Tiny** | COCO | 32.8 (вхід 416) | 5.06 M | — | — | onnx (готовий) | Apache-2.0 | `get_models.py yolox_tiny` |
| YOLOX-S | COCO | 40.5 | 9.0 M | — | — | onnx (готовий) | Apache-2.0 | `get_models.py yolox_s` |
| NanoDet-Plus-m 320 | COCO | 27.0 | 1.17 M | 5.25 (i7-8700, OpenVINO) | — | onnx (реліз) | Apache-2.0 | реліз GitHub RangiLyu/nanodet |
| MobileNet-SSD | COCO → VOC0712 | mAP VOC 72.7 (IoU 0.5) | — | — | — | Caffe | MIT | GitHub chuanqi305 — **не завантажується** в OpenCV 5 (немає Caffe-імпортера) |
| HOG + SVM | INRIA Person | — | — | — | — | вбудований в OpenCV ≤ 4.x / contrib 5.x | Apache-2.0 (OpenCV) | `cv2.HOGDescriptor` |

Моделі, навчені саме на людях:

| Датасет | Обсяг | Готові ваги YOLO | Примітка |
|---|---|---|---|
| CrowdHuman | 15 000 train / 4 370 val / 5 000 test зображень, ~340 тис. людей у train; рамки повного тіла, видимої частини і голови | є лише в сторонніх репозиторіях (YOLOv5m, YOLOv8n «person + head»), ліцензія ваг здебільшого не вказана | натовпи, перекриття; умови використання датасету — на сайті проєкту |
| CityPersons | 5 000 зображень Cityscapes, ~35 тис. людей | готових YOLO-ваг з чіткою ліцензією не знайдено | пішоходи з автомобіля; умови — ліцензія Cityscapes |
| WiderPerson | 13 382 зображення, ~400 тис. анотацій | не знайдено | щільні натовпи |

Для нашої задачі (одна-кілька людей у кімнаті чи на вулиці, камера на рівні людини)
клас person COCO достатній: це найчисленніший клас COCO, люди в різних позах,
масштабах і сценах. Спеціалізовані моделі CrowdHuman корисні для натовпів і перекриттів, але
мають сумнівні ліцензії ваг і потребують окремої перевірки; підключаються без коду
(`yolo_coco` з `model=...`).

## 6. Рекомендація

Вимога: ≥ 20 кадр/с на ноутбуці з GTX 1660 Ti, кадр 640×480.

1. **Основна — `yolo_person` з `yolo11n.pt`** (бекенд ultralytics, GPU, за замовчуванням):
   найкраще співвідношення точності й швидкості серед nano-моделей; на GTX 1660 Ti навіть з
   повністю завантаженим іншими процесами CPU `detect()` займає 26–45 мс (22–38 кадр/с), а
   сама мережа — ≈ 4 мс (розділ 10). Отже, вимога ≥ 20 кадр/с виконується навіть під
   навантаженням, а на вільному ноутбуці запас має бути більшим (не заміряно). YOLOv8n — так само швидка, але менш точна (mAP 37.3 проти 39.5).
   `yolo26n.pt` (новіша, mAP 40.9) на тестовому фото знайшла і людину, обрізану краєм
   кадру, але через ultralytics на GPU тут повільніша (44–56 мс): брати, якщо запас за
   часом є.
2. **Без torch (лише CPU)** — `yolox_person` з `yolox_nano.onnx` — найшвидший варіант на CPU
   (41–114 мс, 9–24 кадр/с залежно від завантаження), точність нижча (mAP 25.8). ONNX
   YOLO11n/26n через `cv2.dnn` на цьому CPU — 2–4 кадр/с, лише для перевірки без GPU.
3. **Якщо AGPL-3.0 неприйнятна** (закритий код, комерційне використання) — `yolox_person`
   (Apache-2.0): `yolox_nano`/`yolox_tiny`; на GPU YOLOX через `cv2.dnn` потребує OpenCV,
   зібраного з CUDA (або onnxruntime-gpu — не реалізовано).
4. `hog_person` — лише демонстрація класичного підходу (для порівняння в роботі); у
   OpenCV 5.0 без contrib недоступний.

## 7. Ліцензії

- **Ultralytics (YOLOv5u/v8/11/26, RT-DETR у їхньому пакеті)** — AGPL-3.0 або платна
  Enterprise License. За AGPL-3.0 під неї підпадає і код, і ваги, зокрема донавчені.
  Наслідки для МКР: використовувати в дослідженні й відкритому коді можна; якщо
  програму з ultralytics **поширюють** (передають комусь, публікують збірку) або надають
  як мережевий сервіс, увесь її код має бути відкритий під AGPL-3.0 (із вихідними
  кодами для отримувачів). Сам текст роботи й результати експериментів ліцензією не
  обмежені. Ultralytics також пропонує окрему студентську ліцензію (Student Software
  License) для студентських досліджень і дипломних робіт на час навчання. Якщо
  репозиторій МКР буде закритим і поширюватиметься — обрати `yolox_person`
  (Apache-2.0) або отримати ліцензію Ultralytics. Цей проєкт імпортує ultralytics лише в
  конструкторі, тож без нього (ONNX/YOLOX) AGPL-код не використовується; ONNX-файли,
  експортовані з ваг Ultralytics, лишаються похідними від AGPL-ваг.
- **YOLOX (Megvii)** — Apache-2.0 для коду і ваг: будь-яке використання, зокрема
  закрите, зі збереженням повідомлення про авторство й тексту ліцензії.
- **NanoDet** — Apache-2.0; **MobileNet-SSD (chuanqi305)** — MIT.
- **YOLO-NAS** — код super-gradients Apache-2.0, але ваги — під окремою некомерційною
  ліцензією Deci; для роботи, що може стати продуктом, не рекомендовано.
- **Датасети**: COCO — анотації CC BY 4.0 (зображення — ліцензії Flickr). Умови CrowdHuman,
  CityPersons (Cityscapes), WiderPerson і ліцензії сторонніх ваг на них треба перевіряти
  окремо: у знайдених репозиторіях ліцензія ваг здебільшого не вказана.
- **torch** — BSD-3-Clause, **OpenCV** — Apache-2.0.

## 8. Встановлення

```
pip install opencv-python numpy pyserial PySide6      # базові (уже є)
pip install ultralytics                               # бекенд ultralytics (тягне torch, ~200 МБ CPU-збірка)
```

`pip install ultralytics` у Windows ставить **CPU-збірку torch** (`torch.cuda.is_available()
→ False`). Для GPU поставте CUDA-збірку з індексу PyTorch (перевірено для Python 3.14,
драйвер NVIDIA з підтримкою CUDA 13.x, GTX 1660 Ti):

```
pip install --force-reinstall --no-deps torch==2.15.0+cu132 torchvision --index-url https://download.pytorch.org/whl/cu132
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Колесо ~2 ГБ. Перелік збірок — https://download.pytorch.org/whl/ (`cu126`, `cu128`,
`cu130`, `cu132`; для Python 3.14 у `cu130` найновіша — 2.14.1). Для старих драйверів —
індекс зі старішою CUDA (`cu126`).

**Без torch** (лише ONNX через `cv2.dnn`): нічого, крім `opencv-python`, не треба. ONNX-файли
YOLO11/26 експортуються там, де ultralytics є (`tools/get_models.py ... --onnx`), і
копіюються в `models/`; ONNX YOLOX завантажуються напряму.

**HOG** у OpenCV 5.0 перенесено в `opencv_contrib` (модуль `xobjdetect`): потрібен
`opencv-contrib-python` **замість** `opencv-python` (обидва пакети одночасно ставити не
можна — вони перекривають один одного) або OpenCV 4.x.

## 9. Отримання моделей

```
python tools/get_models.py --list                       # каталог: опис, джерело, ліцензія
python tools/get_models.py                              # yolo11n.pt + yolo11n.onnx, yolox_tiny.onnx
python tools/get_models.py yolo26n yolov8n --onnx       # інші ваги Ultralytics + ONNX
python tools/get_models.py yolox_nano yolox_s           # готові ONNX YOLOX (без torch)
```

Усе зберігається в `models/` (у `.gitignore`, не комітиться). Скрипт друкує, що й куди
завантажено, і ліцензію. Ваги Ultralytics завантажує сам пакет (з
`github.com/ultralytics/assets`), ONNX — експорт `model.export(format="onnx", opset=17,
simplify=True)` (пакети `onnx`, `onnxslim` ultralytics доставляє сам). Якщо `.pt` у
`models/` немає, `yolo_person` з бекендом ultralytics завантажить його сам під час
першого запуску.

## 10. Виміряна швидкість і перевірка

**Умови.** Ноутбук: Intel Core i5-10300H (4 ядра / 8 потоків), NVIDIA GTX 1660 Ti 6 ГБ,
Windows 11; Python 3.14.7, OpenCV 5.0.0 (pip, без CUDA), torch 2.15.0+cu132
(`torch.cuda.is_available() = True`), ultralytics 8.4.220. **Під час усіх замірів CPU був
завантажений на 80–100 % іншими процесами** (паралельні прогони симуляції інших гілок,
до 7 процесів Python), тому числа — песимістична оцінка з великим розкидом між
прогонами; на вільному ноутбуці час буде меншим. Повторити:
`python tools/bench_detectors.py` (див. нижче).

**Методика.** Тестові фото з пакета ultralytics (`bus.jpg` 810×1080 — 4 людини, одна
обрізана лівим краєм; `zidane.jpg` 1280×720 — 2 людини), вписані в кадр 640×480, як з
камери. Для кожного детектора — створення з прогрівом, потім `detect()` 50 разів на кожному
фото; у таблиці — діапазон середнього часу `detect()` (з NMS і перетворенням у
`Detection`) за 2–3 прогони і обидва фото.

| Детектор, модель | Бекенд, пристрій | `detect()`, мс | кадр/с | Людей: bus / zidane |
|---|---|---|---|---|
| `yolo_person`, YOLO11n | ultralytics, GPU FP32 | 26–45 | 22–38 | 3 / 2 |
| `yolo_person`, YOLO11n, `half=true` | ultralytics, GPU FP16 | 29–46 | 22–34 | 3 / 2 |
| `yolo_person`, YOLOv8n | ultralytics, GPU | 30–40 | 25–33 | 3 / 2 |
| `yolo_person`, YOLO26n | ultralytics, GPU | 44–56 | 18–23 | **4** / 2 |
| `yolo_person`, YOLO11n | ultralytics, CPU (torch) | медіана 146–404 | 2–7 | 3 / 2 |
| `yolo_person`, YOLO26n | ultralytics, CPU (torch) | медіана 143–714 | 1–7 | 4 / 2 |
| `yolo_person`, `yolo11n.onnx` | cv2.dnn, CPU | 240–508 | 2–4 | 3 / 2 |
| `yolo_person`, `yolo26n.onnx` | cv2.dnn, CPU | 312–465 | 2–3 | 4 / 2 |
| `yolo_person`, `yolov8n.onnx` | cv2.dnn, CPU | 402–522 | 2 | 3 / 2 |
| `yolox_person`, YOLOX-Nano (416) | cv2.dnn, CPU | 41–114 | 9–24 | 3 / 2 |
| `yolox_person`, YOLOX-Tiny (416) | cv2.dnn, CPU | 180–410 | 2–6 | **4** / 2 |
| `yolox_person`, YOLOX-S (640) | cv2.dnn, CPU | 395–1530 | 1–3 | 3 / 2 |
| `hog_person` | — | не заміряно: у OpenCV 5.0.0 немає `HOGDescriptor` | | |

Хибних спрацювань на цих фото не було; рамки перевірено візуально (кадри з
`draw_overlay`). Впевненість людей — 0.6–0.9 (`conf ≥ 0.4`). `yolo_coco` з
`classes=person,bus,tie` на тих самих фото дає ще автобус і краватку з тим самим
часом, що й `yolo_person`. `aim=upper` дає рамку голова-плечі (верхні 40 %).

**Чому GPU лише ~30–45 мс.** Сама мережа YOLO11n і YOLO26n на GTX 1660 Ti, записана в
CUDA graph (без витрат Python на запуск ядер), займає **≈ 4.0 мс** на кадр 640×480. Решта
— запуск кількох сотень ядер з Python і пре/постобробка ultralytics, тобто робота CPU, яка
під навантаженням іншими процесами сповільнюється в рази (ultralytics `r.speed`: попередня
обробка ≈ 1 мс, мережа 19–31 мс, постобробка 3–5 мс). FP16 на GTX 1660 Ti (Turing без
тензорних ядер) не прискорює. На вільному CPU слід очікувати помітно менше; якщо знадобиться —
резерв: CUDA graph / TensorRT (`model.export(format="engine")`).

**Перший кадр.** Прогрів у конструкторі на кадрі з людьми (`warmup_frame`) зменшив час
першого `detect()` на GPU з 130–170 мс (прогрів на чорному кадрі) до 45–80 мс; далі
стрибків немає. Створення `yolo_person` з першим імпортом torch і ініціалізацією CUDA —
10–18 с, наступні в тому самому процесі — 0.5–3 с.

**Жива камера** (вбудована камера ноутбука, 640×480, без серво і без `main.py`): 10 с з
`yolo_person` (GPU) — 120 кадрів, `detect()` у середньому 34 мс; кадр/с обмежувала
камера (≈ 15 кадр/с у темряві). Повний конвеєр `build_pipeline(source="camera",
driver="virtual", detector="yolo_person")` — 131 кадр за 5 с (≈ 26 кадр/с). Сцена була
темна (середня яскравість ≈ 9 з 255), людей у кадрі не було — детекцій 0, хибних
спрацювань теж 0. Перевірку з людиною в кадрі треба зробити на установці.

**GUI** (`QT_QPA_PLATFORM=offscreen`): у групі «Конвеєр» список детекторів — `hog_person`
(з позначкою «недоступний у цьому OpenCV»), `red_blob`, `yolo_coco`, `yolo_person`,
`yolox_person`; для детекторів людей у режимі симуляції видно попередження «працює лише з
реальною камерою…», для реальної камери — ні. `build_pipeline` у симуляції з
`yolox_person` друкує попередження і працює (детекцій 0).

**Повторити заміри:**

```
python tools/bench_detectors.py                                    # yolo_person, yolox_person на фото ultralytics
python tools/bench_detectors.py --n 100 --out bench_out yolo_person "yolo_person:model=yolo26n.pt" \
    "yolo_person:device=cpu" "yolo_person:model=yolo11n.onnx" "yolox_person:model=yolox_nano.onnx"
python tools/bench_detectors.py --images <тека з фото> yolo_person
```

## 11. Обмеження

- **Людина в симуляції не моделюється** (рішення користувача): детектори людей
  `sim_ok=False`, у симуляції GUI попереджає, а камера стоятиме.
- `cv2.dnn` у pip-збірці OpenCV — лише CPU; ONNX-бекенд на цьому ноутбуці дає 2–4
  кадр/с для YOLO11n/26n (розділ 10). GPU — лише через ultralytics + torch з CUDA.
- Заміри швидкості зроблено під повним навантаженням CPU іншими процесами — це
  песимістична оцінка; повторити на вільному ноутбуці (`tools/bench_detectors.py`).
- Перевірки з людиною перед живою камерою не було (сцена була темна) — лише фото.
- ONNX-моделі мають фіксований вхід (640×640, YOLOX nano/tiny — 416×416); `imgsz` має
  збігатися з експортом. Ultralytics з `.pt` для кадру 640×480 використовує
  прямокутний вхід 640×480 (менше обчислень).
- Для ONNX назви класів — COCO; для моделі з іншими класами задайте `names` у
  нащадку `NNDetector` або використовуйте `.pt` через ultralytics.
- `aim=upper` вважає людину вертикальною: для людини, що лежить або нахилилася,
  верхня частина рамки — не голова.
- Перший запуск ultralytics із CUDA: створення детектора з прогрівом — кілька секунд
  (імпорт torch, ініціалізація CUDA); у GUI «Старт» відповідає після цього.
- HOG (`hog_person`) — лише люди на повний зріст, вертикальні, вищі за ~128 px;
  повільний; у OpenCV 5.0 без contrib недоступний (у списку з позначкою).
- Детектор не відстежує людей між кадрами (`track_id` виставляє селектор).
- Ліцензія Ultralytics — AGPL-3.0 (розділ 7).

## 12. Джерела

- Ultralytics YOLO26 — https://docs.ultralytics.com/models/yolo26/ (таблиця COCO: mAP, CPU ONNX, T4, параметри; ліцензія).
- Ultralytics YOLO11 — https://docs.ultralytics.com/models/yolo11/ .
- Ultralytics YOLOv8 — https://docs.ultralytics.com/models/yolov8/ (YOLOv8n: 37.3 mAP, 80.4 мс CPU ONNX, 3.2 M).
- RT-DETR в Ultralytics — https://docs.ultralytics.com/models/rtdetr/ (RT-DETR-L 53.0 mAP, 114 кадр/с на T4).
- Ліцензії Ultralytics — https://www.ultralytics.com/license ; студентська — https://www.ultralytics.com/legal/ultralytics-student-software-license-terms .
- YOLO-NAS: порівняння й ліцензія ваг — https://playground.roboflow.com/models/compare/rt-detr-vs-yolo-nas (файл LICENSE.YOLONAS.md у super-gradients).
- Megvii YOLOX — https://github.com/Megvii-BaseDetection/YOLOX (Apache-2.0; Nano 25.8, Tiny 32.8, S 40.5 mAP), ONNX — реліз 0.1.1rc0.
- NanoDet — https://github.com/RangiLyu/nanodet (Apache-2.0; NanoDet-Plus-m 320: 27.0 mAP, 5.25 мс i7-8700).
- MobileNet-SSD — https://github.com/chuanqi305/MobileNet-SSD (MIT; mAP 72.7 VOC0712); OpenVINO OMZ — https://docs.openvino.ai/2023.3/omz_models_model_mobilenet_ssd.html .
- N. Dalal, B. Triggs. Histograms of Oriented Gradients for Human Detection. CVPR 2005 — https://courses.cs.washington.edu/courses/cse576/12sp/notes/CVPR2005_HOG.pdf .
- CrowdHuman — https://arxiv.org/abs/1805.00123 ; CityPersons — https://arxiv.org/abs/1702.05693 ; WiderPerson — https://arxiv.org/abs/1909.12118 .
- Сторонні ваги CrowdHuman — https://github.com/jahongir7174/YOLOv8-human , https://github.com/SerBad/yolov5-crowdhuman .
- Збірки PyTorch з CUDA — https://download.pytorch.org/whl/ .
