"""Завантаження готових ваг детекторів людей і облич у models/ (і експорт YOLO в ONNX).

    python tools/get_models.py --list                 # що є в каталозі
    python tools/get_models.py                        # yolo11n.pt (+ yolo11n.onnx, якщо можна) і yolox_tiny.onnx
    python tools/get_models.py yolo26n --onnx         # ваги Ultralytics і експорт в ONNX
    python tools/get_models.py yolox_nano yolox_s     # готові ONNX Megvii (Apache-2.0), без torch
    python tools/get_models.py yunet                  # детектор облич YuNet (OpenCV Zoo, MIT), ~0.2 МБ

Ваги Ultralytics (yolo*.pt) завантажує сам пакет ultralytics; ONNX з них --
експорт ultralytics (export format=onnx; пакети onnx/onnxslim ultralytics
доставляє сам). ONNX YOLOX -- прямо з релізу Megvii на GitHub.
Ваги не комітяться (models/ у .gitignore).
"""

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

AGPL = ("AGPL-3.0 (Ultralytics): код і ваги; для відкритого навчального проєкту/МКР допустимо, "
        "але програма, що їх використовує й поширюється (або надається як мережевий сервіс), "
        "має бути відкрита під AGPL-3.0; для закритого/комерційного -- Enterprise License")
APACHE = "Apache-2.0 (Megvii YOLOX): дозволяє будь-яке використання із збереженням повідомлення про авторство"
MIT_YUNET = "MIT (OpenCV Zoo, YuNet, Shiqi Yu та ін.): дозволяє будь-яке використання із збереженням повідомлення"
YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/{}.onnx"
# Файли, що мають власну назву й адресу (не за шаблоном YOLOX).
URLS = {
    "yunet": ("face_detection_yunet_2023mar.onnx",
              "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
              "face_detection_yunet_2023mar.onnx"),
}

# назва -> (тип, ліцензія, опис)
CATALOG = {
    "yolo11n": ("ultralytics", AGPL, "YOLO11 nano, COCO, mAP50-95 39.5, 2.6 M параметрів"),
    "yolo11s": ("ultralytics", AGPL, "YOLO11 small, COCO, mAP50-95 47.0, 9.4 M"),
    "yolo26n": ("ultralytics", AGPL, "YOLO26 nano, COCO, mAP50-95 40.9, 2.4 M, end-to-end без NMS"),
    "yolo26s": ("ultralytics", AGPL, "YOLO26 small, COCO, mAP50-95 48.6, 9.5 M"),
    "yolov8n": ("ultralytics", AGPL, "YOLOv8 nano, COCO, mAP50-95 37.3, 3.2 M"),
    "yolox_nano": ("url", APACHE, "YOLOX-Nano, COCO, вхід 416, mAP 25.8, 0.91 M"),
    "yolox_tiny": ("url", APACHE, "YOLOX-Tiny, COCO, вхід 416, mAP 32.8, 5.06 M"),
    "yolox_s": ("url", APACHE, "YOLOX-S, COCO, вхід 640, mAP 40.5, 9.0 M"),
    "yunet": ("url", MIT_YUNET, "YuNet 2023mar -- обличчя (WIDER Face), 75 тис. параметрів, CPU ~2–10 мс; "
                                "детектор yunet_face"),
}
DEFAULT = ["yolo11n", "yolox_tiny", "yunet"]


def _size(path):
    return f"{path.stat().st_size / 1e6:.1f} МБ"


def get_ultralytics(name, onnx, imgsz):
    try:
        from ultralytics import YOLO
    except ImportError:
        print(f"  {name}: пропущено -- немає пакета ultralytics (pip install ultralytics). "
              "Без нього можна взяти YOLOX: python tools/get_models.py yolox_tiny")
        return False
    pt = MODELS_DIR / f"{name}.pt"
    model = YOLO(str(pt))  # відомі ваги ultralytics завантажує саме за цим шляхом
    if not pt.is_file():  # про всяк випадок: старі версії клали файл у поточну теку
        here = Path.cwd() / pt.name
        if here.is_file():
            shutil.move(str(here), pt)
    print(f"  {pt} ({_size(pt)})")
    if onnx:
        out = Path(model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, verbose=False))
        target = MODELS_DIR / out.name
        if out.resolve() != target.resolve():
            shutil.move(str(out), target)
        print(f"  {target} ({_size(target)}), вхід {imgsz}×{imgsz} -- для backend=onnx (cv2.dnn)")
    return True


def get_url(name):
    fname, url = URLS.get(name, (f"{name}.onnx", YOLOX_URL.format(name)))
    target = MODELS_DIR / fname
    if target.is_file():
        print(f"  {target} уже є ({_size(target)})")
        return True
    print(f"  {url}")
    tmp = target.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    if tmp.stat().st_size < 10_000 or tmp.read_bytes()[:40].startswith(b"version https://git-lfs"):
        tmp.unlink()
        raise RuntimeError("отримано вказівник Git LFS замість файлу моделі -- завантажте вручну: " + url)
    tmp.replace(target)
    print(f"  {target} ({_size(target)})")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Завантаження готових моделей детекції людей і облич у models/.")
    ap.add_argument("names", nargs="*", help=f"моделі з каталогу (за замовч. {' '.join(DEFAULT)})")
    ap.add_argument("--onnx", action="store_true",
                    help="експортувати ваги Ultralytics ще й в ONNX (для cv2.dnn без torch); "
                         "без імен моделей -- увімкнено")
    ap.add_argument("--imgsz", type=int, default=640, help="розмір входу ONNX-експорту (640)")
    ap.add_argument("--list", action="store_true", help="показати каталог і вийти")
    args = ap.parse_args(argv)

    if args.list:
        for n, (kind, lic, desc) in CATALOG.items():
            print(f"{n:11s} {desc}\n{'':11s} джерело: {kind}; ліцензія: {lic.split(':')[0]}")
        return 0
    names = args.names or DEFAULT
    onnx = args.onnx or not args.names
    unknown = [n for n in names if n not in CATALOG]
    if unknown:
        ap.error(f"невідомі моделі: {', '.join(unknown)}; див. --list")
    MODELS_DIR.mkdir(exist_ok=True)
    ok = True
    for n in names:
        kind, lic, desc = CATALOG[n]
        print(f"{n}: {desc}")
        try:
            done = get_ultralytics(n, onnx, args.imgsz) if kind == "ultralytics" else get_url(n)
        except Exception as exc:  # noqa: BLE001 -- мережа, експорт: повідомити й іти далі
            print(f"  помилка: {type(exc).__name__}: {exc}")
            done = False
        if done:
            print(f"  ліцензія: {lic}")
        ok &= done
    print(f"Моделі в {MODELS_DIR}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
