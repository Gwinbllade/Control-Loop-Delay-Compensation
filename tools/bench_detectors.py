"""Швидкість і результат детекторів на фото -- без камери, серво і main.py.

    python tools/bench_detectors.py                          # yolo_person, yolox_person на фото ultralytics
    python tools/bench_detectors.py --images фото/ --n 100 \\
        yolo_person "yolo_person:model=yolo26n.pt" "yolo_person:device=cpu" \\
        "yolo_person:model=yolo11n.onnx" "yolox_person:model=yolox_nano.onnx"
    python tools/bench_detectors.py --out bench_out/ ...      # ще й кадри з рамками (draw_overlay)

Специфікація детектора: ключ[:параметр=значення;параметр=значення] (як --detector-param).
Кожне фото вписується в кадр 640×480 (як з камери). Для кожного детектора друкується
кількість об'єктів, час першого detect() після прогріву і середнє/медіана/p95 за --n
викликів, а наприкінці -- таблиця Markdown. Завантаження CPU іншими процесами сильно
впливає і на GPU-варіант (запуск ядер CUDA з Python), тому міряйте на простому комп'ютері.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tracker.detection import DETECTORS  # noqa: E402
from tracker.pipeline import draw_overlay  # noqa: E402
from tracker.registry import parse_params  # noqa: E402


def to_frame(img, w=640, h=480):
    """Вписує фото в кадр w×h зі збереженням пропорцій (сірі поля)."""
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
    out = np.full((h, w, 3), 40, np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def default_images():
    import importlib.util
    spec = importlib.util.find_spec("ultralytics")
    if spec is None or not spec.origin:
        sys.exit("Немає ultralytics -- задайте теку з фото: --images <тека>")
    return Path(spec.origin).parent / "assets"


def load_images(folder):
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    # imdecode з байтів: cv2.imread у Windows не відкриває шляхи з кирилицею.
    return {p.stem: to_frame(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)) for p in paths}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Заміри детекторів на фото.")
    ap.add_argument("specs", nargs="*", default=["yolo_person", "yolox_person"],
                    help="ключ[:k=v;k=v] детектора")
    ap.add_argument("--images", help="тека з фото (за замовч. assets пакета ultralytics)")
    ap.add_argument("--n", type=int, default=50, help="викликів detect() на фото (50)")
    ap.add_argument("--out", help="тека для кадрів з рамками")
    args = ap.parse_args(argv)

    frames = load_images(args.images or default_images())
    if not frames:
        sys.exit("Немає фото")
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in args.specs:
        name, _, rest = spec.partition(":")
        params = parse_params([kv for kv in rest.split(";") if kv])
        t0 = time.perf_counter()
        det = DETECTORS.create(name, **params)
        t_init = time.perf_counter() - t0
        desc = det.describe() if hasattr(det, "describe") else type(det).__name__
        print(f"== {spec}: {desc}; створення з прогрівом {t_init:.2f} с")
        for fname, frame in frames.items():
            t1 = time.perf_counter()
            det.detect(frame, 0.0)
            first = (time.perf_counter() - t1) * 1e3
            ms = []
            for _ in range(args.n):
                t1 = time.perf_counter()
                dets = det.detect(frame, 0.0)
                ms.append((time.perf_counter() - t1) * 1e3)
            ms = np.array(ms)
            n_person = sum(d.label == "person" for d in dets)
            print(f"   {fname}: об'єктів {len(dets)} (людей {n_person}); перший {first:.1f} мс, "
                  f"середнє {ms.mean():.1f}, медіана {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f} мс")
            rows.append((spec, fname, len(dets), n_person, ms.mean(), np.median(ms), np.percentile(ms, 95)))
            if out:
                img = draw_overlay(frame, dets[0] if dets else None, None, 0, 0, None, dets)
                tag = spec.replace(":", "_").replace(";", "_").replace("=", "-").replace("/", "-")
                ok, buf = cv2.imencode(".png", img)
                buf.tofile(str(out / f"{tag}_{fname}.png"))
    print("\n| Детектор | Фото | Об'єктів (людей) | Середнє, мс | Медіана, мс | p95, мс | кадр/с |")
    print("|---|---|---|---|---|---|---|")
    for spec, fname, n, p, mean, med, p95 in rows:
        print(f"| `{spec}` | {fname} | {n} ({p}) | {mean:.1f} | {med:.1f} | {p95:.1f} | {1e3 / mean:.0f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
