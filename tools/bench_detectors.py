"""Speed and output of detectors on photos -- without a camera, servos and main.py.

    python tools/bench_detectors.py                          # yolo_person, yolox_person on ultralytics photos
    python tools/bench_detectors.py --images photos/ --n 100 \\
        yolo_person "yolo_person:model=yolo26n.pt" "yolo_person:device=cpu" \\
        "yolo_person:model=yolo11n.onnx" "yolox_person:model=yolox_nano.onnx"
    python tools/bench_detectors.py --out bench_out/ ...      # also frames with boxes (draw_overlay)

Detector specification: key[:param=value;param=value] (like --detector-param).
Each photo is fitted into a 640×480 frame (as from the camera). For each detector it prints
the number of objects, the time of the first detect() after warm-up and the mean/median/p95 over --n
calls, and at the end -- a Markdown table. CPU load from other processes strongly
affects the GPU variant as well (launching CUDA kernels from Python), so measure on an idle computer.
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
    """Fits a photo into a w×h frame preserving the aspect ratio (gray padding)."""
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
        sys.exit("No ultralytics -- specify a folder with photos: --images <folder>")
    return Path(spec.origin).parent / "assets"


def load_images(folder):
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    # imdecode from bytes: cv2.imread on Windows does not open paths with Cyrillic.
    return {p.stem: to_frame(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)) for p in paths}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Detector benchmarks on photos.")
    ap.add_argument("specs", nargs="*", default=["yolo_person", "yolox_person"],
                    help="detector key[:k=v;k=v]")
    ap.add_argument("--images", help="folder with photos (default: assets of the ultralytics package)")
    ap.add_argument("--n", type=int, default=50, help="detect() calls per photo (50)")
    ap.add_argument("--out", help="folder for frames with boxes")
    args = ap.parse_args(argv)

    frames = load_images(args.images or default_images())
    if not frames:
        sys.exit("No photos")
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
        print(f"== {spec}: {desc}; creation with warm-up {t_init:.2f} s")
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
            print(f"   {fname}: objects {len(dets)} (people {n_person}); first {first:.1f} ms, "
                  f"mean {ms.mean():.1f}, median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f} ms")
            rows.append((spec, fname, len(dets), n_person, ms.mean(), np.median(ms), np.percentile(ms, 95)))
            if out:
                img = draw_overlay(frame, dets[0] if dets else None, None, 0, 0, None, dets)
                tag = spec.replace(":", "_").replace(";", "_").replace("=", "-").replace("/", "-")
                ok, buf = cv2.imencode(".png", img)
                buf.tofile(str(out / f"{tag}_{fname}.png"))
    print("\n| Detector | Photo | Objects (people) | Mean, ms | Median, ms | p95, ms | fps |")
    print("|---|---|---|---|---|---|---|")
    for spec, fname, n, p, mean, med, p95 in rows:
        print(f"| `{spec}` | {fname} | {n} ({p}) | {mean:.1f} | {med:.1f} | {p95:.1f} | {1e3 / mean:.0f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
