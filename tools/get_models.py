"""Downloading ready weights of person and face detectors into models/ (and exporting YOLO to ONNX).

    python tools/get_models.py --list                 # what is in the catalog
    python tools/get_models.py                        # yolo11n.pt (+ yolo11n.onnx, if possible) and yolox_tiny.onnx
    python tools/get_models.py yolo26n --onnx         # Ultralytics weights and export to ONNX
    python tools/get_models.py yolox_nano yolox_s     # ready Megvii ONNX (Apache-2.0), no torch
    python tools/get_models.py yunet                  # YuNet face detector (OpenCV Zoo, MIT), ~0.2 MB

Ultralytics weights (yolo*.pt) are downloaded by the ultralytics package itself; ONNX from them --
ultralytics export (export format=onnx; the onnx/onnxslim packages are installed by
ultralytics itself). YOLOX ONNX -- directly from the Megvii release on GitHub.
Weights are not committed (models/ is in .gitignore).
"""

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

AGPL = ("AGPL-3.0 (Ultralytics): code and weights; acceptable for an open educational project/thesis, "
        "but a program that uses them and is distributed (or provided as a network service) "
        "must be open under AGPL-3.0; for closed/commercial use -- Enterprise License")
APACHE = "Apache-2.0 (Megvii YOLOX): permits any use while preserving the attribution notice"
MIT_YUNET = "MIT (OpenCV Zoo, YuNet, Shiqi Yu et al.): permits any use while preserving the notice"
YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/{}.onnx"
# Files that have their own name and address (not following the YOLOX pattern).
URLS = {
    "yunet": ("face_detection_yunet_2023mar.onnx",
              "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
              "face_detection_yunet_2023mar.onnx"),
}

# name -> (type, license, description)
CATALOG = {
    "yolo11n": ("ultralytics", AGPL, "YOLO11 nano, COCO, mAP50-95 39.5, 2.6 M parameters"),
    "yolo11s": ("ultralytics", AGPL, "YOLO11 small, COCO, mAP50-95 47.0, 9.4 M"),
    "yolo26n": ("ultralytics", AGPL, "YOLO26 nano, COCO, mAP50-95 40.9, 2.4 M, end-to-end without NMS"),
    "yolo26s": ("ultralytics", AGPL, "YOLO26 small, COCO, mAP50-95 48.6, 9.5 M"),
    "yolov8n": ("ultralytics", AGPL, "YOLOv8 nano, COCO, mAP50-95 37.3, 3.2 M"),
    "yolox_nano": ("url", APACHE, "YOLOX-Nano, COCO, input 416, mAP 25.8, 0.91 M"),
    "yolox_tiny": ("url", APACHE, "YOLOX-Tiny, COCO, input 416, mAP 32.8, 5.06 M"),
    "yolox_s": ("url", APACHE, "YOLOX-S, COCO, input 640, mAP 40.5, 9.0 M"),
    "yunet": ("url", MIT_YUNET, "YuNet 2023mar -- faces (WIDER Face), 75 k parameters, CPU ~2–10 ms; "
                                "detector yunet_face"),
}
DEFAULT = ["yolo11n", "yolox_tiny", "yunet"]


def _size(path):
    return f"{path.stat().st_size / 1e6:.1f} MB"


def get_ultralytics(name, onnx, imgsz):
    try:
        from ultralytics import YOLO
    except ImportError:
        print(f"  {name}: skipped -- no ultralytics package (pip install ultralytics). "
              "Without it you can take YOLOX: python tools/get_models.py yolox_tiny")
        return False
    pt = MODELS_DIR / f"{name}.pt"
    model = YOLO(str(pt))  # ultralytics downloads known weights exactly to this path
    if not pt.is_file():  # just in case: old versions put the file into the current folder
        here = Path.cwd() / pt.name
        if here.is_file():
            shutil.move(str(here), pt)
    print(f"  {pt} ({_size(pt)})")
    if onnx:
        out = Path(model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, verbose=False))
        target = MODELS_DIR / out.name
        if out.resolve() != target.resolve():
            shutil.move(str(out), target)
        print(f"  {target} ({_size(target)}), input {imgsz}×{imgsz} -- for backend=onnx (cv2.dnn)")
    return True


def get_url(name):
    fname, url = URLS.get(name, (f"{name}.onnx", YOLOX_URL.format(name)))
    target = MODELS_DIR / fname
    if target.is_file():
        print(f"  {target} already present ({_size(target)})")
        return True
    print(f"  {url}")
    tmp = target.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    if tmp.stat().st_size < 10_000 or tmp.read_bytes()[:40].startswith(b"version https://git-lfs"):
        tmp.unlink()
        raise RuntimeError("got a Git LFS pointer instead of the model file -- download it manually: " + url)
    tmp.replace(target)
    print(f"  {target} ({_size(target)})")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Downloading ready person and face detection models into models/.")
    ap.add_argument("names", nargs="*", help=f"models from the catalog (default {' '.join(DEFAULT)})")
    ap.add_argument("--onnx", action="store_true",
                    help="also export the Ultralytics weights to ONNX (for cv2.dnn without torch); "
                         "without model names -- enabled")
    ap.add_argument("--imgsz", type=int, default=640, help="input size of the ONNX export (640)")
    ap.add_argument("--list", action="store_true", help="show the catalog and exit")
    args = ap.parse_args(argv)

    if args.list:
        for n, (kind, lic, desc) in CATALOG.items():
            print(f"{n:11s} {desc}\n{'':11s} source: {kind}; license: {lic.split(':')[0]}")
        return 0
    names = args.names or DEFAULT
    onnx = args.onnx or not args.names
    unknown = [n for n in names if n not in CATALOG]
    if unknown:
        ap.error(f"unknown models: {', '.join(unknown)}; see --list")
    MODELS_DIR.mkdir(exist_ok=True)
    ok = True
    for n in names:
        kind, lic, desc = CATALOG[n]
        print(f"{n}: {desc}")
        try:
            done = get_ultralytics(n, onnx, args.imgsz) if kind == "ultralytics" else get_url(n)
        except Exception as exc:  # noqa: BLE001 -- network, export: report and move on
            print(f"  error: {type(exc).__name__}: {exc}")
            done = False
        if done:
            print(f"  license: {lic}")
        ok &= done
    print(f"Models in {MODELS_DIR}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
