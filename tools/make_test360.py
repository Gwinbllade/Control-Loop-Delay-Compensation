"""Синтетичне 360-відео з відомою правдою (те саме, що «Тестове відео» в каталозі GUI).

Генератор -- tracker/sim/test360.py. З GUI: група «360-відео» -> «Каталог відео…» ->
«Тестове відео» -> «Створити».

    python tools/make_test360.py [--out videos360/test360.mp4] [--size 3840x1920]
                                 [--duration 20] [--fps 30] [--no-target]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracker.sim.test360 import generate  # noqa: E402
from tracker.sim.video_sources import VIDEO_DIR  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(VIDEO_DIR, "test360.mp4"))
    ap.add_argument("--size", default="3840x1920", help="WxH, пропорція 2:1")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--no-target", action="store_true",
                    help="Лише фон, без кулі (для цілі «віртуальний дрон»); розмітка не пишеться")
    args = ap.parse_args(argv)
    size = tuple(int(x) for x in args.size.lower().split("x"))
    video, truth = generate(args.out, size, args.duration, args.fps, target=not args.no_target)
    print(f"Відео: {video} ({size[0]}x{size[1]}), розмітка: {truth or 'немає'}")


if __name__ == "__main__":
    main()
