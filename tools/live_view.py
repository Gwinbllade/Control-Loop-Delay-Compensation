"""Live picture of a running campaign: what the tracker's camera sees now, rebuilt from the run log.

    python tools/live_view.py [runs/campaigns/final_campaign_hil]

Does not touch the running process: reads the tail of truth.csv of the newest run (target position and the angles the
frame was rendered with) and renders the same scene about twice a second. q / Esc -- close.
"""

import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracker.sim import settings  # noqa: E402
from tracker.sim.render import PinholeCamera, Renderer, Mesh  # noqa: E402
from tracker.sim.scene import Scene, drone_mesh  # noqa: E402

PERIOD_S = 0.5
WINDOW = "Kampaniia: kadr kamery (q - zakryty)"


def newest_run(group):
    runs = [p for p in glob.glob(os.path.join(group, "*")) if os.path.isfile(os.path.join(p, "truth.csv"))
            and "__" not in os.path.basename(p)]
    return max(runs, key=lambda p: os.path.getmtime(os.path.join(p, "truth.csv"))) if runs else None


def last_row(path):
    """The last complete line of a CSV that is still being written, as a dict."""
    with open(path, "rb") as fh:
        header = fh.readline().decode("utf-8").strip().split(",")
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - 8192))
        lines = fh.read().decode("utf-8", "replace").splitlines()
    for line in reversed(lines[1:] if size > 8192 else lines[1:]):
        cells = line.split(",")
        if len(cells) == len(header):
            return dict(zip(header, cells))
    return None


def num(row, key):
    try:
        return float(row.get(key, ""))
    except ValueError:
        return None


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else os.path.join("runs", "campaigns", "final_campaign_hil")
    cv2.setNumThreads(1)
    scene = Scene()
    renderer = Renderer(scene.ground)
    cache = {}
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 720)
    while True:
        run = newest_run(group)
        img = np.zeros((480, 640, 3), np.uint8)
        text = ["no runs yet"]
        if run:
            if run not in cache:
                with open(os.path.join(run, "config.json"), encoding="utf-8") as fh:
                    sim = json.load(fh).get("sim") or {}
                cache = {run: (PinholeCamera(sim.get("width", 640), sim.get("height", 480), sim.get("hfov_deg", 60.0),
                                             settings.pivot_position()),
                               Mesh.merge(drone_mesh(sim.get("target_size_m", settings.DEFAULT_TARGET_SIZE_M))))}
            cam, drone = cache[run]
            row = last_row(os.path.join(run, "truth.csv"))
            if row and num(row, "cam_pan") is not None:
                yaw, pitch = settings.map_servo_to_camera(num(row, "cam_pan"), num(row, "cam_tilt"))
                cam.set_pose(settings.pivot_position(), yaw, pitch)
                meshes = [scene.static]
                if num(row, "visible") != 0:
                    meshes.append(drone.transformed(offset=(num(row, "x_world"), num(row, "y_world"),
                                                            num(row, "z_world"))))
                img = renderer.render(cam, meshes)
                h, w = img.shape[:2]
                cv2.drawMarker(img, (w // 2, h // 2), (255, 200, 0), cv2.MARKER_CROSS, 24, 1)
                name = os.path.basename(run)
                text = [name, f"pan {num(row, 'cam_pan'):.1f}  tilt {num(row, 'cam_tilt'):.1f}  "
                              f"target speed {num(row, 'speed_m_s') or 0:.1f} m/s  "
                              f"camera delay {1000 * (num(row, 'latency_s') or 0):.0f} ms"]
                done = os.path.join(group, "results.csv")
                if os.path.isfile(done):
                    with open(done, encoding="utf-8") as fh:
                        text.append(f"finished runs: {sum(1 for _ in fh) - 1}")
        for i, t in enumerate(text):
            cv2.putText(img, t, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, t, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, img)
        end = time.monotonic() + PERIOD_S
        while time.monotonic() < end:
            key = cv2.waitKey(50) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                cv2.destroyAllWindows()
                return


if __name__ == "__main__":
    main()
