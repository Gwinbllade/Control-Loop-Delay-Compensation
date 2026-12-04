"""Identification of the loop latency (item 2 of the spec). Writes raw data, analyze.py computes.

  python identify.py flash --camera 1                  τ_cap: flashes on the monitor
  python identify.py step --port COM3 --axis pan tilt  τ_act: servo step inputs

flash: on the screen the camera looks at, a full-screen window switches
from black to white at a known moment t_flash; the first frame in which the frame center
became bright is t_cap_seen. τ_cap = t_cap_seen − t_flash (includes the latency
of the monitor and the video driver -- this is part of the "world -> frame" latency of the rig).

step: the servo stands at the base angle, the command jumps by ±amp; from the stream
of measurements (servo.csv, MCU time converted to PC time) the start of motion
(|θ − θ0| > 0.5°) and the end (entering ±0.5° of the target) are determined. t_cmd -- the moment
the command was received on the MCU (echo), without echo -- the moment it was sent.
"""

import argparse
import csv
import os
import random
import threading
import time

import cv2
import numpy as np

from tracker import clock, config
from tracker.runlog import RunLogger

START_THRESHOLD_DEG = 0.5
SETTLE_BAND_DEG = 0.5


def _logger(args, kind, extra):
    run_id = args.run_id or f"{time.strftime('%Y%m%d-%H%M%S')}_identify_{kind}"
    return RunLogger(args.runs_dir, run_id, {"identify": kind, **extra})


# ---------------------------------------------------------------- flash
def run_flash(args):
    from tracker.camera import Camera
    camera = Camera(args.camera)
    logger = _logger(args, "flash", {"camera": args.camera, "n": args.n})
    frames = []  # (t_cap, brightness of the frame center)
    running = True

    def grab():
        while running:
            frame, t_cap = camera.read()
            if frame is None:
                continue
            h, w = frame.shape[:2]
            roi = frame[h // 3: 2 * h // 3, w // 3: 2 * w // 3]
            frames.append((t_cap, float(roi.mean())))

    thread = threading.Thread(target=grab, daemon=True)
    thread.start()

    win = "flash"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    black = np.zeros((480, 640, 3), np.uint8)
    white = np.full((480, 640, 3), 255, np.uint8)

    def show(img, seconds):
        cv2.imshow(win, img)
        cv2.waitKey(1)
        t_shown = clock.now()  # the frame was passed to the window system
        end = t_shown + seconds
        while clock.now() < end:
            if cv2.waitKey(5) & 0xFF == ord("q"):
                raise KeyboardInterrupt
        return t_shown

    print("Point the camera at the window (frame center -- at the screen). Start in 3 s, q -- stop.")
    rows = []
    try:
        show(black, 3.0)
        # Brightness levels for the threshold.
        t0 = clock.now()
        show(white, 1.0)
        lo = np.median([b for t, b in frames if t0 - 1.5 < t < t0])
        hi = np.median([b for t, b in frames if t0 + 0.5 < t < t0 + 1.0])
        if hi - lo < 30:
            print(f"Contrast too low (black {lo:.0f}, white {hi:.0f}) -- the camera does not see the screen.")
            return
        threshold = (lo + hi) / 2
        print(f"Black {lo:.0f}, white {hi:.0f}, threshold {threshold:.0f}")
        for i in range(args.n):
            show(black, random.uniform(0.6, 1.0))
            t_flash = show(white, 0.4)
            seen = next((t for t, b in list(frames) if t > t_flash and b > threshold), None)
            rows.append({"flash_id": i, "t_flash": t_flash, "t_cap_seen": seen,
                         "tau_cap": None if seen is None else seen - t_flash})
            if seen is not None and i % 10 == 0:
                print(f"  {i}: τ_cap = {(seen - t_flash) * 1000:.1f} ms")
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        running = False
        thread.join(timeout=1)
        camera.close()
        cv2.destroyAllWindows()
        _write_csv(os.path.join(logger.path, "flash.csv"), rows,
                   ["flash_id", "t_flash", "t_cap_seen", "tau_cap"])
        logger.close()
        print(f"Saved {len(rows)} flashes: {logger.path}. Next: python analyze.py latency --flash {logger.path}")


# ---------------------------------------------------------------- step
class _SampleBuffer:
    """Measurements from the driver: (time, pan, tilt) on the PC scale."""

    def __init__(self, logger):
        self._logger = logger
        self._lock = threading.Lock()
        self.samples = []

    def __call__(self, row):
        self._logger.servo(row)
        t = row["t_mcu_pc"] if row["t_mcu_pc"] is not None else row["t_pc_recv"]
        if row["theta_p_meas"] is None:
            return
        with self._lock:
            self.samples.append((t, row["theta_p_meas"], row["theta_t_meas"]))

    def window(self, t0, t1, axis):
        with self._lock:
            s = [(t, p if axis == 0 else q) for t, p, q in self.samples if t0 <= t <= t1]
        return np.array(s).reshape(-1, 2)


def step_times(samples, t_cmd, theta0, target):
    """Start of motion and the moment of entering ±SETTLE_BAND_DEG of the target (two samples in a row)."""
    t_start = t_end = None
    after = samples[samples[:, 0] >= t_cmd]
    for i in range(len(after) - 1):
        if t_start is None and all(abs(after[j, 1] - theta0) > START_THRESHOLD_DEG for j in (i, i + 1)):
            t_start = after[i, 0]
        if t_start is not None and all(abs(after[j, 1] - target) <= SETTLE_BAND_DEG for j in (i, i + 1)):
            t_end = after[i, 0]
            break
    return t_start, t_end


def run_step(args):
    from tracker.control import SerialServoDriver
    logger = _logger(args, "step", {"port": args.port, "amps": args.amps, "reps": args.reps,
                                    "axes": args.axis, "base": args.base})
    driver = SerialServoDriver(args.port)
    if not driver.calibrated:
        print("The potentiometers are not calibrated -- first python main.py --port ... --calibrate.")
        driver.close()
        logger.close()
        return
    buf = _SampleBuffer(logger)
    echoes = {}
    driver.sample_listener = buf
    driver.echo_listener = lambda cmd_id, t_mcu, t_pc: (logger.echo(cmd_id, t_mcu, t_pc),
                                                        echoes.__setitem__(cmd_id, t_pc))
    rows = []
    base = {"pan": args.base[0], "tilt": args.base[1]}
    try:
        for axis_name in args.axis:
            axis = 0 if axis_name == "pan" else 1
            plan = [(amp * sign, rep) for rep in range(args.reps) for amp in args.amps for sign in (1, -1)]
            random.shuffle(plan)
            print(f"{axis_name}: {len(plan)} steps")
            driver.park(base["pan"], base["tilt"])
            time.sleep(3.0)
            for k, (amp, rep) in enumerate(plan):
                pan, tilt = base["pan"], base["tilt"]
                driver.park(pan, tilt)
                time.sleep(args.rest)
                t_now = clock.now()
                before = buf.window(t_now - 0.3, t_now, axis)
                if len(before) == 0:
                    print("No measurements -- check F1/calibration.")
                    return
                theta0 = float(np.median(before[:, 1]))
                cmd_angle = (pan + amp, tilt) if axis == 0 else (pan, tilt + amp)
                sent, t_sent, cmd_id = driver.move_to(*cmd_angle, force=True)
                logger.cmd({"cmd_id": cmd_id, "frame_idx": None, "t_cmd_ready": t_sent,
                            "t_cmd_sent": t_sent, "cmd_p": round(cmd_angle[0]), "cmd_t": round(cmd_angle[1])})
                time.sleep(args.window)
                t_cmd = echoes.get(cmd_id) or t_sent
                samples = buf.window(t_cmd - 0.1, t_cmd + args.window, axis)
                target = theta0 + amp
                t_start, t_end = step_times(samples, t_cmd, theta0, target)
                final = float(np.median(samples[-5:, 1])) if len(samples) else None
                rows.append({"axis": axis_name, "amp": amp, "rep": rep, "t_cmd": t_cmd,
                             "t_cmd_echo": int(cmd_id in echoes), "t_start": t_start, "t_end": t_end,
                             "theta0": theta0, "theta_final": final})
                if k % 10 == 0:
                    dead = "--" if t_start is None else f"{(t_start - t_cmd) * 1000:.0f}"
                    full = "--" if t_end is None else f"{(t_end - t_cmd) * 1000:.0f}"
                    print(f"  {k}/{len(plan)} amp={amp:+}°: start {dead} ms, end {full} ms")
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        driver.park(*(driver.home or (config.HOME_PAN, config.HOME_TILT)))  # home position of the sketch
        driver.close()
        _write_csv(os.path.join(logger.path, "steps.csv"), rows,
                   ["axis", "amp", "rep", "t_cmd", "t_cmd_echo", "t_start", "t_end", "theta0", "theta_final"])
        logger.close()
        print(f"Saved {len(rows)} steps: {logger.path}. Next: python analyze.py latency --steps {logger.path}")


def _write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Identification of the loop latency (τ_cap, τ_act)")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--run-id", default=None)
    sub = parser.add_subparsers(dest="kind", required=True)

    p = sub.add_parser("flash", help="τ_cap: flashes on a monitor in front of the camera")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--n", type=int, default=100, help="Number of flashes (at least 100)")

    p = sub.add_parser("step", help="τ_act: servo step inputs")
    p.add_argument("--port", required=True)
    p.add_argument("--axis", nargs="+", choices=("pan", "tilt"), default=["pan", "tilt"])
    p.add_argument("--amps", nargs="+", type=float, default=[5, 10, 20, 40])
    p.add_argument("--reps", type=int, default=20, help="Repeats for each amplitude and sign")
    p.add_argument("--base", nargs=2, type=float, default=[config.HOME_PAN, 90.0],
                   metavar=("PAN", "TILT"), help="Base angles from which the ±amp steps are made")
    p.add_argument("--window", type=float, default=1.0, help="How many seconds to record after a step")
    p.add_argument("--rest", type=float, default=1.5, help="Pause at the base angle before a step, s")

    args = parser.parse_args(argv)
    if args.kind == "flash":
        run_flash(args)
    else:
        run_step(args)


if __name__ == "__main__":
    main()
