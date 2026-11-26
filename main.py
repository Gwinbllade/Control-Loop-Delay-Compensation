import argparse

import cv2

from tracker import config
from tracker.camera import Camera
from tracker.control import PanTiltController, SerialServoDriver
from tracker.detection import RedBlobDetector, pick_primary
from tracker.prediction import EmaPredictor


def draw_overlay(frame, detection, target, pan, tilt):
    if detection is not None:
        x, y, w, h = detection.x, detection.y, detection.w, detection.h
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    if target is not None:
        cv2.circle(frame, (int(target.x), int(target.y)), 4, (0, 0, 255), -1)
    center = (config.FRAME_WIDTH // 2, config.FRAME_HEIGHT // 2)
    cv2.drawMarker(frame, center, (255, 255, 0), cv2.MARKER_CROSS, 16, 1)
    cv2.putText(frame, f"pan={int(pan)} tilt={int(tilt)}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


def main():
    parser = argparse.ArgumentParser(description="Тест pan-tilt без YOLO: трекінг червоної плями")
    parser.add_argument("--port", required=True, help="Serial-порт Arduino, напр. /dev/ttyACM0 або COM5")
    parser.add_argument("--camera", type=int, default=0, help="Індекс USB-камери")
    args = parser.parse_args()

    # Компоненти конвеєра -- кожен можна замінити іншою реалізацією
    # того самого інтерфейсу (напр. YoloDetector замість RedBlobDetector).
    camera = Camera(args.camera)
    detector = RedBlobDetector()
    predictor = EmaPredictor()
    driver = SerialServoDriver(args.port)
    controller = PanTiltController(driver)

    controller.home()

    try:
        while True:
            frame, timestamp = camera.read()
            if frame is None:
                continue

            detection = pick_primary(detector.detect(frame, timestamp))
            target = predictor.update(detection, timestamp)
            pan, tilt = controller.update(target, timestamp)

            draw_overlay(frame, detection, target, pan, tilt)
            cv2.imshow("Pan-tilt tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Повертаємо камеру додому перед виходом.
        controller.home(wait=0)
        driver.close()
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
