"""Live ASL letter recognition with hand landmarks."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

from asl.config import MODEL_PATH
from asl.webcam_classifier import DEMO_MODEL_PATH, StablePrediction, load_demo, predict_letter
from asl.landmarks import LandmarkResult, draw_landmarks
from asl.preprocessing import apply_variant

WINDOW = "CP467 - ASL Webcam Demo"


def video_landmarker():
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def extract_video(detector, frame, timestamp_ms):
    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = detector.detect_for_video(image, timestamp_ms)
    if not result.hand_landmarks:
        return LandmarkResult(False, None, None, None)
    points = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]],
                      dtype=np.float32).flatten()
    handedness = result.handedness[0][0]
    return LandmarkResult(True, handedness.category_name, handedness.score, points)


def open_camera(index: int):
    camera = cv2.VideoCapture(index, cv2.CAP_ANY)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Cannot open camera {index}. Close other apps using the webcam.\n"
            "Allow camera access in your system's privacy settings and restart the demo.\n"
            "For another camera, use --camera 1."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return camera


def square_frame(frame):
    height, width = frame.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return cv2.resize(frame[top:top + side, left:left + side], (400, 400))


def render(frame, result, stable, hand, mirrored, skeleton, variant, fps):
    view = cv2.flip(frame, 1) if mirrored else frame.copy()
    if skeleton and result.detected:
        points = result.landmarks.copy().reshape(21, 3)
        if mirrored:
            points[:, 0] = 1.0 - points[:, 0]
        display_result = replace(result, landmarks=points.flatten(), handedness=None)
        view = draw_landmarks(view, display_result)
    canvas = np.full((750, 1000, 3), (27, 24, 21), dtype=np.uint8)
    canvas[70:710, :640] = cv2.resize(view, (640, 640))

    def label(text, x, y, size=0.65, color=(225, 225, 225), thickness=1):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, thickness, cv2.LINE_AA)

    label("ASL HAND SIGN DEMO", 20, 43, 1.0, thickness=2)
    label("PREDICTED LETTER", 665, 110, 0.65)
    if stable:
        label(stable, 735, 305, 5.2, (100, 240, 150), 8)
        status = "Stable prediction"
    elif result.detected:
        label("...", 740, 285, 2.5, (80, 210, 255), 4)
        status = "Hold your sign steady"
    else:
        label("-", 750, 285, 3.0, thickness=4)
        status = "No hand detected"
    label(status, 665, 355, 0.65)
    label(f"Signing hand: {hand.upper()}", 665, 405)
    label("H: switch left / right hand", 665, 445, 0.58)
    label("S: show / hide landmarks", 665, 480, 0.58)
    label("M: mirror the preview", 665, 515, 0.58)
    label("Q or Esc: quit", 665, 550, 0.58)
    label("24 static letters", 665, 610)
    label("J and Z require motion", 665, 642, 0.58)
    label(f"Preprocessing: {variant}", 665, 677, 0.52)
    label("Keep your whole hand inside the camera view.", 15, 736, 0.58)
    label(f"{fps:.0f} FPS", 878, 43, 0.65)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--hand", choices=["left", "right"], default="left",
                        help="physical signing hand")
    parser.add_argument("--model", type=Path, default=DEMO_MODEL_PATH)
    parser.add_argument("--no-mirror-preview", action="store_true")
    parser.add_argument("--check", action="store_true", help="check both models without opening a camera")
    args = parser.parse_args()
    bundle = load_demo(args.model)
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("MediaPipe hand model missing. Run demo.py --setup first.")
    if args.check:
        with video_landmarker() as detector:
            extract_video(detector, np.zeros((400, 400, 3), dtype=np.uint8), 0)
        print(f"Models OK: {bundle['training_rows']} training rows, "
              f"{bundle['variant']}, {bundle['feature_count']} {bundle['features']} features. Camera was not opened.")
        return 0

    print("Opening webcam. Allow camera access if prompted.", flush=True)
    print("H switches the signing hand. Q exits. Nothing is recorded.", flush=True)
    camera = open_camera(args.camera)
    stable = StablePrediction()
    hand, mirrored, skeleton = args.hand, not args.no_mirror_preview, True
    previous = time.perf_counter()
    fps = 0.0
    failed_frames = 0
    start_ns = time.monotonic_ns()
    previous_timestamp = -1
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1000, 750)
        with video_landmarker() as detector:
            while True:
                ok, frame = camera.read()
                if not ok or frame is None:
                    stable.clear()
                    failed_frames += 1
                    if failed_frames >= 10:
                        raise RuntimeError("Camera opened but supplied no image. Check camera permission and try --camera 1.")
                    key = cv2.waitKey(30) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    continue
                failed_frames = 0
                frame = apply_variant(square_frame(frame), bundle["variant"])
                timestamp_ms = max(previous_timestamp + 1,
                                   (time.monotonic_ns() - start_ns) // 1_000_000)
                previous_timestamp = timestamp_ms
                result = extract_video(detector, frame, timestamp_ms)
                letter = predict_letter(bundle, result.landmarks, hand) if result.detected else None
                prediction = stable.update(letter)
                current = time.perf_counter()
                instantaneous = 1.0 / max(current - previous, 1e-6)
                fps = instantaneous if fps == 0 else 0.9 * fps + 0.1 * instantaneous
                previous = current
                cv2.imshow(WINDOW, render(frame, result, prediction, hand, mirrored,
                                          skeleton, bundle["variant"], fps))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("h"):
                    hand = "right" if hand == "left" else "left"
                    stable.clear()
                elif key == ord("m"):
                    mirrored = not mirrored
                elif key == ord("s"):
                    skeleton = not skeleton
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        pass
    except (RuntimeError, FileNotFoundError, ValueError, cv2.error) as error:
        print(f"\nDemo could not start: {error}", file=sys.stderr)
        raise SystemExit(1)
