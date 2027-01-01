"""Collect labelled hand-landmark samples for one sign.

Example:
    python collect_data.py --label Hello --samples 300 --camera 0
    python collect_data.py --label Thank_You --samples 300 --camera 0

Press SPACE to start/pause recording and Q to save and quit. While recording,
move the hand slightly and vary its distance/angle so the model does not only
memorise one exact pose.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from common import (
    LatestFrameCapture,
    draw_fitted_text,
    draw_hand_landmarks,
    features_from_mediapipe,
    guess_letter_from_mediapipe,
    parse_camera,
    resize_for_detection,
)


def safe_label(label: str) -> str:
    label = re.sub(r"[^A-Za-z0-9_-]+", "_", label.strip())
    return label.strip("_") or "sign"


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect samples for one sign")
    parser.add_argument("--label", required=True, help="Example: Hello or Thank_You")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--camera", default="0", help="Webcam index or IP-webcam URL")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    label = safe_label(args.label)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    output_path = data_dir / f"{label}.npy"

    existing = []
    if output_path.exists():
        existing = list(np.load(output_path))
        print(f"Existing samples for {label}: {len(existing)}")

    collected: list[np.ndarray] = []
    recording = False
    exit_code = 0  # 0 = done, 2 = quit everything, 3 = next sign
    frame_number = 0

    capture = LatestFrameCapture(cv2, parse_camera(args.camera))
    if not capture.isOpened():
        raise SystemExit("Camera nahi khula. --camera 0, 1 ya IP-webcam URL check karo.")

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        model_complexity=0,  # lite model: much less lag
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    # Window stays exactly the camera frame size: never bigger or smaller.
    cv2.namedWindow("Collect Sign Data", cv2.WINDOW_AUTOSIZE)

    try:
        while len(collected) < args.samples:
            ok, frame = capture.read()
            if not ok:
                print("Camera frame nahi mila.")
                break

            frame_number += 1
            frame = cv2.flip(frame, 1)
            small = resize_for_detection(cv2, frame)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            draw_hand_landmarks(
                cv2, frame, results, mp.solutions.hands.HAND_CONNECTIONS
            )

            features = features_from_mediapipe(results)
            # Save every second frame: enough samples, with more pose variety.
            if recording and features is not None and frame_number % 2 == 0:
                collected.append(features)

            status = "RECORDING" if recording else "PAUSED - SPACE dabao"
            colour = (0, 0, 255) if recording else (0, 220, 255)
            width = frame.shape[1]
            header_h = int(min(96, max(64, width * 0.16)))
            cv2.rectangle(frame, (0, 0), (width, header_h), (20, 20, 20), -1)
            draw_fitted_text(
                cv2,
                frame,
                f"{label}: {len(collected)}/{args.samples}  {status}",
                14,
                int(header_h * 0.38),
                width - 28,
                colour,
                thickness=2,
                max_scale=0.9,
            )
            if float(frame.mean()) < 15:
                hint = "Camera dark hai - lens aur light check karo"
            elif features is None:
                hint = "Haath camera ke saamne lao"
            else:
                guessed, _ = guess_letter_from_mediapipe(results)
                hint = f"Detect: {guessed or '?'} | N = agla | Q = band"
            draw_fitted_text(
                cv2,
                frame,
                hint,
                14,
                int(header_h * 0.70),
                width - 28,
                (255, 255, 255),
                thickness=1,
                max_scale=0.62,
            )
            progress = int((width - 28) * len(collected) / max(args.samples, 1))
            bar_y = header_h - 16
            cv2.rectangle(frame, (14, bar_y), (width - 14, bar_y + 8), (70, 70, 70), -1)
            cv2.rectangle(frame, (14, bar_y), (14 + progress, bar_y + 8), (0, 220, 255), -1)
            cv2.imshow("Collect Sign Data", frame)

            if cv2.getWindowProperty("Collect Sign Data", cv2.WND_PROP_VISIBLE) < 1:
                exit_code = 2
                break
            key = cv2.waitKeyEx(10) & 0xFF
            if key == ord(" "):
                recording = not recording
            elif key in (ord("n"), ord("N")):
                exit_code = 3
                break
            elif key in (ord("q"), ord("Q"), 27):
                exit_code = 2
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        hands.close()

    if collected:
        all_samples = np.vstack(existing + collected).astype(np.float32)
        np.save(output_path, all_samples)
        print(f"Saved {len(collected)} new samples. Total {len(all_samples)} -> {output_path}")
    else:
        print("Koi sample save nahi hua.")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
