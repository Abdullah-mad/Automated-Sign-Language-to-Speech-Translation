"""Live sign recognition -> text -> speech.

Run after collecting data and training:
    python main.py --camera 0

Keys: ENTER/S speak sentence, BACKSPACE remove last word, C clear, Q quit.
"""

from __future__ import annotations

import argparse
import pickle
import queue
import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from common import features_from_mediapipe, parse_camera


class Speaker:
    """Small non-blocking text-to-speech queue based on pyttsx3."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.queue: queue.Queue[str | None] = queue.Queue()
        self.thread = None
        if enabled:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def say(self, text: str) -> None:
        text = text.strip()
        if self.enabled and text:
            self.queue.put(text)

    def _run(self) -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
        except Exception as error:  # Speech is useful, but recognition can continue.
            print(f"Speech start nahi hui: {error}")
            return

        while True:
            text = self.queue.get()
            if text is None:
                break
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as error:
                print(f"Speech error: {error}")

    def close(self) -> None:
        if self.thread:
            self.queue.put(None)


def load_model(path: str):
    model_path = Path(path)
    if not model_path.exists():
        raise SystemExit(
            "model.pkl nahi mila. Pehle collect_data.py se data lo, phir train.py chalao."
        )
    with model_path.open("rb") as file:
        saved = pickle.load(file)
    return saved["model"]


def wrap_text(text: str, width: int = 58) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines[-3:]  # keep the overlay readable


def main() -> None:
    parser = argparse.ArgumentParser(description="Sign language to speech")
    parser.add_argument("--camera", default="0", help="Webcam index or IP-webcam URL")
    parser.add_argument("--model", default="model.pkl")
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument("--hold-seconds", type=float, default=1.0)
    parser.add_argument("--no-speech", action="store_true")
    args = parser.parse_args()

    model = load_model(args.model)
    speaker = Speaker(enabled=not args.no_speech)

    capture = cv2.VideoCapture(parse_camera(args.camera))
    if not capture.isOpened():
        speaker.close()
        raise SystemExit("Camera nahi khula. --camera 0, 1 ya IP-webcam URL check karo.")

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    drawing = mp.solutions.drawing_utils

    recent_predictions: deque[str] = deque(maxlen=10)
    candidate = None
    candidate_since = None
    locked_label = None
    missing_hand_frames = 0
    sentence: list[str] = []

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Camera frame nahi mila.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    drawing.draw_landmarks(
                        frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS
                    )

            features = features_from_mediapipe(results)
            prediction = "No hand"
            confidence = 0.0

            if features is None:
                missing_hand_frames += 1
                recent_predictions.clear()
                candidate = None
                candidate_since = None
                if missing_hand_frames >= 15:
                    locked_label = None
            else:
                missing_hand_frames = 0
                probabilities = model.predict_proba(features.reshape(1, -1))[0]
                best_index = int(np.argmax(probabilities))
                prediction = str(model.classes_[best_index])
                confidence = float(probabilities[best_index])

                if confidence >= args.threshold:
                    recent_predictions.append(prediction)
                else:
                    recent_predictions.clear()

                stable_label = None
                if len(recent_predictions) >= 7:
                    label, votes = Counter(recent_predictions).most_common(1)[0]
                    if votes >= 7:
                        stable_label = label

                now = time.monotonic()
                if stable_label is None:
                    candidate = None
                    candidate_since = None
                elif stable_label != candidate:
                    candidate = stable_label
                    candidate_since = now
                elif (
                    candidate_since is not None
                    and now - candidate_since >= args.hold_seconds
                    and candidate != locked_label
                ):
                    sentence.append(candidate)
                    locked_label = candidate
                    speaker.say(candidate)
                    print("Recognised:", candidate)

            # Overlay
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 92), (20, 20, 20), -1)
            cv2.putText(
                frame,
                f"Sign: {prediction}  ({confidence:.0%})",
                (16, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 180),
                2,
            )
            bar_width = int((frame.shape[1] - 32) * min(confidence, 1.0))
            cv2.rectangle(frame, (16, 50), (frame.shape[1] - 16, 64), (70, 70, 70), -1)
            cv2.rectangle(frame, (16, 50), (16 + bar_width, 64), (0, 200, 120), -1)
            cv2.putText(
                frame,
                "Sign ko 1 second pakdo | ENTER speak | BACKSPACE | C clear | Q quit",
                (16, 84),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
            )

            sentence_text = " ".join(sentence)
            lines = wrap_text(sentence_text) or ["Sentence yahan bane ga..."]
            box_height = 34 + 28 * len(lines)
            cv2.rectangle(
                frame,
                (0, frame.shape[0] - box_height),
                (frame.shape[1], frame.shape[0]),
                (20, 20, 20),
                -1,
            )
            for index, line in enumerate(lines):
                cv2.putText(
                    frame,
                    line,
                    (16, frame.shape[0] - box_height + 34 + index * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("Sign Language to Speech", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (13, 10, ord("s"), ord("S")):
                speaker.say(sentence_text)
            elif key in (8, 127) and sentence:
                sentence.pop()
                locked_label = None
            elif key in (ord("c"), ord("C")):
                sentence.clear()
                locked_label = None
    finally:
        capture.release()
        cv2.destroyAllWindows()
        hands.close()
        speaker.close()


if __name__ == "__main__":
    main()
