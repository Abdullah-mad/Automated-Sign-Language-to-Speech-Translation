"""Live sign recognition -> text -> speech.

Run after collecting data and training:
    python main.py --camera 0

Keys: ENTER/S speak, SPACE add space, BACKSPACE delete, C clear, Q quit.
"""

from __future__ import annotations

import argparse
import pickle
import queue
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from common import (
    LatestFrameCapture,
    add_label_to_text,
    delete_last,
    detect_j_motion,
    detect_z_motion,
    draw_fitted_text,
    draw_hand_landmarks,
    features_from_mediapipe,
    guess_easy_letter,
    guess_letter_from_mediapipe,
    parse_camera,
    resize_for_detection,
)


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


class KeyboardTyper:
    """Type recognised signs into whichever window is focused.

    Click Chrome's search bar (or a chat box), keep the camera window
    behind it, and every detected letter is typed there. Windows uses the
    built-in SendInput API, so no extra library is needed.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._send_input = None
        self._pyautogui = None
        if not enabled:
            return
        if sys.platform == "win32":
            import ctypes

            class KeyBdInput(ctypes.Structure):
                _fields_ = [
                    ("wVk", ctypes.c_ushort),
                    ("wScan", ctypes.c_ushort),
                    ("dwFlags", ctypes.c_ulong),
                    ("time", ctypes.c_ulong),
                    ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
                ]

            class Input(ctypes.Structure):
                class _Union(ctypes.Union):
                    # Windows INPUT union is 32 bytes (mouse input size);
                    # without the padding SendInput silently refuses.
                    _fields_ = [("ki", KeyBdInput), ("padding", ctypes.c_byte * 32)]

                _anonymous_ = ("u",)
                _fields_ = [("type", ctypes.c_ulong), ("u", _Union)]

            self._ctypes = ctypes
            self._Input = Input
            self._KeyBdInput = KeyBdInput
            self._send_input = ctypes.windll.user32.SendInput
        else:
            try:
                import pyautogui

                self._pyautogui = pyautogui
            except Exception:
                self.enabled = False

    def _send_key(self, vk: int, scan: int, flags: int) -> None:
        ctypes = self._ctypes
        extra = ctypes.c_ulong(0)
        key_input = self._KeyBdInput(vk, scan, flags, 0, ctypes.pointer(extra))
        event = self._Input(1, self._Input._Union(ki=key_input))  # INPUT_KEYBOARD
        sent = self._send_input(1, ctypes.byref(event), ctypes.sizeof(event))
        if not sent and not getattr(self, "_warned", False):
            self._warned = True
            print("Typing nahi ho rahi: Chrome ki search bar par click karke dobara try karo.")

    def type_text(self, text: str) -> None:
        if not self.enabled or not text:
            return
        if self._send_input is not None:
            for char in text:
                self._send_key(0, ord(char), 0x0004)  # KEYEVENTF_UNICODE
                self._send_key(0, ord(char), 0x0004 | 0x0002)  # + KEYUP
        elif self._pyautogui is not None:
            self._pyautogui.typewrite(text)

    def enter(self) -> None:
        if not self.enabled:
            return
        if self._send_input is not None:
            self._send_key(0x0D, 0, 0)  # VK_RETURN
            self._send_key(0x0D, 0, 0x0002)
        elif self._pyautogui is not None:
            self._pyautogui.press("enter")

    def backspace(self) -> None:
        if not self.enabled:
            return
        if self._send_input is not None:
            self._send_key(0x08, 0, 0)
            self._send_key(0x08, 0, 0x0002)
        elif self._pyautogui is not None:
            self._pyautogui.press("backspace")


def load_model(path: str):
    model_path = Path(path)
    if not model_path.exists():
        print("model.pkl nahi mila: rule-based letter detection chalegi.")
        print("Behtar accuracy ke liye data collect karke train.py chalao.")
        return None
    with model_path.open("rb") as file:
        saved = pickle.load(file)
    return saved["model"]


def wrap_text(text: str, width: int = 58) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        while len(word) > width:  # one long word built letter by letter
            if current:
                lines.append(current)
                current = ""
            lines.append(word[:width])
            word = word[width:]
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
    parser.add_argument("--no-type", action="store_true", help="Do not type into the focused window")
    parser.add_argument("--easy", action="store_true", help="Use the Easy Alphabet signs (see EASY_SIGNS_GUIDE.md)")
    args = parser.parse_args()

    print("Version: easy-signs + space + backspace + enter + double-letter")
    model = load_model(args.model)
    speaker = Speaker(enabled=not args.no_speech)
    typer = KeyboardTyper(enabled=not args.no_type)

    capture = LatestFrameCapture(cv2, parse_camera(args.camera))
    if not capture.isOpened():
        speaker.close()
        raise SystemExit("Camera nahi khula. --camera 0, 1 ya IP-webcam URL check karo.")

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        model_complexity=0,  # lite model: much less lag
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    # Window stays exactly the camera frame size.
    cv2.namedWindow("Sign Language to Speech", cv2.WINDOW_AUTOSIZE)

    recent_predictions: deque[str] = deque(maxlen=10)
    candidate = None
    candidate_since = None
    locked_label = None
    missing_hand_frames = 0
    sentence_text = ""
    pinky_trail: deque = deque(maxlen=45)  # for J movement
    index_trail: deque = deque(maxlen=45)  # for Z movement
    last_motion_at = 0.0
    last_added_at = 0.0

    def add_recognised(label: str) -> None:
        nonlocal sentence_text, locked_label, last_added_at
        if label.lower() == "enter":
            typer.enter()
            speaker.say(sentence_text)
            sentence_text = ""
            locked_label = label
            last_added_at = time.monotonic()
            print("Recognised: Enter")
            return
        sentence_text = add_label_to_text(sentence_text, label)
        locked_label = label
        last_added_at = time.monotonic()
        lowered = label.lower()
        if lowered == "space":
            typer.type_text(" ")
        elif lowered == "delete":
            typer.backspace()
        elif lowered != "clear":
            typer.type_text(label.lower() if len(label) == 1 else label + " ")
            speaker.say(label)
        print("Recognised:", label)

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Camera frame nahi mila.")
                break

            frame = cv2.flip(frame, 1)
            small = resize_for_detection(cv2, frame)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            draw_hand_landmarks(
                cv2, frame, results, mp.solutions.hands.HAND_CONNECTIONS
            )

            features = features_from_mediapipe(results)
            prediction = "No hand"
            confidence = 0.0

            if features is None:
                missing_hand_frames += 1
                pinky_trail.clear()
                index_trail.clear()
                recent_predictions.clear()
                candidate = None
                candidate_since = None
                if missing_hand_frames >= 8:
                    locked_label = None
            else:
                missing_hand_frames = 0
                easy_guess, easy_confidence = guess_easy_letter(results)
                if easy_guess in ("Space", "Delete", "Enter"):
                    prediction, confidence = easy_guess, easy_confidence
                elif args.easy:
                    guessed, confidence = easy_guess, easy_confidence
                    prediction = guessed or "?"
                elif model is None:
                    guessed, confidence = guess_letter_from_mediapipe(results)
                    prediction = guessed or "?"
                else:
                    probabilities = model.predict_proba(features.reshape(1, -1))[0]
                    best_index = int(np.argmax(probabilities))
                    prediction = str(model.classes_[best_index])
                    confidence = float(probabilities[best_index])

                # J and Z are movement letters: watch the fingertip trail.
                landmarks = results.multi_hand_landmarks[0].landmark
                now_trail = time.monotonic()
                pinky_trail.append((now_trail, landmarks[20].x, landmarks[20].y))
                index_trail.append((now_trail, landmarks[8].x, landmarks[8].y))
                while pinky_trail and now_trail - pinky_trail[0][0] > 1.6:
                    pinky_trail.popleft()
                while index_trail and now_trail - index_trail[0][0] > 1.6:
                    index_trail.popleft()
                rule_guess, _ = guess_letter_from_mediapipe(results)
                motion_label = None
                if not args.easy and rule_guess in ("I", "Y") and detect_j_motion(list(pinky_trail)):
                    motion_label = "J"
                elif not args.easy and rule_guess in ("D", "G") and detect_z_motion(list(index_trail)):
                    motion_label = "Z"
                if motion_label and now_trail - last_motion_at > 2.0:
                    prediction = motion_label
                    confidence = 0.85
                    last_motion_at = now_trail
                    pinky_trail.clear()
                    index_trail.clear()
                    recent_predictions.clear()
                    add_recognised(motion_label)

                threshold = args.threshold if model is not None and not args.easy else min(args.threshold, 0.5)
                if confidence >= threshold:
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
                elif candidate_since is not None and now - candidate_since >= args.hold_seconds:
                    # New letter, or the same letter held longer for a
                    # double letter (LL in HELLO): repeat every 1.4s.
                    if candidate != locked_label or now - last_added_at >= 1.4:
                        add_recognised(candidate)

            # Overlay: every line is fitted to the frame width.
            width = frame.shape[1]
            header_h = int(min(96, max(64, width * 0.16)))
            cv2.rectangle(frame, (0, 0), (width, header_h), (20, 20, 20), -1)
            draw_fitted_text(
                cv2,
                frame,
                f"Detect: {prediction}  ({confidence:.0%})",
                14,
                int(header_h * 0.38),
                width - 28,
                (0, 255, 180),
                thickness=2,
                max_scale=0.9,
            )
            bar_width = int((width - 28) * min(confidence, 1.0))
            bar_y = int(header_h * 0.50)
            cv2.rectangle(frame, (14, bar_y), (width - 14, bar_y + 12), (70, 70, 70), -1)
            cv2.rectangle(frame, (14, bar_y), (14 + bar_width, bar_y + 12), (0, 200, 120), -1)
            draw_fitted_text(
                cv2,
                frame,
                "Search/chat par click karo | Sign 1 sec pakdo | Q band",
                14,
                int(header_h * 0.90),
                width - 28,
                (255, 255, 255),
                thickness=1,
                max_scale=0.58,
            )

            lines = wrap_text(sentence_text) or ["Words yahan banein ge..."]
            box_height = 34 + 30 * len(lines)
            cv2.rectangle(
                frame,
                (0, frame.shape[0] - box_height),
                (width, frame.shape[0]),
                (20, 20, 20),
                -1,
            )
            for index, line in enumerate(lines):
                draw_fitted_text(
                    cv2,
                    frame,
                    line,
                    14,
                    frame.shape[0] - box_height + 34 + index * 30,
                    width - 28,
                    (255, 255, 255),
                    thickness=2,
                    max_scale=0.8,
                )

            cv2.imshow("Sign Language to Speech", frame)
            if cv2.getWindowProperty("Sign Language to Speech", cv2.WND_PROP_VISIBLE) < 1:
                break
            key = cv2.waitKeyEx(10) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (13, 10, ord("s"), ord("S")):
                speaker.say(sentence_text)
            elif key == ord(" "):
                sentence_text = add_label_to_text(sentence_text, "Space")
                locked_label = None
            elif key in (8, 127):
                sentence_text = delete_last(sentence_text)
                locked_label = None
            elif key in (ord("c"), ord("C")):
                sentence_text = ""
                locked_label = None
    finally:
        capture.release()
        cv2.destroyAllWindows()
        hands.close()
        speaker.close()


if __name__ == "__main__":
    main()
