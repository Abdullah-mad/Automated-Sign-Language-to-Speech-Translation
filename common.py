"""Shared camera and hand-landmark feature helpers.

The same feature format is used while collecting data, training, and running
live recognition. Keeping it in one place prevents train/live mismatches.
"""

from __future__ import annotations

import numpy as np

LANDMARKS_PER_HAND = 21
VALUES_PER_LANDMARK = 3
FEATURES_PER_HAND = LANDMARKS_PER_HAND * VALUES_PER_LANDMARK
FEATURE_COUNT = FEATURES_PER_HAND * 2  # Left slot + Right slot


def parse_camera(value: str):
    """Return an int for a webcam index, otherwise return the URL unchanged."""
    value = str(value).strip()
    return int(value) if value.isdigit() else value


def _normalise_hand(points: np.ndarray) -> np.ndarray:
    """Centre one hand on its wrist and scale it to a consistent size."""
    points = np.asarray(points, dtype=np.float32).reshape(LANDMARKS_PER_HAND, 3)
    points = points - points[0]  # wrist becomes (0, 0, 0)

    # Wrist -> middle-finger knuckle is a stable size reference. Fall back to
    # the largest distance from the wrist if that reference is unusable.
    scale = float(np.linalg.norm(points[9]))
    if scale < 1e-6:
        scale = float(np.max(np.linalg.norm(points, axis=1)))
    if scale < 1e-6:
        return np.zeros(FEATURES_PER_HAND, dtype=np.float32)

    return (points / scale).reshape(-1).astype(np.float32)


def features_from_hands(hands) -> np.ndarray:
    """Build a fixed 126-value feature vector from up to two hands.

    ``hands`` is an iterable of ``(label, points)`` pairs, where label is
    MediaPipe's "Left"/"Right" handedness label and points contains 21
    ``(x, y, z)`` landmarks. A missing hand stays as zeroes, so one-hand and
    two-hand signs can use the same model.
    """
    features = np.zeros(FEATURE_COUNT, dtype=np.float32)
    used_slots = set()

    for label, points in hands:
        preferred_slot = 0 if str(label).lower().startswith("l") else 1
        slot = preferred_slot
        if slot in used_slots:
            slot = 1 - slot
        if slot in used_slots:
            continue

        start = slot * FEATURES_PER_HAND
        features[start : start + FEATURES_PER_HAND] = _normalise_hand(
            np.asarray(points, dtype=np.float32)
        )
        used_slots.add(slot)

    return features


def features_from_mediapipe(results) -> np.ndarray | None:
    """Convert a MediaPipe Hands result to features, or None if no hand."""
    if not results.multi_hand_landmarks:
        return None

    handedness = results.multi_handedness or []
    hands = []
    for index, hand_landmarks in enumerate(results.multi_hand_landmarks):
        label = "Right"
        if index < len(handedness) and handedness[index].classification:
            label = handedness[index].classification[0].label
        points = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
        hands.append((label, points))

    return features_from_hands(hands)


def draw_fitted_text(cv2, frame, text, x, y, max_width, color, thickness=2, max_scale=0.85):
    """Draw text, shrinking the font until the whole line fits the frame."""
    scale = max_scale
    while scale > 0.32:
        (text_width, _), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )
        if text_width <= max_width:
            break
        scale -= 0.04
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(scale, 0.32),
        color,
        thickness,
        cv2.LINE_AA,
    )


def add_label_to_text(text: str, label: str) -> str:
    """Add a recognised sign to the text being built.

    Single letters join into a word (A + B + C -> ABC). Word signs are added
    with a space. The special labels Space, Delete and Clear edit the text,
    so they can also be trained as signs later.
    """
    label = label.strip()
    lowered = label.lower()
    if lowered == "space":
        return text.rstrip() + " " if text.strip() else text
    if lowered == "delete":
        return delete_last(text)
    if lowered == "clear":
        return ""
    if len(label) == 1:
        return text + label.upper()
    return f"{text.rstrip()} {label}".strip() if text.strip() else label


def delete_last(text: str) -> str:
    """Remove the last character, trimming a trailing space first."""
    return text.rstrip()[:-1]


def mirror_features(features: np.ndarray) -> np.ndarray:
    """Mirror landmark features so a sign also works with the other hand."""
    samples = np.asarray(features, dtype=np.float32).reshape(
        -1, 2, LANDMARKS_PER_HAND, VALUES_PER_LANDMARK
    )
    mirrored = samples[:, ::-1].copy()  # swap left/right hand slots
    mirrored[..., 0] *= -1  # flip the x coordinate
    return mirrored.reshape(-1, FEATURE_COUNT).astype(np.float32)


class LatestFrameCapture:
    """Camera reader that always returns the newest frame.

    IP-webcam streams buffer old frames, so a normal read() slowly falls
    behind real time and everything feels laggy. A background thread keeps
    grabbing frames and only the latest one is kept.
    """

    def __init__(self, cv2, source):
        import threading

        self._cv2 = cv2
        self._capture = cv2.VideoCapture(source)
        self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._frame = None
        self._running = self._capture.isOpened()
        self._lock = threading.Lock()
        self._thread = None
        if self._running:
            self._thread = threading.Thread(target=self._grab, daemon=True)
            self._thread.start()

    def _grab(self):
        while self._running:
            ok, frame = self._capture.read()
            if not ok:
                continue
            with self._lock:
                self._frame = frame

    def isOpened(self):
        return self._capture.isOpened()

    def read(self):
        import time

        for _ in range(100):  # wait up to ~1s for the first frame
            with self._lock:
                frame = self._frame
                self._frame = None
            if frame is not None:
                return True, frame
            if not self._running:
                break
            time.sleep(0.01)
        return False, None

    def release(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1)
        self._capture.release()


def resize_for_detection(cv2, frame, max_width=480):
    """Shrink wide frames before MediaPipe; detection is much faster small."""
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / width
    return cv2.resize(frame, (max_width, int(height * scale)))


def draw_hand_landmarks(cv2, frame, results, connections):
    """Draw hand points/lines on the full-size frame."""
    if not results.multi_hand_landmarks:
        return
    height, width = frame.shape[:2]
    for hand_landmarks in results.multi_hand_landmarks:
        points = [
            (int(lm.x * width), int(lm.y * height))
            for lm in hand_landmarks.landmark
        ]
        for start, end in connections:
            cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
        for point in points:
            cv2.circle(frame, point, 3, (0, 0, 255), -1)
