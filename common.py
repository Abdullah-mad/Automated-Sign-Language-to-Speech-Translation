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


def _dist(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))


def guess_letter_from_mediapipe(results):
    """Best-guess ASL letter from finger positions, with no trained model.

    This rule-based guesser lets the program detect and write letters
    immediately, before any data is collected. It is a starting point, not
    a replacement for the trained model: similar shapes (A/S/T, M/N) can be
    confused, so those return lower confidence.
    Returns (letter, confidence) or (None, 0.0) when no hand is visible.
    """
    if not results.multi_hand_landmarks:
        return None, 0.0
    lm = [(p.x, p.y) for p in results.multi_hand_landmarks[0].landmark]
    wrist = lm[0]

    def extended(mcp, pip, tip):
        return _dist(lm[tip], wrist) > _dist(lm[pip], wrist) * 1.12

    fingers = {
        "index": extended(5, 6, 8),
        "middle": extended(9, 10, 12),
        "ring": extended(13, 14, 16),
        "pinky": extended(17, 18, 20),
    }
    # Thumb counts as out when its tip is far from the pinky knuckle.
    thumb_out = _dist(lm[4], lm[17]) > _dist(lm[3], lm[17]) * 1.08
    up = [name for name, is_up in fingers.items() if is_up]

    # Index direction: up / sideways / down decides D-G-Q, U-H, K-P.
    dx = lm[8][0] - lm[5][0]
    dy = lm[8][1] - lm[5][1]
    pointing = "up" if dy < -abs(dx) else "down" if dy > abs(dx) else "side"

    # F: thumb tip touches index tip while three fingers stay up.
    if fingers["middle"] and fingers["ring"] and fingers["pinky"] and _dist(lm[4], lm[8]) < 0.06:
        return "F", 0.8
    # C / O: fingers curved, thumb opposite the fingertips.
    fingertip_gap = _dist(lm[4], lm[8])
    if (
        not up
        and fingertip_gap < 0.05
        and _dist(lm[8], wrist) > _dist(lm[5], wrist) * 1.1
    ):
        return "O", 0.6
    if not up and _dist(lm[8], wrist) > _dist(lm[5], wrist) * 1.25 and fingertip_gap > 0.10:
        return "C", 0.6

    if len(up) == 4:
        return "B", 0.85
    if len(up) == 3 and fingers["index"] and fingers["middle"] and fingers["ring"]:
        return "W", 0.85
    if len(up) == 2 and fingers["index"] and fingers["middle"]:
        spread = _dist(lm[8], lm[12])
        palm_width = _dist(lm[5], lm[17]) or 0.2
        # R: index and middle crossed over each other.
        if (lm[8][0] - lm[12][0]) * (lm[5][0] - lm[9][0]) < 0:
            return "R", 0.75
        if pointing == "down":
            return "P", 0.7
        if pointing == "side":
            return "H", 0.75
        if _dist(lm[4], lm[10]) < 0.08:
            return "K", 0.7
        return ("V", 0.85) if spread > palm_width * 0.38 else ("U", 0.85)
    if len(up) == 1 and fingers["index"]:
        # X: index raised but hooked at the last joint.
        if _dist(lm[8], wrist) < _dist(lm[7], wrist) and lm[6][1] < lm[5][1]:
            return "X", 0.7
        if thumb_out and pointing == "up":
            return "L", 0.85
        if pointing == "side":
            return "G", 0.75
        if pointing == "down":
            return "Q", 0.75
        return "D", 0.8
    if len(up) == 1 and fingers["pinky"]:
        return ("Y", 0.85) if thumb_out else ("I", 0.85)
    if len(up) == 0:
        # Fist family: A / S / T / M / N differ only by the thumb.
        # Where the thumb tip sits along the knuckle line (index -> pinky):
        axis = np.asarray(lm[17]) - np.asarray(lm[5])
        axis_len_sq = float(np.dot(axis, axis)) or 1.0
        thumb_t = float(np.dot(np.asarray(lm[4]) - np.asarray(lm[5]), axis) / axis_len_sq)
        # E: fingers curled tight, thumb tucked low beneath them.
        if lm[4][1] > lm[8][1] + 0.03 and _dist(lm[8], lm[5]) < _dist(lm[5], lm[17]) * 0.45:
            return "E", 0.6
        if thumb_t < 0.08:  # thumb resting alongside the fist
            return "A", 0.6
        # T: thumb tip pokes up between index and middle finger.
        if 0.1 < thumb_t < 0.5 and lm[4][1] < lm[6][1]:
            return "T", 0.6
        # N: thumb tucked under index + middle, fingertips folded over it.
        if 0.15 < thumb_t < 0.6 and lm[4][1] >= lm[5][1] - 0.01 and lm[8][1] >= lm[4][1] - 0.03 and lm[12][1] >= lm[4][1] - 0.03:
            return "N", 0.65
        # M: thumb tucked under index + middle + ring.
        if 0.55 < thumb_t < 0.95 and lm[4][1] >= lm[5][1] - 0.01 and lm[16][1] >= lm[4][1] - 0.03:
            return "M", 0.6
        if _dist(lm[4], lm[10]) < 0.04:
            return "T", 0.55
        return "S", 0.55
    return None, 0.0


def detect_j_motion(points) -> bool:
    """J is an I shape drawn downward with a hook. points: [(t, x, y)]."""
    if len(points) < 6:
        return False
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    moved_down = max(ys) - ys[0] > 0.10
    hooked = abs(xs[-1] - xs[ys.index(max(ys))]) > 0.04 or (max(xs) - min(xs)) > 0.08
    return moved_down and hooked


def detect_z_motion(points) -> bool:
    """Z is an index finger drawing a zigzag. points: [(t, x, y)]."""
    if len(points) < 8:
        return False
    xs = [p[1] for p in points]
    if max(xs) - min(xs) < 0.14:
        return False
    direction_changes = 0
    last_direction = 0
    for before, after in zip(xs, xs[1:]):
        step = after - before
        if abs(step) < 0.008:
            continue
        direction = 1 if step > 0 else -1
        if last_direction and direction != last_direction:
            direction_changes += 1
        last_direction = direction
    return direction_changes >= 2


# Easy Alphabet: our own signs designed so the camera cannot confuse them.
# Thirteen clear finger patterns on one hand give A-M. The same patterns
# with the second hand held open beside them give N-Z.
EASY_PATTERNS = {
    (0, 1, 0, 0, 0): "A",  # index
    (0, 1, 1, 0, 0): "B",  # index + middle
    (0, 1, 1, 1, 0): "C",  # index + middle + ring
    (0, 1, 1, 1, 1): "D",  # four fingers
    (1, 1, 1, 1, 1): "E",  # whole hand open
    (1, 1, 0, 0, 0): "F",  # thumb + index
    (1, 1, 1, 0, 0): "G",  # thumb + index + middle
    (1, 1, 1, 1, 0): "H",  # thumb + index + middle + ring
    (1, 0, 0, 0, 1): "I",  # thumb + pinky
    (0, 0, 0, 0, 1): "J",  # pinky
    (1, 0, 0, 0, 0): "K",  # thumb only
    (0, 0, 0, 0, 0): "L",  # fist
    (0, 1, 0, 0, 1): "M",  # index + pinky
}


# Numbers: same patterns with the second hand as a fist instead of open.
NUMBER_PATTERNS = {
    (0, 1, 0, 0, 0): "1",
    (0, 1, 1, 0, 0): "2",
    (0, 1, 1, 1, 0): "3",
    (0, 1, 1, 1, 1): "4",
    (1, 1, 1, 1, 1): "5",
    (1, 1, 0, 0, 0): "6",
    (1, 1, 1, 0, 0): "7",
    (1, 1, 1, 1, 0): "8",
    (1, 0, 0, 0, 1): "9",
    (0, 0, 0, 0, 1): "0",
}


def _finger_pattern(landmarks) -> tuple:
    """(thumb, index, middle, ring, pinky) as 1=open, 0=closed."""
    lm = [(p.x, p.y) for p in landmarks]
    wrist = lm[0]

    def extended(pip, tip):
        return int(_dist(lm[tip], wrist) > _dist(lm[pip], wrist) * 1.12)

    thumb = int(_dist(lm[4], lm[17]) > _dist(lm[3], lm[17]) * 1.08)
    return (
        thumb,
        extended(6, 8),
        extended(10, 12),
        extended(14, 16),
        extended(18, 20),
    )


def guess_easy_letter(results):
    """Detect an Easy Alphabet letter. Returns (letter, confidence)."""
    if not results.multi_hand_landmarks:
        return None, 0.0
    patterns = [_finger_pattern(hand.landmark) for hand in results.multi_hand_landmarks]
    if len(patterns) == 1:
        letter = EASY_PATTERNS.get(patterns[0])
        return (letter, 0.9) if letter else (None, 0.0)
    # Spacebar: both thumbs up, everything else closed.
    if patterns == [(1, 0, 0, 0, 0), (1, 0, 0, 0, 0)]:
        return "Space", 0.9
    # Backspace: both fists.
    if patterns == [(0, 0, 0, 0, 0), (0, 0, 0, 0, 0)]:
        return "Delete", 0.9
    # Enter: both index fingers up.
    if patterns == [(0, 1, 0, 0, 0), (0, 1, 0, 0, 0)]:
        return "Enter", 0.9
    # Numbers: one hand signs, the other is a fist.
    if (0, 0, 0, 0, 0) in patterns:
        other = patterns[1] if patterns[0] == (0, 0, 0, 0, 0) else patterns[0]
        digit = NUMBER_PATTERNS.get(other)
        if digit:
            return digit, 0.9
    # Two hands: one is the open "second group" hand, the other signs.
    # If both are open, the letter is the open-hand pattern in group two.
    signing = None
    for pattern in patterns:
        if pattern != (1, 1, 1, 1, 1):
            signing = pattern
            break
    if signing is None:
        signing = (1, 1, 1, 1, 1)
    base = EASY_PATTERNS.get(signing)
    if not base:
        return None, 0.0
    return chr(ord(base) + 13), 0.9  # A-M pattern + second hand = N-Z
