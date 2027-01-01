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
