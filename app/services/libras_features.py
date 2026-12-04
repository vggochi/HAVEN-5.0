from __future__ import annotations

import numpy as np

FRAMES_PER_SEQUENCE = 32
FEATURES_PER_HAND = 67
FEATURES_PER_FRAME = FEATURES_PER_HAND * 2
WORD_FEATURE_COUNTS = {
    1: FRAMES_PER_SEQUENCE * FEATURES_PER_FRAME,
    2: FRAMES_PER_SEQUENCE * FEATURES_PER_FRAME,
    3: (2 * 8 + 2 * 3 + 7) * FEATURES_PER_FRAME + FRAMES_PER_SEQUENCE * 3 + 2 * 3 * 4,
}


def hand_to_vector(hand: dict) -> np.ndarray:
    """Converte 21 landmarks em 67 valores: forma relativa + posição do pulso + escala."""
    points = hand.get("landmarks") or []
    if len(points) != 21:
        return np.zeros(FEATURES_PER_HAND, dtype=np.float32)

    pts = np.array(
        [[float(p.get("x", 0)), float(p.get("y", 0)), float(p.get("z", 0))]
         for p in points],
        dtype=np.float32,
    )
    wrist = pts[0].copy()
    scale = float(np.linalg.norm(pts[9, :2] - wrist[:2]))
    if not np.isfinite(pts).all() or scale < 1e-5:
        return np.zeros(FEATURES_PER_HAND, dtype=np.float32)
    relative = (pts - wrist) / scale
    vector = np.concatenate([relative.reshape(-1), wrist, np.array([scale], dtype=np.float32)])
    return vector.astype(np.float32)


def frame_to_vector(hands: list[dict] | None) -> np.ndarray:
    """Ordena as mãos em slots Left/Right. Mãos sem identificação usam o primeiro slot livre."""
    left = np.zeros(FEATURES_PER_HAND, dtype=np.float32)
    right = np.zeros(FEATURES_PER_HAND, dtype=np.float32)
    unknown = []

    for hand in hands or []:
        side = str(hand.get("handedness", "Unknown")).lower()
        vector = hand_to_vector(hand)
        if side == "left":
            left = vector
        elif side == "right":
            right = vector
        else:
            unknown.append(vector)

    if unknown:
        if not np.any(left):
            left = unknown.pop(0)
        if unknown and not np.any(right):
            right = unknown.pop(0)

    return np.concatenate([left, right]).astype(np.float32)


def sequence_to_vector(frames: list[dict], n_frames: int = FRAMES_PER_SEQUENCE) -> np.ndarray:
    """Reamostra uma sequência para n_frames e concatena os vetores por frame."""
    if not frames:
        raise ValueError("A sequência precisa conter frames.")

    return resample_vectors(np.stack([frame_to_vector(frame.get("hands")) for frame in frames]), n_frames)


def resample_vectors(vectors: np.ndarray, n_frames: int = FRAMES_PER_SEQUENCE) -> np.ndarray:
    indices = np.linspace(0, len(vectors) - 1, n_frames).round().astype(int)
    return vectors[indices].reshape(-1)


def normalize_word_clip(vectors: np.ndarray) -> np.ndarray:
    """Crop motion and normalize wrist trajectories and relative hand size."""
    hands = vectors.reshape(-1, 2, FEATURES_PER_HAND).copy()
    visible = hands[:, :, -1] > 0
    scale = np.median(hands[:, :, -1][visible])
    wrists = hands[:, :, 63:66]
    displacement = np.linalg.norm(np.diff(wrists[:, :, :2], axis=0) / scale, axis=-1)
    shape_xy = hands[:, :, :63].reshape(-1, 2, 21, 3)[..., :2]
    shape_change = np.linalg.norm(np.diff(shape_xy, axis=0), axis=-1).mean(axis=-1)
    motion = (displacement + shape_change) * (visible[1:] & visible[:-1])
    moving = np.flatnonzero(motion.max(axis=1) > 0.22)
    if len(moving):
        hands = hands[max(0, moving[0] - 2):moving[-1] + 4]
        visible = hands[:, :, -1] > 0
        wrists = hands[:, :, 63:66]

    wrists[visible] = (wrists[visible] - np.median(wrists[visible], axis=0)) / scale
    hands[:, :, -1][visible] /= scale
    return hands.reshape(-1, FEATURES_PER_FRAME)

def summarize_word_motion(sequence: np.ndarray, raw_vectors: np.ndarray) -> np.ndarray:
    # Keep short motion phases while making the features less sensitive to timing jitter.
    sample = sequence.reshape(FRAMES_PER_SEQUENCE, 2, FEATURES_PER_HAND)
    bins = sample.reshape(8, 4, 2, FEATURES_PER_HAND)
    phase_means = bins.mean(axis=1)
    quantiles = (0.1, 0.5, 0.9)
    wrist_distance = sample[:, 0, 63:66] - sample[:, 1, 63:66]
    hand_location = []
    for hand in raw_vectors.reshape(-1, 2, FEATURES_PER_HAND).transpose(1, 0, 2):
        visible = hand[:, -1] > 0
        locations = np.quantile(hand[visible, 63:67], quantiles, axis=0) if visible.any() else np.zeros((3, 4))
        hand_location.append(locations.ravel())
    return np.concatenate([
        phase_means.ravel(),
        bins.std(axis=1).ravel(),
        np.quantile(sample, quantiles, axis=0).ravel(),
        np.quantile(np.diff(sample, axis=0), quantiles, axis=0).ravel(),
        wrist_distance.ravel(),
        np.abs(np.diff(phase_means, axis=0)).ravel(),
        *hand_location,
    ]).astype(np.float32)
