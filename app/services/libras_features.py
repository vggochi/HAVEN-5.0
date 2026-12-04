from __future__ import annotations

import numpy as np

FRAMES_PER_SEQUENCE = 32
FEATURES_PER_HAND = 67
FEATURES_PER_FRAME = FEATURES_PER_HAND * 2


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
    scale = max(scale, 1e-5)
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

    indices = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
    vectors = [frame_to_vector(frames[i].get("hands", [])) for i in indices]
    return np.concatenate(vectors).astype(np.float32)


# Version 2 sentence features; legacy letter and word vectors stay unchanged.
FACE_POINTS = 478
POSE_POINTS = 33

def _points_vector(points, count):
    if len(points or []) != count:
        return np.zeros(count * 3 + 1, dtype=np.float32)
    coords = np.asarray([[p["x"], p["y"], p.get("z", 0)] for p in points], dtype=np.float32)
    if not np.isfinite(coords).all():
        raise ValueError("Landmarks inválidos.")
    return np.concatenate([coords.ravel(), np.ones(1, dtype=np.float32)])

def multimodal_sequence(frames, n_frames=64):
    if not frames:
        raise ValueError("Sequência vazia.")
    indices = np.linspace(0, len(frames)-1, n_frames).round().astype(int)
    sequence = []
    for i in indices:
        f = frames[i]
        sequence.append(np.concatenate([frame_to_vector(f.get("hands")),
                        _points_vector(f.get("face"), FACE_POINTS),
                        _points_vector(f.get("pose"), POSE_POINTS)]))
    return np.stack(sequence).astype(np.float32)

def multimodal_usable(frames):
    return (sum(bool(f.get("hands")) for f in frames) >= 20
            and sum(len(f.get("face") or []) == FACE_POINTS for f in frames) >= max(10, len(frames)//2)
            and sum(len(f.get("pose") or []) == POSE_POINTS for f in frames) >= max(10, len(frames)//2))
