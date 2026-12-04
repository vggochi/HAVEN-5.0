from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from app.services.libras_features import (
    FEATURES_PER_FRAME,
    FEATURES_PER_HAND,
    FRAMES_PER_SEQUENCE,
    frame_to_vector,
    normalize_word_clip,
    resample_vectors,
)

BACKEND_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.getenv("HAVEN_MODELS_DIR", str(BACKEND_DIR / "models")))
DEFAULT_THRESHOLD = 0.60
MIN_MARGIN = 0.10
MIN_WORD_MOTION = 0.45
UNKNOWN_MESSAGE = "Sinal não identificado. Tente novamente."


class IncompatibleModelError(Exception):
    pass


@lru_cache(maxsize=4)
def load_model(path: str, modified: int):
    return joblib.load(path)


@lru_cache(maxsize=4)
def model_digest(path: str, modified: int) -> str:
    with open(path, "rb") as artifact:
        return hashlib.file_digest(artifact, "sha256").hexdigest()


def model_for_mode(mode: str):
    if mode not in {"letters", "words"}:
        raise ValueError("Modo inválido. Use letters ou words.")
    path = MODEL_DIR / f"{mode}.joblib"
    modified = path.stat().st_mtime_ns
    try:
        payload = load_model(str(path), modified)
    except Exception as exc:
        raise IncompatibleModelError("Falha ao carregar o modelo.") from exc
    if not isinstance(payload, dict):
        raise IncompatibleModelError("Formato de modelo inválido.")
    classifier = payload.get("model")
    classes = list(getattr(classifier, "classes_", []))
    expected = FEATURES_PER_FRAME
    if mode == "words":
        expected *= FRAMES_PER_SEQUENCE
    if (
        payload.get("mode") != mode
        or payload.get("feature_version") not in ({1, 2} if mode == "words" else {1})
        or (mode == "words" and payload.get("frames") != FRAMES_PER_SEQUENCE)
        or getattr(classifier, "n_features_in_", 0) != expected
        or not callable(getattr(classifier, "predict_proba", None))
        or len(classes) < 2
        or any(not isinstance(c, str) or not c.strip() for c in classes)
        or ("classes" in payload and list(payload["classes"]) != classes)
        or (mode == "letters" and any(len(c) != 1 or c not in "ABCDEFGHIKLMNOPQRSTUVWXY" for c in classes))
    ):
        raise IncompatibleModelError("Modelo incompatível com os landmarks do HAVEN.")
    return path, modified, payload


def enough_word_motion(vectors: np.ndarray) -> bool:
    # Compare each hand only against frames where its slot is present.
    for slot in range(2):
        hand = vectors[:, slot * FEATURES_PER_HAND:(slot + 1) * FEATURES_PER_HAND]
        hand = hand[hand[:, -1] > 0]
        if len(hand) < 4:
            continue
        wrist_span = np.linalg.norm(np.ptp(hand[:, 63:65], axis=0)) / np.median(hand[:, -1])
        shape_span = np.ptp(hand[:, :63].reshape(-1, 21, 3)[:, :, :2], axis=0)
        if max(wrist_span, np.median(np.linalg.norm(shape_span, axis=1))) >= MIN_WORD_MOTION:
            return True
    return False


def word_features(vectors: np.ndarray, version: int) -> tuple[np.ndarray, bool]:
    visible = np.flatnonzero(np.any(vectors, axis=1))
    if not len(visible):
        return resample_vectors(vectors), False
    clip = vectors[visible[0]:visible[-1] + 1]
    eligible = len(visible) >= 8 and len(visible) / len(clip) >= 0.8 and enough_word_motion(clip)
    if version == 2:
        clip = normalize_word_clip(clip)
    return resample_vectors(clip), eligible


def predict(mode: str, frames: list[dict]) -> dict:
    _, _, payload = model_for_mode(mode)
    classifier = payload["model"]
    model_threshold = float(payload.get("threshold", DEFAULT_THRESHOLD))
    configured = float(os.getenv("HAVEN_RECOGNITION_THRESHOLD", str(model_threshold)))
    threshold = max(model_threshold, configured)
    rejected = {
        "success": True, "mode": mode, "label": None, "candidate": None,
        "confidence": 0.0, "threshold": threshold, "margin": 0.0,
        "accepted": False, "message": UNKNOWN_MESSAGE,
    }

    if not frames:
        return rejected
    vectors = np.stack([frame_to_vector(frame.get("hands")) for frame in frames])
    if mode == "letters":
        visible = np.flatnonzero(np.any(vectors, axis=1))
        if len(visible) < 5 or len(visible) / (visible[-1] - visible[0] + 1) < 0.8:
            return rejected
        # Each letter must meet the confidence and margin on a majority of frames.
        probabilities = classifier.predict_proba(vectors[visible])
    else:
        vector, eligible = word_features(vectors, payload["feature_version"])
        if not eligible:
            return rejected
        probabilities = classifier.predict_proba(vector.reshape(1, -1))

    average = probabilities.mean(axis=0)
    best = int(np.argmax(average))
    confidence = float(average[best])
    ordered = np.sort(average)
    margin = float(ordered[-1] - ordered[-2])
    if confidence < threshold or margin < MIN_MARGIN:
        return {**rejected, "confidence": round(confidence, 4), "margin": round(margin, 4)}
    if mode == "letters":
        frame_margin = probabilities[:, best] - np.max(np.delete(probabilities, best, axis=1), axis=1)
        agreeing = (probabilities[:, best] >= threshold) & (frame_margin >= MIN_MARGIN)
        if agreeing.mean() < 0.8:
            return rejected

    label = str(classifier.classes_[best])
    return {
        **rejected, "label": label, "candidate": label,
        "confidence": round(confidence, 4), "margin": round(margin, 4),
        "accepted": True, "message": "Sinal reconhecido.",
    }
