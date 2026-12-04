from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from app.services.libras_features import frame_to_vector, sequence_to_vector, multimodal_sequence, multimodal_usable

BACKEND_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.getenv("HAVEN_MODELS_DIR", str(BACKEND_DIR / "models")))
DEFAULT_THRESHOLD = float(os.getenv("HAVEN_RECOGNITION_THRESHOLD", "0.60"))


@lru_cache(maxsize=4)
def load_model(path: str, modified: int):
    return joblib.load(path)

def predict(mode: str, frames: list[dict]) -> dict:
    if mode not in {"letters", "words", "sentences"}:
        raise ValueError("Modo inválido. Use letters, words ou sentences.")

    model_path = MODEL_DIR / f"{mode}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo {mode} ainda não treinado: {model_path}")

    if not frames:
        raise ValueError("Nenhum frame recebido.")

    payload = load_model(str(model_path), model_path.stat().st_mtime_ns)
    classifier = payload["model"]
    if mode == "sentences" and (payload.get("mode") != "sentences" or payload.get("feature_version") != 2):
        raise ValueError("Modelo de frases incompatível.")

    if mode == "sentences":
        if not multimodal_usable(frames):
            return {"success": True, "mode": mode, "accepted": False, "label": None, "confidence": 0.0, "message": "Enquadre rosto, tronco e mãos durante a frase."}
        vector = multimodal_sequence(frames, int(payload.get("frames", 64))).ravel()
    elif mode == "letters":
        visible_frames = [f for f in frames if f.get("hands")]
        if not visible_frames:
            return {"success":True,"mode":mode,"accepted":False,"label":None,"confidence":0.0,"message":"Nenhuma mão detectada."}
        if len(visible_frames) < 4:
            return {"success": True, "mode": mode, "accepted": False, "label": None, "confidence": 0.0, "message": "Mantenha a mão visível por mais tempo."}
        if payload.get("sequence_model", False):
            visible = [i for i, f in enumerate(frames) if f.get("hands")]
            if len(visible) < 8:
                return {"success": True, "mode": mode, "accepted": False, "label": None, "confidence": 0.0, "message": "Sequência muito curta."}
            vector = sequence_to_vector(frames[visible[0]:visible[-1]+1], int(payload.get("frames", 32)))
        else:
            # Classify several frames instead of trusting a single noisy snapshot.
            indices = np.linspace(0, len(visible_frames) - 1, min(12, len(visible_frames))).round().astype(int)
            vectors = np.stack([frame_to_vector(visible_frames[i]["hands"]) for i in indices])
            frame_probs = classifier.predict_proba(vectors)
            vector = None
    else:
        visible = [i for i, f in enumerate(frames) if f.get("hands")]
        if len(visible) < (20 if mode == "sentences" else 8):
            return {"success": True, "mode": mode, "accepted": False, "label": None, "candidate": None, "confidence": 0.0, "message": "Movimento insuficiente ou mãos fora do enquadramento."}
        vector = sequence_to_vector(frames[visible[0]:visible[-1]+1], int(payload.get("frames", 32)))

    probabilities = frame_probs.mean(axis=0) if vector is None else classifier.predict_proba(vector.reshape(1, -1))[0]
    best_index = int(np.argmax(probabilities))
    label = str(classifier.classes_[best_index])
    confidence = float(probabilities[best_index])
    threshold = float(os.getenv("HAVEN_RECOGNITION_THRESHOLD", str(DEFAULT_THRESHOLD)))
    ordered = np.sort(probabilities)
    margin = float(ordered[-1] - ordered[-2]) if len(ordered)>1 else 0.0
    agreement = float(np.mean(np.argmax(frame_probs, axis=1) == best_index)) if vector is None else 1.0
    if mode == "sentences":
        threshold = max(threshold, 0.75)
    accepted = confidence >= threshold and margin >= 0.15 and agreement >= 0.70

    return {
        "success": True,
        "mode": mode,
        "label": label if accepted else None,
        "candidate": label,
        "confidence": round(confidence, 4),
        "threshold": threshold,
        "margin": round(margin, 4),
        "accepted": accepted,
        "agreement": round(agreement, 4),
        "message": "Sinal reconhecido." if accepted else "Sinal não identificado com confiança suficiente.",
    }
