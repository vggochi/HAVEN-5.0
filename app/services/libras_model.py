from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from app.services.libras_features import frame_to_vector, sequence_to_vector

BACKEND_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.getenv("HAVEN_MODELS_DIR", str(BACKEND_DIR / "models")))
DEFAULT_THRESHOLD = 0.60


@lru_cache(maxsize=4)
def load_model(path: str, modified: int):
    return joblib.load(path)

def predict(mode: str, frames: list[dict]) -> dict:
    if mode not in {"letters", "words"}:
        raise ValueError("Modo inválido. Use letters ou words.")

    model_path = MODEL_DIR / f"{mode}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo {mode} ainda não treinado: {model_path}")

    if not frames:
        raise ValueError("Nenhum frame recebido.")

    payload = load_model(str(model_path), model_path.stat().st_mtime_ns)
    classifier = payload["model"]

    if mode == "letters":
        visible_frames = [f for f in frames if f.get("hands")]
        if not visible_frames:
            return {"success":True,"mode":mode,"accepted":False,"label":None,"confidence":0.0,"message":"Nenhuma mão detectada."}
        vector = frame_to_vector(visible_frames[len(visible_frames)//2]["hands"])
    else:
        visible = [i for i, f in enumerate(frames) if f.get("hands")]
        if len(visible) < 8:
            return {"success": True, "mode": mode, "accepted": False, "label": None, "candidate": None, "confidence": 0.0, "message": "Movimento insuficiente ou mãos fora do enquadramento."}
        vector = sequence_to_vector(frames[visible[0]:visible[-1]+1], int(payload.get("frames", 32)))

    probabilities = classifier.predict_proba(vector.reshape(1, -1))[0]
    best_index = int(np.argmax(probabilities))
    label = str(classifier.classes_[best_index])
    confidence = float(probabilities[best_index])
    model_threshold = payload.get("threshold", DEFAULT_THRESHOLD)
    threshold = float(os.getenv("HAVEN_RECOGNITION_THRESHOLD", str(model_threshold)))
    ordered = np.sort(probabilities)
    margin = float(ordered[-1] - ordered[-2]) if len(ordered)>1 else 0.0
    accepted = confidence >= threshold and margin >= 0.10

    return {
        "success": True,
        "mode": mode,
        "label": label if accepted else None,
        "candidate": label,
        "confidence": round(confidence, 4),
        "threshold": threshold,
        "margin": round(margin, 4),
        "accepted": accepted,
        "message": "Sinal reconhecido." if accepted else "Sinal não identificado com confiança suficiente.",
    }
