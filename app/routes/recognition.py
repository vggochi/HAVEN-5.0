from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from app.services.libras_model import IncompatibleModelError, model_digest, model_for_mode, predict

router = APIRouter(prefix="/api/recognition", tags=["Reconhecimento de Libras"])


class Landmark(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    x: float
    y: float
    z: float = 0.0


class Hand(BaseModel):
    handedness: str = "Unknown"
    landmarks: list[Landmark] = Field(min_length=21, max_length=21)


class Frame(BaseModel):
    hands: list[Hand] = Field(default_factory=list, max_length=2)


class PredictRequest(BaseModel):
    mode: Literal["letters", "words"]
    frames: list[Frame] = Field(min_length=1, max_length=64)
    motion_capture: bool = False


def model_status(mode: str):
    try:
        path, modified, payload = model_for_mode(mode)
        classifier = payload["model"]
        return {
            "ready": True,
            "classes": [str(label) for label in classifier.classes_],
            "classifier": type(classifier).__name__,
            "feature_version": payload["feature_version"],
            "model_threshold": payload.get("threshold"),
            "capture_min_ms": payload.get("capture_min_ms"),
            "capture_max_ms": 5800 if mode == "words" else payload.get("capture_max_ms"),
            "camera_threshold": payload.get("camera_policy", {}).get("threshold"),
            "camera_classifier": type(payload["camera_model"]).__name__ if "camera_model" in payload else None,
            "sha256": model_digest(str(path), modified),
        }
    except FileNotFoundError:
        return {"ready": False, "classes": []}
    except Exception:
        return {"ready": False, "classes": [], "error": "Modelo incompatível ou inválido"}


@router.get("/health")
def recognition_health():
    return {
        "success": True,
        "service": "HAVEN Libras Recognition",
        "modes": ["letters", "words"],
        "models": {mode: model_status(mode) for mode in ("letters", "words")},
    }


@router.post("/predict")
def recognition_predict(payload: PredictRequest):
    frames = [
        {
            "hands": [
                {
                    "handedness": hand.handedness,
                    "landmarks": [point.model_dump() for point in hand.landmarks],
                }
                for hand in frame.hands
            ]
        }
        for frame in payload.frames
    ]

    try:
        return predict(payload.mode, frames, motion_capture=payload.motion_capture)
    except (FileNotFoundError, IncompatibleModelError) as exc:
        raise HTTPException(status_code=503, detail="Modelo de reconhecimento indisponível.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Falha no reconhecimento. Consulte o terminal do backend.") from exc
