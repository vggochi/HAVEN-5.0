from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from app.services.libras_model import predict, MODEL_DIR, load_model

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
    face: list[Landmark] = Field(default_factory=list, max_length=478)
    pose: list[Landmark] = Field(default_factory=list, max_length=33)


class PredictRequest(BaseModel):
    mode: Literal["letters", "words", "sentences"]
    frames: list[Frame] = Field(min_length=1, max_length=160)


def model_status(mode: str):
    path = MODEL_DIR / f"{mode}.joblib"
    if not path.is_file():
        return {"ready": False, "classes": []}
    try:
        payload = load_model(str(path), path.stat().st_mtime_ns)
        if mode == "sentences" and (payload.get("mode") != "sentences" or payload.get("feature_version") != 2):
            return {"ready": False, "classes": [], "error": "Modelo incompatível"}
        return {"ready": True, "classes": [str(x) for x in payload["model"].classes_]}
    except Exception:
        return {"ready": False, "classes": [], "error": "Modelo incompatível ou inválido"}


@router.get("/health")
def recognition_health():
    return {
        "success": True,
        "service": "HAVEN Libras Recognition",
        "modes": ["letters", "words", "sentences"],
        "models": {mode: model_status(mode) for mode in ("letters", "words", "sentences")},
    }


@router.post("/predict")
def recognition_predict(payload: PredictRequest):
    frames = [
        {
            "face": [p.model_dump() for p in frame.face],
            "pose": [p.model_dump() for p in frame.pose],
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
        return predict(payload.mode, frames)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Modelo ainda não treinado.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Falha no reconhecimento. Consulte o terminal do backend.") from exc
