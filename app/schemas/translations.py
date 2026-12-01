from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, model_validator
class TranslationCreate(BaseModel):
    tipo: Literal['text_to_sign','sign_to_text']
    texto_entrada: str = Field(min_length=1,max_length=5000)
    texto_saida: str = Field(min_length=1,max_length=10000)
class TextToSignRequest(BaseModel):
    texto: str = Field(min_length=1,max_length=1000)
class SignToTextRequest(BaseModel):
    video_url: str | None = None
    observacoes: str | None = Field(default=None,max_length=500)
class LandmarkFrame(BaseModel):
    model_config=ConfigDict(allow_inf_nan=False)
    left_hand:list[tuple[float,float,float]]|None=None
    right_hand:list[tuple[float,float,float]]|None=None
    @model_validator(mode='after')
    def validate_hands(self):
        if any(h is not None and len(h)!=21 for h in (self.left_hand,self.right_hand)):
            raise ValueError('Cada mão deve conter 21 pontos.')
        return self
class SignLandmarksRequest(BaseModel):
    frames:list[LandmarkFrame]=Field(min_length=1,max_length=120)
    fps:int=Field(default=30,ge=1,le=60)
