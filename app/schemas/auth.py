from pydantic import BaseModel, EmailStr, Field
class LoginRequest(BaseModel):
    email: EmailStr
    senha: str = Field(min_length=8,max_length=128)
class RegisterRequest(LoginRequest):
    nome_exibicao: str = Field(min_length=2,max_length=100)
class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1,max_length=4096)


class ResendConfirmationRequest(BaseModel):
    email: EmailStr
