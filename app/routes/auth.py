from urllib.parse import urlencode
from fastapi import APIRouter, Depends, HTTPException
from app.config import FRONTEND_URL
from app.schemas.auth import RegisterRequest, LoginRequest, RefreshRequest, ResendConfirmationRequest
from app.security import get_current_user
from app.services.supabase import supabase_request
router=APIRouter(prefix='/api/auth',tags=['Autenticação'])
def confirmation_path(action: str) -> str:
    query = urlencode({'redirect_to': FRONTEND_URL + '/?confirmed=1'})
    return f'/auth/v1/{action}?{query}'


@router.post('/register',status_code=201)
async def register(dados:RegisterRequest):
    path = confirmation_path('signup')
    r=await supabase_request('POST',path,json={'email':str(dados.email),'password':dados.senha,'data':{'nome_exibicao':dados.nome_exibicao}})
    return {'success':True,'message':'Cadastro enviado. Verifique seu e-mail para confirmar a conta.','user':r.get('user') or (r if r.get('id') else None),'session':r if r.get('access_token') else r.get('session')}
@router.post('/resend-confirmation')
async def resend_confirmation(dados: ResendConfirmationRequest):
    try:
        await supabase_request(
            'POST', confirmation_path('resend'),
            json={'type': 'signup', 'email': str(dados.email)},
        )
    except HTTPException as error:
        if error.status_code == 429:
            raise HTTPException(429, 'Aguarde alguns minutos antes de pedir outro e-mail.') from error
        if error.status_code >= 500 or error.status_code in (401, 403):
            raise HTTPException(503, 'O reenvio está indisponível no momento. Tente mais tarde.') from error
        raise HTTPException(400, 'Não foi possível solicitar o reenvio. Confira o endereço de e-mail e tente novamente.') from error
    return {
        'success': True,
        'message': 'Se houver uma confirmação pendente para esse endereço, confira sua caixa de entrada e a pasta de spam.',
    }


@router.post('/login')
async def login(dados:LoginRequest):
    r=await supabase_request('POST','/auth/v1/token?grant_type=password',json={'email':str(dados.email),'password':dados.senha})
    return {'success':True,**r}
@router.post('/refresh')
async def refresh(dados:RefreshRequest):
    r=await supabase_request('POST','/auth/v1/token?grant_type=refresh_token',json={'refresh_token':dados.refresh_token})
    return {'success':True,**r}
@router.post('/logout')
async def logout(user=Depends(get_current_user)):
    await supabase_request('POST','/auth/v1/logout',token=user['token'])
    return {'success':True,'message':'Sessão encerrada.'}
@router.get('/me')
async def me(user=Depends(get_current_user)):
    return {'success':True,'user':user['user']}
