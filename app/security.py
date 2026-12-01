from fastapi import Header, HTTPException
from app.services.supabase import supabase_request

async def get_current_user(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.startswith('Bearer ') or not authorization[7:].strip():
        raise HTTPException(401, 'Autenticação necessária.')
    token = authorization[7:].strip()
    user = await supabase_request('GET', '/auth/v1/user', token=token)
    if not user or not user.get('id'):
        raise HTTPException(401, 'Usuário não autenticado.')
    return {'id':user['id'], 'email':user.get('email'), 'user':user, 'token':token}
