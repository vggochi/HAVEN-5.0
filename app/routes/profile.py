from fastapi import APIRouter, Depends, HTTPException
from app.schemas.profile import ProfileUpdate
from app.security import get_current_user
from app.services.supabase import supabase_request
router=APIRouter(prefix='/api/profile',tags=['Perfil'])
@router.get('/')
async def get_profile(user=Depends(get_current_user)):
    rows=await supabase_request('GET','/rest/v1/perfis',token=user['token'],params={'id':'eq.'+user['id'],'select':'*'})
    if not rows: raise HTTPException(404,'Perfil não encontrado.')
    return {'success':True,'profile':{**rows[0],'email':user['email']}}
@router.patch('/')
async def update_profile(dados:ProfileUpdate,user=Depends(get_current_user)):
    values=dados.model_dump(exclude_unset=True,exclude_none=True,mode='json')
    email=values.pop('email',None)
    changed=bool(email and email!=user['email'])
    if changed:
        await supabase_request('PUT','/auth/v1/user',token=user['token'],json={'email':email})
    if values:
        rows=await supabase_request('PATCH','/rest/v1/perfis',token=user['token'],params={'id':'eq.'+user['id']},json=values,prefer='return=representation')
        if not rows: raise HTTPException(404,'Perfil não encontrado ou atualização não permitida.')
    return {**(await get_profile(user)),'email_update_requested':changed,'message':'Perfil atualizado.'}
