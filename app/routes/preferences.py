from fastapi import APIRouter, Depends, HTTPException
from app.schemas.profile import PreferencesUpdate
from app.security import get_current_user
from app.services.supabase import supabase_request
router=APIRouter(prefix='/api/preferences',tags=['Preferências'])
COLS='idioma_interface,notificacoes_ativas,tema'
@router.get('/')
async def get_preferences(user=Depends(get_current_user)):
    rows=await supabase_request('GET','/rest/v1/perfis',token=user['token'],params={'id':'eq.'+user['id'],'select':COLS})
    if not rows: raise HTTPException(404,'Preferências não encontradas.')
    return {'success':True,'preferences':rows[0]}
@router.patch('/')
async def update_preferences(dados:PreferencesUpdate,user=Depends(get_current_user)):
    values=dados.model_dump(exclude_none=True)
    if not values: raise HTTPException(400,'Informe uma preferência.')
    rows=await supabase_request('PATCH','/rest/v1/perfis',token=user['token'],params={'id':'eq.'+user['id'],'select':COLS},json=values,prefer='return=representation')
    if not rows: raise HTTPException(404,'Preferências não encontradas.')
    return {'success':True,'preferences':rows[0]}
