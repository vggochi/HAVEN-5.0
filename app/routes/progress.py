from datetime import datetime,timezone
from fastapi import APIRouter,Depends,HTTPException
from pydantic import BaseModel,Field
from app.security import get_current_user
from app.services.supabase import supabase_request
router=APIRouter(prefix='/api/progress',tags=['Progresso'])
class ProgressUpdate(BaseModel):
    concluida:bool=True
    pontuacao:int|None=Field(default=None,ge=0,le=100)
@router.get('/')
async def get_progress(user=Depends(get_current_user)):
    rows=await supabase_request('GET','/rest/v1/progresso_aprendizado',token=user['token'],params={'usuario_id':'eq.'+user['id'],'select':'*'}) or []
    return {'success':True,'total':len(rows),'progress':rows}
@router.put('/{lesson_id}')
async def update_progress(lesson_id:str,dados:ProgressUpdate,user=Depends(get_current_user)):
    from app.routes.lessons import get_lesson, exercise_rows
    await get_lesson(lesson_id)
    if await exercise_rows(lesson_id,user['token']):
        raise HTTPException(409,'Conclua as atividades da lição para atualizar o progresso.')
    now=datetime.now(timezone.utc).isoformat()
    values={'usuario_id':user['id'],'licao_id':lesson_id,'concluida':dados.concluida,'percentual_concluido':100 if dados.concluida else 0,'concluida_em':now if dados.concluida else None,'atualizado_em':now}
    rows=await supabase_request('POST','/rest/v1/progresso_aprendizado',token=user['token'],params={'on_conflict':'usuario_id,licao_id'},json=values,prefer='resolution=merge-duplicates,return=representation')
    if not rows: raise HTTPException(400,'Progresso não salvo.')
    return {'success':True,'progress':rows[0]}
