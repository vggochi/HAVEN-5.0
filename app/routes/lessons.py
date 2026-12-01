from fastapi import APIRouter,HTTPException
from app.services.supabase import supabase_request
router=APIRouter(prefix='/api/lessons',tags=['Aprendizado'])
@router.get('/')
async def list_lessons():
    rows=await supabase_request('GET','/rest/v1/licoes',params={'select':'*','status':'eq.publicado','order':'ordem.asc,id.asc'}) or []
    return {'success':True,'total':len(rows),'lessons':rows}
@router.get('/{lesson_id}')
async def get_lesson(lesson_id:str):
    rows=await supabase_request('GET','/rest/v1/licoes',params={'select':'*','id':'eq.'+lesson_id,'status':'eq.publicado'}) or []
    if not rows: raise HTTPException(404,'Lição não encontrada.')
    return {'success':True,'lesson':rows[0]}

from datetime import datetime, timezone
from uuid import UUID
from fastapi import Depends
from pydantic import BaseModel, Field
from app.security import get_current_user
from app.services.libras import catalog

async def exercise_rows(lesson_id,token=None):
    return await supabase_request('GET','/rest/v1/exercicios',token=token,params={'select':'id,licao_id,titulo,tipo,pergunta,conteudo,resposta_correta,pontos,ordem','licao_id':'eq.'+str(lesson_id),'status':'eq.publicado','order':'ordem.asc,id.asc','limit':100}) or []

@router.get('/{lesson_id}/activities')
async def activities(lesson_id:UUID):
    lesson=(await get_lesson(str(lesson_id)))['lesson']
    exercises=await exercise_rows(lesson_id)
    slugs={s for e in exercises for s in (e.get('conteudo') or {}).get('sinais',[])}
    vocabulary=[s for s in await catalog() if s['slug'] in slugs] if slugs else []
    public=[]
    for e in exercises:
        c=e.get('conteudo') or {}
        if e.get('tipo') not in ('multipla_escolha','verdadeiro_falso') or not c.get('opcoes'): continue
        public.append({k:e[k] for k in ('id','titulo','tipo','pergunta','pontos')} | {'opcoes':c['opcoes']})
    return {'success':True,'lesson':lesson,'exercises':public,'vocabulary':vocabulary}

class QuizAttempt(BaseModel):
    answers: dict[UUID,str] = Field(min_length=1,max_length=100)

@router.post('/{lesson_id}/activities')
async def submit_activities(lesson_id:UUID,dados:QuizAttempt,user=Depends(get_current_user)):
    await get_lesson(str(lesson_id))
    exercises=[e for e in await exercise_rows(lesson_id,user['token']) if e.get('tipo') in ('multipla_escolha','verdadeiro_falso') and (e.get('conteudo') or {}).get('opcoes')]
    if not exercises: raise HTTPException(400,'Esta lição ainda não tem atividades.')
    answers={str(k):v for k,v in dados.answers.items()}
    if set(answers)!=set(str(e['id']) for e in exercises): raise HTTPException(400,'Responda todas as perguntas da lição.')
    feedback=[]; records=[]
    for e in exercises:
        eid=str(e['id']); c=e.get('conteudo') or {}; chosen=answers[eid]
        if chosen not in c['opcoes']: raise HTTPException(400,'Alternativa inválida.')
        correct=(e.get('resposta_correta') or {}).get('resposta')
        if correct not in c['opcoes']: raise HTTPException(409,'Atividade precisa de revisão.')
        hit=chosen==correct; points=(e.get('pontos') or 0) if hit else 0
        records.append({'usuario_id':user['id'],'exercicio_id':eid,'resposta_usuario':{'resposta':chosen},'correto':hit,'pontos_obtidos':points,'concluido':True})
        feedback.append({'id':eid,'correto':hit,'resposta_correta':correct,'explicacao':c.get('explicacao') or 'Revise o conteúdo e tente novamente.','pontos':points})
    percentage=round(100*sum(f['correto'] for f in feedback)/len(feedback)); passed=percentage>=70
    await supabase_request('POST','/rest/v1/resultados_exercicios',token=user['token'],json=records,prefer='return=minimal')
    old=await supabase_request('GET','/rest/v1/progresso_aprendizado',token=user['token'],params={'select':'percentual_concluido,concluida,concluida_em','usuario_id':'eq.'+user['id'],'licao_id':'eq.'+str(lesson_id)}) or []
    previous=old[0] if old else {}; completed=bool(previous.get('concluida') or passed)
    now=datetime.now(timezone.utc).isoformat()
    # percentual_concluido mede a conclusão da lição; a nota da tentativa é separada.
    progress={'usuario_id':user['id'],'licao_id':str(lesson_id),'concluida':completed,'percentual_concluido':100 if completed else max(percentage,float(previous.get('percentual_concluido') or 0)),'concluida_em':previous.get('concluida_em') or (now if completed else None),'atualizado_em':now}
    await supabase_request('POST','/rest/v1/progresso_aprendizado',token=user['token'],params={'on_conflict':'usuario_id,licao_id'},json=progress,prefer='resolution=merge-duplicates,return=minimal')
    return {'success':True,'percentual':percentage,'aprovado':passed,'concluida':completed,'pontos':sum(f['pontos'] for f in feedback),'feedback':feedback}
