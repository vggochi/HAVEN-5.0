from fastapi import APIRouter,Depends,HTTPException,Query
from app.security import get_current_user
from app.schemas.translations import TranslationCreate,TextToSignRequest,SignToTextRequest,SignLandmarksRequest
from app.services.supabase import supabase_request
from app.services.libras import text_to_sign
from app.services.libras_model import predict
router=APIRouter(prefix='/api/translations',tags=['Traduções'])
@router.post('/text-to-sign')
async def translate_text(dados:TextToSignRequest,user=Depends(get_current_user)):
    return {'success':True,'translation':await text_to_sign(dados.texto,user['token'])}
@router.post('/sign-to-text')
async def legacy_translate(dados:SignToTextRequest,user=Depends(get_current_user)):
    raise HTTPException(501,'Use o endpoint /api/recognition/predict para enviar landmarks.')
@router.post('/sign-to-text/landmarks')
def legacy_landmarks(dados:SignLandmarksRequest,user=Depends(get_current_user)):
    frames=[]
    for frame in dados.frames:
        hands=[]
        for side,points in [('Left',frame.left_hand),('Right',frame.right_hand)]:
            if points: hands.append({'handedness':side,'landmarks':[dict(zip(('x','y','z'),p)) for p in points]})
        frames.append({'hands':hands})
    try: return {'success':True,'recognition':predict('words',frames)}
    except FileNotFoundError: raise HTTPException(503,'Modelo ainda não treinado.')
    except ValueError as e: raise HTTPException(400,str(e))

def public_row(row):
    return {**row,'tipo':'sign_to_text' if row.get('tipo_traducao')=='libras_para_portugues' else 'text_to_sign','texto_entrada':row.get('texto_entrada') or row.get('texto_original'),'texto_saida':row.get('texto_resultado')}
@router.get('/')
async def list_translations(limite:int=Query(20,ge=1,le=100),user=Depends(get_current_user)):
    rows=await supabase_request('GET','/rest/v1/traducoes',token=user['token'],params={'select':'*','usuario_id':'eq.'+user['id'],'order':'criado_em.desc','limit':limite}) or []
    return {'success':True,'total':len(rows),'translations':[public_row(r) for r in rows]}
@router.post('/',status_code=201)
async def save_translation(dados:TranslationCreate,user=Depends(get_current_user)):
    sign=dados.tipo=='sign_to_text'
    payload={'usuario_id':user['id'],'tipo_traducao':'libras_para_portugues' if sign else 'portugues_para_libras','texto_original':dados.texto_entrada,'texto_resultado':dados.texto_saida,'texto_entrada':dados.texto_entrada,'idioma_origem':'libras' if sign else 'pt-BR','idioma_destino':'pt-BR' if sign else 'libras'}
    rows=await supabase_request('POST','/rest/v1/traducoes',token=user['token'],json=payload,prefer='return=representation')
    if not rows: raise HTTPException(400,'Tradução não salva.')
    return {'success':True,'translation':public_row(rows[0])}
@router.delete('/{translation_id}')
async def delete_translation(translation_id:str,user=Depends(get_current_user)):
    await supabase_request('DELETE','/rest/v1/traducoes',token=user['token'],params={'id':'eq.'+translation_id,'usuario_id':'eq.'+user['id']})
    return {'success':True}
@router.delete('/')
async def clear_translations(user=Depends(get_current_user)):
    await supabase_request('DELETE','/rest/v1/traducoes',token=user['token'],params={'usuario_id':'eq.'+user['id']})
    return {'success':True}

@router.get('/dictionary/catalog')
async def dictionary_catalog():
    from app.services.libras import catalog
    rows=await catalog()
    return {'success':True,'total':len(rows),'signs':rows}
