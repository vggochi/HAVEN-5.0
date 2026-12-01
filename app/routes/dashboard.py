from fastapi import APIRouter,Depends
from app.security import get_current_user
from app.services.supabase import supabase_request
router=APIRouter(prefix='/api/dashboard',tags=['Dashboard'])
@router.get('/')
async def get_dashboard(user=Depends(get_current_user)):
    async def owned(table,extra={}):
        return await supabase_request('GET','/rest/v1/'+table,token=user['token'],params={'select':'id','usuario_id':'eq.'+user['id'],'limit':1000,**extra}) or []
    t=await owned('traducoes'); p=await owned('progresso_aprendizado',{'concluida':'eq.true'})
    lessons=await supabase_request('GET','/rest/v1/licoes',params={'select':'id','status':'eq.publicado','limit':1000}) or []
    return {'success':True,'dashboard':{'total_traducoes':len(t),'licoes_concluidas':len(p),'total_licoes':len(lessons)}}
