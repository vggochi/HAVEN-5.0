import re,unicodedata
from app.services.supabase import supabase_request

def norm(word):
    return ' '.join(''.join(c for c in unicodedata.normalize('NFD',str(word).casefold()) if not unicodedata.combining(c)).replace('-',' ').split())

async def catalog(token=None):
    rows=await supabase_request('GET','/rest/v1/sinais',token=token,params={'select':'id,palavra,slug,descricao,fonte,referencia_url,categorias_sinais(nome),videos_sinais(url_video,fonte,principal,ordem,status)','status':'eq.publicado','order':'palavra.asc','limit':1000}) or []
    result=[]
    for row in rows:
        videos=[v for v in row.get('videos_sinais',[]) if v.get('status')=='publicado' and v.get('url_video')]
        videos.sort(key=lambda v:(not v.get('principal'),v.get('ordem') or 1))
        video=videos[0] if videos else {}
        url=video.get('url_video') or row.get('referencia_url')
        result.append({'id':row['id'],'palavra':row['palavra'],'slug':row['slug'],'descricao':row.get('descricao'),'categoria':(row.get('categorias_sinais') or {}).get('nome') or 'Comunicação básica','sinal_disponivel':bool(url),'video_url':url,'fonte':video.get('fonte') or row.get('fonte'),'status':'available' if url else 'pending_dictionary'})
    return result

async def text_to_sign(texto,token):
    words=re.findall(r"[^\W_]+(?:[-’'][^\W_]+)*",texto,flags=re.UNICODE)
    rows=await catalog(token)
    index={}
    for row in rows:
        for value in [row['palavra'],row['slug']]: index.setdefault(norm(value),row)
    # Reconhece expressões cadastradas antes de palavras individuais.
    max_words=max((len(k.split()) for k in index),default=1)
    result=[]; i=0
    while i<len(words):
        found=None
        for size in range(min(max_words,len(words)-i),0,-1):
            phrase=' '.join(words[i:i+size]); row=index.get(norm(phrase))
            if row:
                found={**row,'palavra':phrase}; i+=size; break
        if found is None:
            found={'palavra':words[i],'sinal_disponivel':False,'video_url':None,'status':'pending_dictionary'}; i+=1
        result.append(found)
    return {'texto_original':texto,'palavras':result,'status':'didactic_preview','notice':'Consulta didática de palavras e expressões cadastradas; não constitui tradução gramatical para Libras.'}
