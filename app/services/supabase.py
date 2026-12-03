import httpx
from fastapi import HTTPException
from app.config import SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY

async def supabase_request(method, path, token=None, params=None, json=None, prefer=None):
    if not SUPABASE_URL or not SUPABASE_PUBLISHABLE_KEY or 'COLE_' in SUPABASE_PUBLISHABLE_KEY:
        raise HTTPException(503, 'Configure SUPABASE_URL e SUPABASE_PUBLISHABLE_KEY no arquivo .env da raiz.')
    headers = {'apikey': SUPABASE_PUBLISHABLE_KEY, 'Content-Type': 'application/json'}
    if token:
        headers['Authorization'] = 'Bearer ' + token
    if prefer:
        headers['Prefer'] = prefer
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(20, connect=10)) as client:
            response = await client.request(method, SUPABASE_URL + '/' + path.lstrip('/'), params=params, json=json, headers=headers)
    except httpx.TimeoutException as exc:
        raise HTTPException(504, 'O Supabase demorou para responder.') from exc
    except httpx.RequestError as exc:
        raise HTTPException(503, 'Falha de conexão com o Supabase.') from exc
    if response.status_code >= 400:
        try:
            data = response.json()
            msg = data.get('message') or data.get('msg') or data.get('error_description') or data.get('error') or 'Falha no Supabase.'
        except (ValueError, AttributeError):
            msg = 'Falha no Supabase.'
        raise HTTPException(response.status_code, str(msg))
    return response.json() if response.content else None
