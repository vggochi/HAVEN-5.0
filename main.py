from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.config import FRONTEND_URL,SUPABASE_URL,SUPABASE_PUBLISHABLE_KEY
from app.routes import auth,profile,preferences,translations,lessons,progress,dashboard,recognition
app=FastAPI(title='HAVEN API',description='Comunicação e acessibilidade em Libras',version='5.0.0')
app.add_middleware(CORSMiddleware,allow_origins=list(set([FRONTEND_URL,'http://localhost:5173','http://127.0.0.1:5173','http://localhost:5500','http://127.0.0.1:5500','http://localhost:8000','http://127.0.0.1:8000'])),allow_credentials=True,allow_methods=['*'],allow_headers=['*'])
@app.get('/api/health')
async def health():
    return {'success':True,'status':'online','service':'HAVEN API','supabase_configured':bool(SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY and 'COLE_' not in SUPABASE_PUBLISHABLE_KEY)}
for module in (auth,profile,preferences,translations,lessons,progress,dashboard,recognition): app.include_router(module.router)
FRONTEND=Path(__file__).resolve().parent / 'frontend'
@app.get('/',include_in_schema=False)
async def home(): return FileResponse(FRONTEND/'HAVEN.html')
@app.get('/models/hand_landmarker.task', include_in_schema=False)
async def hand_detector():
    return FileResponse(FRONTEND.parent / 'models' / 'hand_landmarker.task',
                        media_type='application/octet-stream')


app.mount('/',StaticFiles(directory=FRONTEND,html=True),name='frontend')
