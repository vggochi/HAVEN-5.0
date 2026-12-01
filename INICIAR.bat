@echo off
chcp 65001 >nul
cd /d "%~dp0backend"
if not exist "venv\Scripts\python.exe" (
    echo Execute INSTALAR.bat primeiro.
    pause
    exit /b 1
)
echo HAVEN: http://127.0.0.1:8000
echo Documentacao da API: http://127.0.0.1:8000/docs
echo Mantenha esta janela aberta. Pressione Ctrl+C para parar.
"venv\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8000
pause
