@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if not exist ".env" copy ".env.example" ".env" >nul
if not exist "venv\Scripts\python.exe" (
    py -3.13 -m venv venv
    if errorlevel 1 python -m venv venv
    if errorlevel 1 goto :fail
)
"venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :fail
"venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :fail
echo.
"venv\Scripts\python.exe" scripts\install_browser_assets.py
if errorlevel 1 goto :fail
echo Dependencias da API instaladas.
echo Copie o backend\.env antigo do Haven-main para a raiz do HAVEN, se desejar utilizar sua conta Supabase.
echo Configure FRONTEND_URL=http://127.0.0.1:8000 e confira as Redirect URLs no painel Supabase.
echo Em seguida abra INICIAR.bat.
pause
exit /b 0
:fail
echo Erro de instalacao. Confira o Python 3.13 e a conexao.
pause
exit /b 1
