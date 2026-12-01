@echo off
chcp 65001 >nul
cd /d "%~dp0backend"
if not exist "venv\Scripts\python.exe" (
    echo Execute INSTALAR.bat primeiro.
    pause
    exit /b 1
)
"venv\Scripts\python.exe" scripts\train_letters.py
if errorlevel 1 echo Treinamento interrompido. Confira os dados.
pause
