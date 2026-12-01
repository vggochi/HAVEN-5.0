@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0backend"
if not exist "venv\Scripts\python.exe" (
  echo Execute INSTALAR.bat primeiro.
  pause
  exit /b 1
)
set "PY=venv\Scripts\python.exe"
echo HAVEN - Ativacao da IA de sinais isolados
echo 1 - Treinar com os videos que ja estao na pasta datasets\minds-libras
echo 2 - Baixar amostra balanceada MINDS-Libras e treinar (40 videos, varios GB)
echo 3 - Sair sem alterar nada
choice /C 123 /N /M "Escolha: "
if errorlevel 3 exit /b 0
if errorlevel 2 goto download
goto train
:download
"%PY%" scripts\download_minds.py
if errorlevel 1 goto fail
:train
"%PY%" -m pip install -r requirements-ml.txt
if errorlevel 1 goto fail
"%PY%" scripts\extract_minds_features.py
if errorlevel 1 goto fail
"%PY%" scripts\train_words.py
if errorlevel 1 goto fail
echo.
echo Modelo words.joblib gerado. Consulte a avaliacao do treinamento acima.
echo Abra o HAVEN e ative a camera em Sinais isolados. O modelo e carregado automaticamente.
pause
exit /b 0
:fail
echo.
echo Nao foi possivel concluir. Leia a mensagem anterior. Os videos ja baixados permanecem salvos.
pause
exit /b 1
