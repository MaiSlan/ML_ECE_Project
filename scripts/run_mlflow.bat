@echo off
rem Ouvre l'interface MLflow : http://127.0.0.1:5000 (Ctrl+C pour arreter).
rem     run_mlflow.bat --port 5001   autre port
setlocal
set "CODE=1"
call "%~dp0_env.bat"
if errorlevel 1 goto fin

echo === Interface MLflow ===
python -m fer2013.suivi %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" echo [ERREUR] L'interface MLflow s'est arretee ^(code %CODE%^).

:fin
if "%FER2013_DOUBLE_CLIC%"=="1" pause
exit /b %CODE%
