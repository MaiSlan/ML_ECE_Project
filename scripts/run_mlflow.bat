@echo off
rem ---------------------------------------------------------------------------
rem Ouvre l'interface web MLflow sur le suivi du projet (Ctrl+C pour arreter).
rem
rem     run_mlflow.bat               http://127.0.0.1:5000
rem     run_mlflow.bat --port 5001   autre port
rem
rem L'emplacement des runs et des artifacts est defini dans fer2013\suivi.py.
rem Code de sortie : 0 si arret normal, different de 0 sinon (port occupe...).
rem ---------------------------------------------------------------------------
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
