@echo off
rem ---------------------------------------------------------------------------
rem Prepare les donnees : images de data\ vers tableaux dans data\processed\.
rem
rem     run_preprocess.bat                        jeu complet (cache reutilise)
rem     run_preprocess.bat --force                reconstruit le cache
rem     run_preprocess.bat --limit-per-class 50   essai rapide, cache separe
rem
rem Code de sortie : 0 si les donnees sont pretes, different de 0 sinon.
rem ---------------------------------------------------------------------------
setlocal
set "CODE=1"
call "%~dp0_env.bat"
if errorlevel 1 goto fin

echo === Preparation des donnees FER2013 ===
python -m fer2013.preprocessing %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" echo [ERREUR] La preparation des donnees a echoue ^(code %CODE%^).

:fin
if "%FER2013_DOUBLE_CLIC%"=="1" pause
exit /b %CODE%
