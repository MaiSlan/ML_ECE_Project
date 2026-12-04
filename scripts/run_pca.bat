@echo off
rem Analyse la PCA (resultats dans evaluation\pca\).
rem     run_pca.bat --limit-per-class 50   essai rapide (evaluation\smoke\pca\)
setlocal
set "CODE=1"
call "%~dp0_env.bat"
if errorlevel 1 goto fin

echo === Analyse de la PCA ===
python -m fer2013.pca_analyse %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" echo [ERREUR] L'analyse de la PCA a echoue ^(code %CODE%^).

:fin
if "%FER2013_DOUBLE_CLIC%"=="1" pause
exit /b %CODE%
