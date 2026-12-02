@echo off
rem ---------------------------------------------------------------------------
rem Analyse la PCA : variance expliquee, composantes, reconstructions.
rem Resultats dans evaluation\pca\.
rem
rem     run_pca.bat                        jeu complet
rem     run_pca.bat --limit-per-class 50   essai rapide (evaluation\smoke\pca\)
rem
rem Code de sortie : 0 si l'analyse a reussi, different de 0 sinon.
rem ---------------------------------------------------------------------------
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
