@echo off
rem ---------------------------------------------------------------------------
rem Evalue le modele final sur le jeu de test (resultats : evaluation\test\).
rem
rem     run_evaluate.bat                        evaluation finale, une seule fois
rem     run_evaluate.bat --reevaluer            refait l'evaluation du meme modele
rem     run_evaluate.bat --limit-per-class 50   essai rapide (evaluation\smoke\)
rem
rem Le jeu de test ne doit jamais servir a regler le modele.
rem Code de sortie : 0 = reussi, 3 = modele deja evalue, autre = erreur.
rem ---------------------------------------------------------------------------
setlocal
set "CODE=1"
call "%~dp0_env.bat"
if errorlevel 1 goto fin

echo === Evaluation finale sur le jeu de test ===
python -m fer2013.evaluate %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" echo [ERREUR] Evaluation non realisee ^(code %CODE%^).

:fin
if "%FER2013_DOUBLE_CLIC%"=="1" pause
exit /b %CODE%
