@echo off
rem ---------------------------------------------------------------------------
rem Entraine et compare les modeles PCA + regression logistique (suivi MLflow).
rem
rem     run_train.bat                      tout : grille, desequilibre, extension,
rem                                        selectionner, final
rem     run_train.bat tout --reprendre     reprend un entrainement interrompu
rem     run_train.bat tout --sans-baseline-brute    sans les modeles sans PCA
rem     run_train.bat extension --reprendre          l'extension seule
rem     run_train.bat grille --pca 100 --c 0.1 1
rem     run_train.bat tout --limit-per-class 50    essai rapide
rem     run_train.bat figure               refait la figure de synthese
rem     run_train.bat --help               aide
rem
rem Sans sous-commande, "tout" est utilise (options acceptees).
rem Code de sortie : 0 = reussi, 130 = interrompu par Ctrl+C, autre = erreur.
rem ---------------------------------------------------------------------------
setlocal
set "CODE=1"
call "%~dp0_env.bat"
if errorlevel 1 goto fin

rem Premier argument absent ou commencant par "--" : sous-commande par defaut.
set "PREMIER=%~1"
set "COMMANDE="
if not defined PREMIER set "COMMANDE=tout"
if defined PREMIER if "%PREMIER:~0,2%"=="--" set "COMMANDE=tout"
if "%PREMIER%"=="--help" set "COMMANDE="

echo === Entrainement FER2013 ===
echo [INFO] Threads de calcul : OMP_NUM_THREADS=%OMP_NUM_THREADS%
echo [INFO] L'entrainement complet peut etre long selon le PC. Ne lancez rien d'autre
echo        de lourd en meme temps et gardez le PC branche et sans mise en veille.
echo        Ctrl+C pour interrompre, puis --reprendre pour continuer.
python -m fer2013.train %COMMANDE% %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" echo [ERREUR] Entrainement non termine ^(code %CODE%^).

:fin
if "%FER2013_DOUBLE_CLIC%"=="1" pause
exit /b %CODE%
