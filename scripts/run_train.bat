@echo off
rem Entraine et compare les modeles (sans sous-commande : tout).
rem     run_train.bat tout --reprendre             reprend apres une interruption
rem     run_train.bat tout --limit-per-class 50    essai rapide
rem     run_train.bat grille --pca 100 --c 0.1 1   une seule etape
rem     run_train.bat --help                       toutes les options
rem Code de sortie : 0 = reussi, 130 = interrompu par Ctrl+C, autre = erreur.
setlocal
set "CODE=1"
call "%~dp0_env.bat"
if errorlevel 1 goto fin

rem Sans sous-commande : "tout".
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
