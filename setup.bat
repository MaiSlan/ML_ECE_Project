@echo off
rem ---------------------------------------------------------------------------
rem Installation du projet FER2013 (a lancer une premiere fois).
rem
rem     setup.bat                  Python choisi automatiquement
rem     setup.bat 3.11             version imposee
rem     setup.bat 3.11 --recreate  reconstruit .venv
rem
rem Code de sortie :
rem     0  installation reussie (avec un avertissement si le dataset manque)
rem     1  erreur (arguments, Python, .venv, pip, noyau Jupyter, bibliotheques)
rem ---------------------------------------------------------------------------
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "CODE=1"
set "VERSION="
set "RECREER=0"
set "DONNEES_OK=1"

rem L'Explorateur lance : cmd /c ""setup.bat" " (la ligne finit par " ").
set "DOUBLE_CLIC=0"
setlocal EnableDelayedExpansion
set "FIN_CMD=!cmdcmdline:~-3!"
if !FIN_CMD!==" " (
    endlocal
    set "DOUBLE_CLIC=1"
) else (
    endlocal
)

cd /d "%~dp0"
if errorlevel 1 (
    echo [ERREUR] Impossible d'ouvrir le dossier du projet.
    goto fin
)

rem Variables qui pourraient detourner Python vers une autre installation.
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
rem Le nouveau lanceur "py" ne doit pas installer de Python sans le demander.
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
rem Un venv deja active masquerait le Python du systeme.
if defined VIRTUAL_ENV call set "PATH=%%PATH:%VIRTUAL_ENV%\Scripts;=%%"
set "VIRTUAL_ENV="

rem --- Arguments -------------------------------------------------------------
:lire_arguments
if "%~1"=="" goto arguments_lus
if /i "%~1"=="--recreate" (
    set "RECREER=1"
    shift /1
    goto lire_arguments
)
if defined VERSION goto usage
set "VERSION=%~1"
shift /1
goto lire_arguments

:usage
echo [ERREUR] Arguments invalides.
echo Utilisation : setup.bat [version] [--recreate]     exemple : setup.bat 3.11
goto fin

:arguments_lus
if not defined VERSION goto chercher_python
echo("%VERSION%"| findstr /r /c:"^\"[0-9][.][0-9][0-9]*\"" >nul
if errorlevel 1 goto usage
for /f "tokens=1,2 delims=." %%a in ("%VERSION%") do (
    set "MAJEURE=%%a"
    set "MINEURE=%%b"
)
if %MAJEURE% LSS 3 goto trop_ancien
if %MAJEURE% EQU 3 if %MINEURE% LSS 10 goto trop_ancien
if %MAJEURE% GTR 3 goto version_non_testee
if %MINEURE% GTR 13 goto version_non_testee
goto chercher_python

:version_non_testee
echo [ATTENTION] Python %VERSION% n'est pas teste ^(versions supportees : 3.10 a 3.13^).

rem --- Recherche de Python ---------------------------------------------------
:chercher_python
echo.
echo === 1/6 Recherche de Python ===
set "PY_CMD="
set "PY_VER="
if defined VERSION (
    call :essayer "py -%VERSION%"
) else (
    for %%v in (3.12 3.11 3.13 3.10) do if not defined PY_CMD call :essayer "py -%%v"
)
if not defined PY_CMD call :essayer "python"
if not defined PY_CMD goto python_absent
echo Python %PY_VER% selectionne ^(commande : %PY_CMD%^).
if defined VERSION goto environnement
for %%v in (3.10 3.11 3.12 3.13) do if "%PY_VER%"=="%%v" goto environnement
echo [ATTENTION] Python %PY_VER% n'est pas teste ^(versions supportees : 3.10 a 3.13^).

rem --- Environnement virtuel -------------------------------------------------
:environnement
echo.
echo === 2/6 Environnement virtuel .venv ===
if not exist ".venv" goto creer_venv
if "%RECREER%"=="1" goto supprimer_venv

set "VENV_VER="
for /f "delims=" %%v in ('.venv\Scripts\python.exe -c "import sys; print(sys.version_info[0], sys.version_info[1], sep=chr(46))" 2^>nul') do set "VENV_VER=%%v"
if not defined VENV_VER (
    echo [ERREUR] .venv existe mais son Python ne fonctionne pas.
    echo          Relancez avec --recreate pour le reconstruire.
    goto fin
)
if not "%VENV_VER%"=="%PY_VER%" (
    echo [ERREUR] .venv existe deja avec Python %VENV_VER%, version selectionnee : %PY_VER%.
    echo          Pour le garder       : setup.bat %VENV_VER%
    echo          Pour le reconstruire : setup.bat %PY_VER% --recreate
    goto fin
)
echo .venv existe deja avec Python %VENV_VER% : reutilisation.
goto activer_venv

:supprimer_venv
echo Suppression de l'ancien .venv...
rmdir /s /q ".venv"
if exist ".venv" (
    echo [ERREUR] Suppression impossible : fermez Jupyter, VS Code et les terminaux
    echo          qui utilisent .venv, puis relancez.
    goto fin
)

:creer_venv
echo Creation de .venv avec Python %PY_VER%...
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo [ERREUR] La creation de .venv a echoue. Relancez avec --recreate.
    goto fin
)

:activer_venv
call "%~dp0scripts\_env.bat"
if errorlevel 1 goto fin

rem --- Dependances -----------------------------------------------------------
echo.
echo === 3/6 Installation des dependances ===
echo Premier lancement : plusieurs minutes ^(torch est volumineux^).
python -m pip install --upgrade pip
if errorlevel 1 goto erreur_pip
python -m pip install -r requirements-dev.txt
if errorlevel 1 goto erreur_pip

echo.
echo === 4/6 Noyau Jupyter ===
python -m ipykernel install --user --name fer2013 --display-name "Python (FER2013)"
if errorlevel 1 (
    echo [ERREUR] L'enregistrement du noyau Jupyter "fer2013" a echoue.
    goto fin
)

rem --- Controles -------------------------------------------------------------
echo.
echo === 5/6 Verification de l'environnement ===
rem Python renvoie aussi 2 si le script est introuvable : cas exclu d'abord.
if not exist "scripts\check_env.py" (
    echo [ERREUR] scripts\check_env.py est introuvable.
    goto fin
)
python scripts\check_env.py
set "CODE_VERIF=%ERRORLEVEL%"
if "%CODE_VERIF%"=="0" set "CODE=0"
if "%CODE_VERIF%"=="2" (
    set "CODE=0"
    set "DONNEES_OK=0"
)
if "%CODE%"=="1" echo [ERREUR] Verification echouee. Corrigez les points ci-dessus, puis relancez setup.bat.

echo.
echo === 6/6 Docker ^(information, utile seulement pour Airflow^) ===
docker --version 2>nul
if errorlevel 1 (
    echo Docker n'est pas installe : https://www.docker.com/products/docker-desktop/
    goto resume
)
docker info >nul 2>nul
if errorlevel 1 (
    echo Docker est installe mais ne repond pas : demarrez Docker Desktop avant Airflow.
) else (
    echo Docker est demarre.
)

:resume
if not "%CODE%"=="0" goto fin
echo.
echo === Installation terminee ===
echo Commandes suivantes :
call :commande run_preprocess.bat "preparer les donnees (images vers tableaux)"
call :commande run_pca.bat        "analyser la PCA (variance, composantes, reconstructions)"
call :commande run_train.bat      "entrainer les modeles (PCA + regression logistique)"
call :commande run_evaluate.bat   "evaluer le modele final sur le jeu de test (une seule fois)"
call :commande run_pipeline.bat   "enchainer preparation, entrainement et evaluation"
call :commande run_notebook.bat   "ouvrir le notebook dans JupyterLab (--executer : le regenerer et l'executer)"
call :commande run_mlflow.bat     "interface MLflow (http://127.0.0.1:5000)"
call :commande docker_airflow.bat "demarrer Airflow avec Docker"
if "%DONNEES_OK%"=="1" goto fin
echo.
echo ******************************************************************************
echo [ATTENTION] Installation OK mais donnees manquantes : dataset FER2013 absent
echo             ou incomplet ^(details a l'etape 5/6^).
echo             1. Telechargez : https://www.kaggle.com/datasets/msambare/fer2013
echo             2. Placez les dossiers train et test dans data\
echo                ^(ou definissez la variable FER2013_DATA_DIR^).
echo             3. Relancez setup.bat pour verifier.
echo ******************************************************************************
goto fin

rem --- Erreurs ---------------------------------------------------------------
:trop_ancien
echo [ERREUR] Python %VERSION% est trop ancien : il faut Python 3.10 ou plus recent.
echo          Telechargement : https://www.python.org/downloads/
goto fin

:python_absent
if defined VERSION (
    echo [ERREUR] Python %VERSION% n'est pas installe sur cette machine.
) else (
    echo [ERREUR] Aucun Python 3.10 ou plus recent n'a ete trouve.
)
echo          Telechargement : https://www.python.org/downloads/  ^(3.12 conseille^)
echo          Versions installees : py -0p
goto fin

:erreur_pip
echo.
echo [ERREUR] L'installation avec pip a echoue. Causes frequentes :
echo          - pas de connexion internet, proxy ou pare-feu ;
echo          - "No matching distribution" : pas de paquet pour Python %PY_VER%
echo            ou Python 32 bits ^(Python 3.12 64 bits conseille^) ;
echo          - disque plein, ou chemin du projet trop long.
echo          Corrigez puis relancez : setup.bat %PY_VER%
goto fin

:fin
if "%DOUBLE_CLIC%"=="1" pause
exit /b %CODE%

rem --- Sous-programmes -------------------------------------------------------

rem essayer "commande" : definit PY_CMD et PY_VER si la commande lance un
rem Python 3.10 ou plus recent (et de la version demandee, s'il y en a une).
:essayer
set "VER_TROUVEE="
for /f "delims=" %%r in ('%~1 -c "import sys; v=sys.version_info; print(v[0], v[1], sep=chr(46)) if v[1] in range(10, 100) else None" 2^>nul') do set "VER_TROUVEE=%%r"
if not defined VER_TROUVEE exit /b 0
rem L'alias du Microsoft Store affiche un message au lieu de lancer Python.
echo("%VER_TROUVEE%"| findstr /r /c:"^\"3[.][0-9][0-9]*\"" >nul
if errorlevel 1 exit /b 0
if defined VERSION if not "%VER_TROUVEE%"=="%VERSION%" exit /b 0
set "PY_CMD=%~1"
set "PY_VER=%VER_TROUVEE%"
exit /b 0

rem commande script "description" : signale les scripts pas encore livres.
:commande
set "ETAT="
if not exist "scripts\%~1" set "ETAT= [a venir]"
echo   scripts\%~1 : %~2%ETAT%
exit /b 0
