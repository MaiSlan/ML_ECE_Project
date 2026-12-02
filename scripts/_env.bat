@echo off
rem ---------------------------------------------------------------------------
rem Prepare l'environnement pour les autres scripts .bat du projet.
rem
rem Utilisation, au debut de chaque script de scripts\ :
rem     @echo off
rem     setlocal
rem     call "%~dp0_env.bat"
rem     if errorlevel 1 goto fin
rem
rem Apres l'appel : dossier courant = racine du projet, .venv active,
rem PYTHONPATH = src\, nombre de threads de calcul limite, et FER2013_DOUBLE_CLIC = 1 si la fenetre a ete ouverte
rem par double-clic (pour ne faire "pause" que dans ce cas).
rem Pas de setlocal global ici : les variables doivent revenir a l'appelant.
rem ---------------------------------------------------------------------------

chcp 65001 >nul

rem L'Explorateur lance : cmd /c ""script.bat" " (la ligne finit par " ").
setlocal EnableExtensions EnableDelayedExpansion
set "FIN_CMD=!cmdcmdline:~-3!"
if !FIN_CMD!==" " (
    endlocal
    set "FER2013_DOUBLE_CLIC=1"
) else (
    endlocal
    set "FER2013_DOUBLE_CLIC=0"
)

cd /d "%~dp0.."
if errorlevel 1 (
    echo [ERREUR] Impossible d'ouvrir le dossier du projet.
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [ERREUR] Environnement .venv introuvable.
    echo          Lancez d'abord setup.bat a la racine du projet.
    exit /b 1
)

rem Activation directe : le activate.bat de certaines versions de Python echoue
rem si le chemin du projet contient des caracteres speciaux (&), et il garde
rem l'ancien chemin si le projet est deplace.
rem Dans les scripts, preferer "python -m outil" a "outil.exe" (meme raison).
set "VIRTUAL_ENV=%CD%\.venv"
set "PATH=%CD%\.venv\Scripts;%PATH%"
python -c "import os,sys; sys.exit(0 if os.path.samefile(sys.prefix, '.venv') else 1)" >nul 2>nul
if errorlevel 1 (
    echo [ERREUR] .venv est inutilisable ^(Python desinstalle ou installation incomplete^).
    echo          Relancez : setup.bat --recreate
    exit /b 1
)

set "PYTHONPATH=%CD%\src"
set "PYTHONUTF8=1"

rem Threads de calcul : min(8, coeurs logiques), sauf si deja choisi. Au-dela,
rem la duree d'une iteration devient tres irreguliere (voir CLAUDE.md).
set "NB_COEURS=%NUMBER_OF_PROCESSORS%"
if not defined NB_COEURS set "NB_COEURS=8"
if %NB_COEURS% GTR 8 set "NB_COEURS=8"
if not defined OMP_NUM_THREADS set "OMP_NUM_THREADS=%NB_COEURS%"
if not defined OPENBLAS_NUM_THREADS set "OPENBLAS_NUM_THREADS=%OMP_NUM_THREADS%"
if not defined MKL_NUM_THREADS set "MKL_NUM_THREADS=%OMP_NUM_THREADS%"
exit /b 0
