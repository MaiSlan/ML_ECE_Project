@echo off
rem A appeler au debut de chaque script : call "%~dp0_env.bat"
rem Active .venv, va a la racine du projet et fixe PYTHONPATH, les threads de
rem calcul et FER2013_DOUBLE_CLIC (pour ne faire "pause" qu'en double-clic).
rem Pas de setlocal global : les variables doivent revenir a l'appelant.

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

rem Sans activate.bat, qui echoue si le chemin contient des caracteres
rem speciaux ou si le projet est deplace. Meme raison : preferer
rem "python -m outil" a "outil.exe".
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

rem Au-dela de 8 threads, la duree d'une iteration devient tres irreguliere.
set "NB_COEURS=%NUMBER_OF_PROCESSORS%"
if not defined NB_COEURS set "NB_COEURS=8"
if %NB_COEURS% GTR 8 set "NB_COEURS=8"
if not defined OMP_NUM_THREADS set "OMP_NUM_THREADS=%NB_COEURS%"
if not defined OPENBLAS_NUM_THREADS set "OPENBLAS_NUM_THREADS=%OMP_NUM_THREADS%"
if not defined MKL_NUM_THREADS set "MKL_NUM_THREADS=%OMP_NUM_THREADS%"
exit /b 0
