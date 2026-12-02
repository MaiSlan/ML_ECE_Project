@echo off
rem ---------------------------------------------------------------------------
rem Ouvre ou execute le notebook du projet (notebooks\FER2013_ML.ipynb).
rem
rem     run_notebook.bat                     ouvre le notebook dans JupyterLab
rem     run_notebook.bat --executer          le regenere (avec analyses.md) et
rem                                          l'execute, sorties comprises
rem     run_notebook.bat --smoke             essai reduit, ouvert dans JupyterLab
rem     run_notebook.bat --smoke --executer  essai reduit, execute sans interface
rem
rem --executer remplace le notebook seulement si tout s'est execute sans erreur.
rem --smoke travaille sur une copie, avec 50 images par classe, dans le dossier
rem %TEMP%\fer2013_notebook_essai, vide a chaque lancement. Les vrais resultats
rem et le vrai notebook ne sont pas touches.
rem Code de sortie : 0 = reussi, 2 = arguments invalides, autre = erreur.
rem ---------------------------------------------------------------------------
setlocal EnableExtensions DisableDelayedExpansion
set "CODE=1"
call "%~dp0_env.bat"
if errorlevel 1 goto fin

set "SMOKE=0"
set "EXECUTER=0"
:lire_arguments
if "%~1"=="" goto arguments_lus
if /i "%~1"=="--smoke" (
    set "SMOKE=1"
    shift /1
    goto lire_arguments
)
if /i "%~1"=="--executer" (
    set "EXECUTER=1"
    shift /1
    goto lire_arguments
)
echo [ERREUR] Argument inconnu : %1
echo Utilisation : run_notebook.bat [--smoke] [--executer]
set "CODE=2"
goto fin

:arguments_lus
set "FER2013_RACINE=%CD%"
set "FER2013_MODE_RAPIDE="
set "MLFLOW_DISABLE_AGENT_HINT=1"
set "NOTEBOOK=notebooks\FER2013_ML.ipynb"
if "%SMOKE%"=="1" goto preparer_essai
if "%EXECUTER%"=="1" goto executer_reel
if exist "%NOTEBOOK%" goto ouvrir
python scripts\build_notebook.py
if errorlevel 1 goto fin
goto ouvrir

rem --- Notebook reel ---------------------------------------------------------
rem Execution sur une copie du meme dossier : en cas d'erreur, l'ancien notebook
rem et ses sorties sont conserves.
:executer_reel
set "COPIE=notebooks\FER2013_ML.execution.ipynb"
python scripts\build_notebook.py --sortie "%COPIE%"
if errorlevel 1 goto fin
call :executer "%COPIE%"
if errorlevel 1 (
    del "%COPIE%" 2>nul
    goto echec
)
move /y "%COPIE%" "%NOTEBOOK%" >nul
if errorlevel 1 (
    echo [ERREUR] Impossible de remplacer %NOTEBOOK% : fermez-le puis relancez.
    del "%COPIE%" 2>nul
    goto fin
)
echo Notebook execute : %NOTEBOOK%
set "CODE=0"
goto fin

rem --- Essai reduit ----------------------------------------------------------
:preparer_essai
if not defined TEMP (
    echo [ERREUR] La variable TEMP n'est pas definie.
    goto fin
)
set "ESSAI=%TEMP%\fer2013_notebook_essai"
if exist "%ESSAI%" rmdir /s /q "%ESSAI%"
if exist "%ESSAI%" (
    echo [ERREUR] Impossible de vider %ESSAI%
    echo          Fermez les notebooks d'essai encore ouverts, puis relancez.
    goto fin
)
mkdir "%ESSAI%"
if errorlevel 1 goto fin
set "FER2013_MODE_RAPIDE=1"
set "FER2013_ESSAI_DIR=%ESSAI%"
set "FER2013_PROCESSED_DIR=%ESSAI%\processed"
set "FER2013_MODELS_DIR=%ESSAI%\models"
set "FER2013_EVALUATION_DIR=%ESSAI%\evaluation"
set "FER2013_MLARTIFACTS_DIR=%ESSAI%\mlartifacts"
set "MLFLOW_TRACKING_URI=sqlite:///%ESSAI:\=/%/mlflow.db"

rem Rien n'est lance si un seul emplacement est hors du dossier d'essai.
python -c "import os; from pathlib import Path; from fer2013 import config as c, suivi; e = Path(os.environ['FER2013_ESSAI_DIR']).resolve(); p = [c.PROCESSED_DIR, c.MODELS_DIR, c.EVALUATION_DIR, c.MLARTIFACTS_DIR, Path(suivi.uri_suivi().removeprefix('sqlite:///'))]; assert all(x.resolve().is_relative_to(e) for x in p), p"
if errorlevel 1 (
    echo [ERREUR] Essai mal isole : rien n'a ete lance.
    goto fin
)
echo Dossier d'essai isole : %ESSAI%

echo.
echo === Essai reduit : preparation et entrainement ===
python -m fer2013.preprocessing --limit-per-class 50
if errorlevel 1 goto echec
python -m fer2013.train tout --limit-per-class 50
if errorlevel 1 goto echec
set "NOTEBOOK=%ESSAI%\FER2013_ML.ipynb"
python scripts\build_notebook.py --sortie "%NOTEBOOK%"
if errorlevel 1 goto fin
if "%EXECUTER%"=="0" goto ouvrir
call :executer "%NOTEBOOK%"
if errorlevel 1 goto echec
echo Notebook d'essai execute : %NOTEBOOK%
set "CODE=0"
goto fin

rem --- JupyterLab ------------------------------------------------------------
:ouvrir
echo === JupyterLab : %NOTEBOOK% ^(Ctrl+C pour arreter^) ===
python -m jupyterlab "%NOTEBOOK%"
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" echo [ERREUR] JupyterLab s'est arrete ^(code %CODE%^).
goto fin

:echec
echo [ERREUR] Le notebook n'a pas ete execute : voir le message ci-dessus.

:fin
if "%FER2013_DOUBLE_CLIC%"=="1" pause
exit /b %CODE%

rem --- Sous-programme --------------------------------------------------------

rem executer "notebook" : execute toutes les cellules et garde les sorties.
:executer
echo.
echo === Execution du notebook ^(quelques minutes, sans affichage^) ===
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.record_timing=False "%~1"
exit /b %ERRORLEVEL%
