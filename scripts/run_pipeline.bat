@echo off
rem ---------------------------------------------------------------------------
rem Enchaine toutes les etapes : preparation, entrainement, evaluation.
rem Equivalent local du DAG Airflow. S'arrete a la premiere erreur.
rem
rem     run_pipeline.bat                        pipeline complet
rem     run_pipeline.bat --reprendre            garde les entrainements termines
rem     run_pipeline.bat --sans-baseline-brute  sans les modeles sans PCA
rem     run_pipeline.bat --limit-per-class 50   essai rapide (dossiers smoke)
rem
rem Attention : un nouveau modele final est evalue sur le jeu de test. Pour
rem evaluer un modele deja entraine, utilisez run_evaluate.bat.
rem Code de sortie : celui de l'etape en echec, 0 si tout a reussi,
rem 2 = arguments invalides, 3 = modele final deja evalue.
rem ---------------------------------------------------------------------------
setlocal EnableExtensions DisableDelayedExpansion
set "CODE=1"
call "%~dp0_env.bat"
if errorlevel 1 goto fin

set "LIMITE="
set "OPTIONS="
:lire_arguments
if "%~1"=="" goto arguments_lus
if /i "%~1"=="--limit-per-class" goto lire_limite
if /i "%~1"=="--reprendre" goto lire_option
if /i "%~1"=="--sans-baseline-brute" goto lire_option
goto usage

:lire_limite
if "%~2"=="" goto usage
set "LIMITE=--limit-per-class %~2"
shift /1
shift /1
goto lire_arguments

:lire_option
set "OPTIONS=%OPTIONS% %~1"
shift /1
goto lire_arguments

:usage
echo [ERREUR] Arguments invalides.
echo Utilisation : run_pipeline.bat [--limit-per-class N] [--reprendre] [--sans-baseline-brute]
set "CODE=2"
goto fin

:arguments_lus
echo [INFO] Threads de calcul : OMP_NUM_THREADS=%OMP_NUM_THREADS%
set "DEBUT="
for /f %%t in ('python -c "import time; print(int(time.time()))"') do set "DEBUT=%%t"

echo.
echo === Etape 1/3 : preparation des donnees ===
set "ETAPE=preparation des donnees"
python -m fer2013.preprocessing %LIMITE%
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" goto bilan

echo.
echo === Etape 2/3 : entrainement et selection ===
set "ETAPE=entrainement"
python -m fer2013.train tout %LIMITE% %OPTIONS%
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" goto bilan

echo.
echo === Etape 3/3 : evaluation finale sur le jeu de test ===
set "ETAPE=evaluation"
python -m fer2013.evaluate %LIMITE%
set "CODE=%ERRORLEVEL%"

:bilan
echo.
if "%CODE%"=="0" (
    echo === Pipeline termine ===
) else (
    echo [ERREUR] Pipeline arrete a l'etape : %ETAPE% ^(code %CODE%^).
)
if defined DEBUT python -c "import sys, time; d = int(time.time()) - int(sys.argv[1]); print(f'Duree totale : {d // 60} min {d %% 60:02d} s')" %DEBUT%

:fin
if "%FER2013_DOUBLE_CLIC%"=="1" pause
exit /b %CODE%
