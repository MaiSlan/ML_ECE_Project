@echo off
rem ---------------------------------------------------------------------------
rem Airflow et MLflow dans Docker, pour executer le DAG fer2013_pipeline.
rem
rem     docker_airflow.bat check            Docker, memoire, disque, ports
rem     docker_airflow.bat build            construit l'image (long la 1re fois)
rem     docker_airflow.bat up               demarre Airflow et MLflow
rem     docker_airflow.bat down             arrete tout (resultats conserves)
rem     docker_airflow.bat status           conteneurs, memoire, lancements du DAG
rem     docker_airflow.bat logs [service]   derniers messages (airflow ou mlflow)
rem     docker_airflow.bat test             execute le DAG d'essai sans interface
rem     docker_airflow.bat trigger [--limit-per-class N] [--evaluer-test]
rem                                         lance le DAG (50 images par classe)
rem     docker_airflow.bat reset            supprime conteneurs et volumes du projet
rem
rem Ports : 8080 (Airflow) et 5000 (MLflow). Pour en changer, creer docker\.env :
rem     FER2013_PORT_AIRFLOW=8081
rem     FER2013_PORT_MLFLOW=5001
rem
rem Les vrais resultats (models\, evaluation\, mlflow.db) ne sont jamais touches.
rem Code de sortie : 0 = reussi, 1 = erreur, 2 = arguments invalides,
rem 3 = Docker indisponible.
rem ---------------------------------------------------------------------------
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "CODE=1"

rem L'Explorateur lance : cmd /c ""docker_airflow.bat" " (la ligne finit par " ").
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

set "IMAGE=fer2013-airflow:3.4.0"
set "COMPOSE=docker compose -f docker\docker-compose.yml"
set "DAG=fer2013_pipeline"
set "MEMOIRE_MIN_MO=3000"
set "DISQUE_MIN_GO=8"

rem Ports : variable d'environnement, sinon docker\.env, sinon valeur par defaut.
if exist "docker\.env" for /f "usebackq eol=# tokens=1,2 delims==" %%a in ("docker\.env") do (
    if "%%a"=="FER2013_PORT_AIRFLOW" if not defined FER2013_PORT_AIRFLOW set "FER2013_PORT_AIRFLOW=%%b"
    if "%%a"=="FER2013_PORT_MLFLOW" if not defined FER2013_PORT_MLFLOW set "FER2013_PORT_MLFLOW=%%b"
)
if not defined FER2013_PORT_AIRFLOW set "FER2013_PORT_AIRFLOW=8080"
if not defined FER2013_PORT_MLFLOW set "FER2013_PORT_MLFLOW=5000"

set "COMMANDE=%~1"
if not defined COMMANDE goto usage
for %%c in (check build up down status logs test trigger reset) do if /i "%COMMANDE%"=="%%c" goto commande_connue
goto usage

:commande_connue
docker info >nul 2>nul
if errorlevel 1 (
    echo [ERREUR] Docker ne repond pas : ouvrez Docker Desktop, attendez la fin du
    echo          demarrage, puis relancez la commande.
    set "CODE=3"
    goto fin
)
goto %COMMANDE%

:usage
echo Utilisation : docker_airflow.bat COMMANDE
echo.
echo   check            Docker, memoire, disque, ports
echo   build            construit l'image ^(long la premiere fois^)
echo   up               demarre Airflow et MLflow, attend qu'ils soient prets
echo   down             arrete tout ^(resultats conserves^)
echo   status           conteneurs, memoire, lancements du DAG
echo   logs [service]   derniers messages ^(airflow ou mlflow^)
echo   test             execute le DAG d'essai sans interface
echo   trigger [--limit-per-class N] [--evaluer-test]
echo                    lance le DAG ^(50 images par classe par defaut^)
echo   reset            supprime les conteneurs et volumes du projet
set "CODE=2"
goto fin

rem --- check -----------------------------------------------------------------
:check
set "CODE=0"
echo [OK] Docker repond.
call :verifier_memoire
call :verifier_disque
call :verifier_port airflow %FER2013_PORT_AIRFLOW% FER2013_PORT_AIRFLOW
if errorlevel 1 set "CODE=1"
call :verifier_port mlflow %FER2013_PORT_MLFLOW% FER2013_PORT_MLFLOW
if errorlevel 1 set "CODE=1"
docker image inspect %IMAGE% >nul 2>nul
if errorlevel 1 (echo [INFO] Image a construire : docker_airflow.bat build) else (echo [OK] Image %IMAGE% presente.)
goto fin

rem --- build -----------------------------------------------------------------
:build
echo === Construction de l'image %IMAGE% ===
%COMPOSE% build
if errorlevel 1 (
    echo [ERREUR] Construction echouee : voir les messages ci-dessus.
    goto fin
)
echo Image construite. Suite : docker_airflow.bat up
set "CODE=0"
goto fin

rem --- up --------------------------------------------------------------------
:up
call :exiger_image
if errorlevel 1 goto fin
call :verifier_port airflow %FER2013_PORT_AIRFLOW% FER2013_PORT_AIRFLOW
if errorlevel 1 goto fin
call :verifier_port mlflow %FER2013_PORT_MLFLOW% FER2013_PORT_MLFLOW
if errorlevel 1 goto fin
echo === Demarrage d'Airflow et de MLflow ^(une a trois minutes^) ===
%COMPOSE% up -d --no-build --wait --wait-timeout 420
if errorlevel 1 (
    echo [ERREUR] Un service n'a pas demarre : docker_airflow.bat logs
    goto fin
)
echo.
echo Airflow : http://localhost:%FER2013_PORT_AIRFLOW%   identifiant admin, mot de passe admin
echo MLflow  : http://localhost:%FER2013_PORT_MLFLOW%   experience fer2013_airflow
echo Lancer le DAG : docker_airflow.bat trigger
set "CODE=0"
goto fin

rem --- down ------------------------------------------------------------------
:down
%COMPOSE% down
if errorlevel 1 goto fin
echo Conteneurs arretes. Les resultats restent dans les volumes Docker.
set "CODE=0"
goto fin

rem --- status ----------------------------------------------------------------
:status
%COMPOSE% ps
if errorlevel 1 goto fin
set "CODE=0"
call :est_demarre airflow
if errorlevel 1 goto fin
echo.
%COMPOSE% stats --no-stream
echo.
echo === Lancements du DAG ===
%COMPOSE% exec -T airflow airflow dags list-runs %DAG%
if errorlevel 1 set "CODE=1"
goto fin

rem --- logs ------------------------------------------------------------------
:logs
if not "%~2"=="" if /i not "%~2"=="airflow" if /i not "%~2"=="mlflow" goto usage
%COMPOSE% logs --tail 200 %~2
if not errorlevel 1 set "CODE=0"
goto fin

rem --- test ------------------------------------------------------------------
rem Dans le conteneur airflow s'il tourne deja, sinon dans un conteneur
rem temporaire : jamais deux Airflow en memoire en meme temps.
:test
call :exiger_image
if errorlevel 1 goto fin
set "MODE=exec -T airflow"
call :est_demarre airflow
if not errorlevel 1 goto lancer_test
set "MODE=run --rm -T airflow"
call :verifier_port mlflow %FER2013_PORT_MLFLOW% FER2013_PORT_MLFLOW
if errorlevel 1 goto fin
:lancer_test
echo === Test du DAG %DAG% : 50 images par classe, sans evaluation ===
%COMPOSE% %MODE% bash /opt/fer2013/docker/tester_dag.sh
if errorlevel 1 (
    echo [ERREUR] Le DAG a echoue : voir les messages ci-dessus.
    goto fin
)
echo.
echo [OK] Le DAG fonctionne de bout en bout. La tache evaluer_test est ignoree
echo      ^(skipped^) par defaut : le jeu de test n'a pas ete evalue.
echo MLflow reste ouvert : http://localhost:%FER2013_PORT_MLFLOW%  ^(arret : docker_airflow.bat down^)
set "CODE=0"
goto fin

rem --- trigger ---------------------------------------------------------------
:trigger
set "LIMITE=50"
set "EVALUER=false"
:lire_options
shift /1
if "%~1"=="" goto options_lues
if /i "%~1"=="--evaluer-test" (
    set "EVALUER=true"
    goto lire_options
)
if /i not "%~1"=="--limit-per-class" goto usage
set "LIMITE=%~2"
shift /1
goto lire_options
:options_lues
echo("%LIMITE%"| findstr /r /c:"^\"[1-9][0-9]*\"" >nul
if errorlevel 1 goto usage
call :est_demarre airflow
if errorlevel 1 (
    echo [ERREUR] Airflow n'est pas demarre : docker_airflow.bat up
    goto fin
)
%COMPOSE% exec -T airflow airflow dags trigger %DAG% --conf "{\"limit_per_class\": %LIMITE%, \"evaluer_test\": %EVALUER%}"
if errorlevel 1 (
    echo [ERREUR] Lancement refuse : voir le message ci-dessus.
    goto fin
)
echo DAG lance : %LIMITE% images par classe, evaluer_test = %EVALUER%.
echo Suivi : http://localhost:%FER2013_PORT_AIRFLOW%/dags/%DAG%  ou  docker_airflow.bat status
set "CODE=0"
goto fin

rem --- reset -----------------------------------------------------------------
:reset
echo Cette commande supprime les conteneurs et les volumes fer2013_airflow :
echo historique Airflow, runs MLflow et modeles produits par le DAG.
echo Les vrais resultats du projet et l'image Docker sont conserves.
set "REPONSE="
set /p "REPONSE=Tapez OUI pour confirmer : "
if /i not "%REPONSE%"=="OUI" (
    echo Annule : rien n'a ete supprime.
    goto fin
)
%COMPOSE% down --volumes
if errorlevel 1 goto fin
echo Conteneurs et volumes du projet supprimes.
set "CODE=0"
goto fin

:fin
if "%DOUBLE_CLIC%"=="1" pause
exit /b %CODE%

rem --- Sous-programmes -------------------------------------------------------

rem est_demarre service : code 0 si le conteneur du service tourne.
:est_demarre
for /f %%i in ('%COMPOSE% ps -q --status running %1 2^>nul') do exit /b 0
exit /b 1

:exiger_image
docker image inspect %IMAGE% >nul 2>nul
if not errorlevel 1 exit /b 0
echo [ERREUR] Image absente : lancez d'abord docker_airflow.bat build
exit /b 1

rem verifier_port service port variable : un port deja pris par notre propre
rem conteneur est accepte.
:verifier_port
call :est_demarre %1
if not errorlevel 1 (
    echo [OK] Port %2 utilise par le conteneur %1 du projet.
    exit /b 0
)
powershell -NoProfile -Command "if (Get-NetTCPConnection -State Listen -LocalPort %2 -ErrorAction SilentlyContinue) { exit 1 } else { exit 0 }"
if not errorlevel 1 (
    echo [OK] Port %2 libre ^(%1^).
    exit /b 0
)
echo [ERREUR] Port %2 deja utilise par un autre programme ^(%1^).
if "%1"=="mlflow" echo          C'est peut-etre scripts\run_mlflow.bat : arretez-le par Ctrl+C.
echo          Sinon, choisissez un autre port dans docker\.env, par exemple :
set /a AUTRE=%2+1
echo          %3=%AUTRE%
exit /b 1

:verifier_memoire
set "MEMOIRE=0"
for /f %%m in ('docker info --format "{{.MemTotal}}"') do for /f %%n in ('powershell -NoProfile -Command "[int](%%m / 1MB)"') do set "MEMOIRE=%%n"
if %MEMOIRE% GEQ %MEMOIRE_MIN_MO% (
    echo [OK] Memoire vue par Docker : %MEMOIRE% Mo.
) else (
    echo [ATTENTION] Memoire vue par Docker : %MEMOIRE% Mo, %MEMOIRE_MIN_MO% conseilles.
)
exit /b 0

:verifier_disque
set "DISQUE=0"
for /f %%d in ('powershell -NoProfile -Command "[int][math]::Floor((Get-PSDrive $env:SystemDrive[0]).Free / 1GB)"') do set "DISQUE=%%d"
if %DISQUE% GEQ %DISQUE_MIN_GO% (
    echo [OK] Espace disque libre : %DISQUE% Go.
) else (
    echo [ATTENTION] Espace disque libre : %DISQUE% Go, %DISQUE_MIN_GO% conseilles.
)
exit /b 0
