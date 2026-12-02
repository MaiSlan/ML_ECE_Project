#!/usr/bin/env bash
# Exécute le DAG en entier sans interface, puis affiche l'état de chaque tâche.
#
# Métadonnées dans une base temporaire : le test n'apparaît pas dans l'interface
# et ne gêne pas le planificateur. Les runs MLflow vont dans fer2013_airflow.
# Code de sortie : 0 si le DAG a réussi.
set -uo pipefail

BASE=/tmp/airflow_test.db
export AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="sqlite:///$BASE"
CONF='{"limit_per_class": 50, "sans_baseline_brute": true, "evaluer_test": false}'

rm -f "$BASE"
echo "Préparation d'une base temporaire..."
if ! airflow db migrate > /tmp/migration.log 2>&1; then
    cat /tmp/migration.log
    exit 1
fi

airflow dags test fer2013_pipeline --conf "$CONF"
code=$?

echo
echo "=== État des tâches ==="
python - "$BASE" <<'PYTHON'
import sqlite3
import sys

requete = "SELECT task_id, state, duration FROM task_instance ORDER BY end_date"
for tache, etat, duree in sqlite3.connect(sys.argv[1]).execute(requete):
    print(f"  {tache:<18}{etat or '-':<12}{duree or 0:7.1f} s")
PYTHON
exit "$code"
