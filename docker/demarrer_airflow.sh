#!/usr/bin/env bash
# Démarre Airflow en mode standalone (commande du conteneur airflow).
set -euo pipefail

# Identifiants fixes de développement : admin / admin. Sans ce fichier, Airflow
# choisit un mot de passe au hasard et l'écrit seulement dans les logs.
echo '{"admin": "admin"}' > "$AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE"

# exec : Airflow reçoit directement le signal d'arrêt de Docker.
exec airflow standalone
