"""Contrôle de santé du conteneur airflow, composant par composant.

L'interface peut répondre alors que le planificateur est arrêté.
"""

import json
import sys
import urllib.request

URL = "http://localhost:8080/api/v2/monitor/health"
COMPOSANTS = ("metadatabase", "scheduler", "dag_processor")

try:
    with urllib.request.urlopen(URL, timeout=10) as reponse:
        sante = json.load(reponse)
except (OSError, ValueError) as erreur:
    sys.exit(f"Airflow ne répond pas : {erreur}")
etats = {nom: (sante.get(nom) or {}).get("status") for nom in COMPOSANTS}
print(etats)
sys.exit(0 if all(etat == "healthy" for etat in etats.values()) else 1)
