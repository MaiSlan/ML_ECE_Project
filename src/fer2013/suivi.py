"""Suivi MLflow : emplacement du suivi, expériences, runs et interface web.

Par défaut, les runs vont dans la base SQLite ``mlflow.db`` à la racine du
projet et les artifacts dans ``mlartifacts``. La variable d'environnement
MLFLOW_TRACKING_URI permet d'utiliser un autre suivi (serveur, Docker...).
Avec un serveur (http://...), c'est lui qui range et sert les artifacts.

FER2013_EXPERIMENT et FER2013_EXPERIMENT_SMOKE remplacent les noms des deux
expériences (vrais runs, essais réduits) ; le DAG Airflow s'en sert pour isoler
ses runs.

L'emplacement des artifacts est fixé explicitement à la création de chaque
expérience : sinon MLflow les met dans ``./mlruns``, relatif au dossier
courant. MLflow enregistre ce chemin en absolu dans la base : si le projet est
déplacé, les anciens artifacts ne sont plus retrouvés.

Chaque run porte les tags ``phase`` (grille, desequilibre, extension, final)
et ``lot`` (date et heure du lancement), pour distinguer deux lancements.

Usage : python -m fer2013.suivi [--port N]   (lance l'interface web)
"""

import argparse
import os
import socket
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime

import mlflow
from mlflow.entities import Run

from fer2013 import config

EXPERIENCE = os.environ.get("FER2013_EXPERIMENT") or "fer2013_pca_logreg"
EXPERIENCE_SMOKE = os.environ.get("FER2013_EXPERIMENT_SMOKE") or "fer2013_smoke"
HOTE = "127.0.0.1"


def uri_suivi() -> str:
    """URI du suivi : MLFLOW_TRACKING_URI, sinon la base SQLite du projet."""
    defaut = f"sqlite:///{(config.RUN_DIR / 'mlflow.db').as_posix()}"
    return os.environ.get("MLFLOW_TRACKING_URI") or defaut


def _est_serveur(uri: str) -> bool:
    """Indique si le suivi passe par un serveur HTTP."""
    return uri.startswith(("http://", "https://"))


def nom_experience(limit_per_class: int | None) -> str:
    """Expérience des vrais runs, ou celle des essais réduits."""
    return EXPERIENCE if limit_per_class is None else EXPERIENCE_SMOKE


def configurer(limit_per_class: int | None) -> str:
    """Prépare MLflow, crée l'expérience si besoin et renvoie son identifiant."""
    uri = uri_suivi()
    mlflow.set_tracking_uri(uri)
    nom = nom_experience(limit_per_class)
    if mlflow.get_experiment_by_name(nom) is None:
        # Avec un serveur, c'est lui qui choisit où ranger les artifacts.
        emplacement = None
        if not _est_serveur(uri):
            emplacement = (config.MLARTIFACTS_DIR / nom).as_uri()
        mlflow.create_experiment(nom, artifact_location=emplacement)
    return mlflow.set_experiment(nom).experiment_id


def nouveau_lot() -> str:
    """Identifiant d'un lancement : date et heure locales."""
    return datetime.now().isoformat(timespec="seconds")


def phase_run(run: Run) -> str | None:
    """Phase d'un run ; les plus anciens n'ont que le tag ``stage``."""
    return run.data.tags.get("phase") or run.data.tags.get("stage")


@contextmanager
def suivre_run(
    nom: str, phase: str, lot: str, limit_per_class: int | None
) -> Iterator[Run]:
    """Ouvre un run et le termine toujours : FINISHED, FAILED ou KILLED (Ctrl+C)."""
    tags = {
        "phase": phase,
        "lot": lot,
        "smoke": str(limit_per_class is not None).lower(),
    }
    run = mlflow.start_run(run_name=nom, tags=tags)
    statut = "FAILED"
    try:
        yield run
        statut = "FINISHED"
    except KeyboardInterrupt:
        statut = "KILLED"
        raise
    finally:
        mlflow.end_run(statut)


def runs_termines(id_experience: str) -> list[Run]:
    """Tous les runs FINISHED d'une expérience, du plus récent au plus ancien."""
    return mlflow.search_runs(
        [id_experience],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        output_format="list",
    )


# --- Interface web -----------------------------------------------------------


def port_libre(port: int) -> bool:
    """Indique si l'on peut écouter sur ce port en local."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as prise:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows
            prise.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            prise.bind((HOTE, port))
        except OSError:
            return False
    return True


def lancer_interface(port: int) -> int:
    """Lance ``mlflow ui`` sur le suivi du projet, jusqu'à Ctrl+C."""
    uri = uri_suivi()
    if _est_serveur(uri):
        raise ValueError(f"MLFLOW_TRACKING_URI désigne déjà un serveur : ouvrez {uri}")
    if not 1 <= port <= 65535:
        raise ValueError(f"Port invalide : {port}")
    if not port_libre(port):
        raise ValueError(
            f"Le port {port} est déjà utilisé. MLflow est peut-être déjà ouvert "
            f"(http://{HOTE}:{port}) ; sinon relancez avec --port {port + 1}."
        )
    # Un seul processus de service : suffisant en local, et économe en mémoire.
    commande = [sys.executable, "-m", "mlflow", "ui"]
    commande += ["--backend-store-uri", uri]
    commande += ["--default-artifact-root", config.MLARTIFACTS_DIR.as_uri()]
    commande += ["--host", HOTE, "--port", str(port), "--workers", "1"]
    print(f"Interface MLflow : http://{HOTE}:{port}  (Ctrl+C pour arrêter)", flush=True)
    serveur = subprocess.Popen(commande)
    try:
        return serveur.wait()
    except KeyboardInterrupt:  # Ctrl+C est aussi reçu par le serveur
        try:
            serveur.wait(timeout=15)
        except subprocess.TimeoutExpired:
            serveur.terminate()
        return 0


def main() -> int:
    """Point d'entrée : lance l'interface web."""
    parser = argparse.ArgumentParser(
        prog="python -m fer2013.suivi",
        description="Lance l'interface MLflow sur le suivi du projet.",
    )
    parser.add_argument("--port", type=int, default=5000, help="port (défaut : 5000)")
    args = parser.parse_args()
    try:
        return lancer_interface(args.port)
    except (OSError, ValueError) as erreur:
        print(f"[ERREUR] {erreur}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
