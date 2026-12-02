"""DAG Airflow du projet FER2013 : des images au modèle final évalué.

Chaque tâche lance la même commande que les scripts .bat du projet
(``python -m fer2013.<module>``) : le DAG choisit l'ordre et les options, toute
la logique reste dans ``src/fer2013``. Les tâches échangent leurs résultats par
les fichiers du dossier d'exécution et par MLflow, pas par XCom.

Par défaut, le DAG travaille sur 50 images par classe et n'ouvre pas le jeu de
test à l'étape d'évaluation. Ses sorties vont dans un dossier isolé
(FER2013_RUN_DIR) et dans l'expérience MLflow ``fer2013_airflow`` : les vrais
résultats de l'équipe ne sont jamais modifiés.

Lancement : docker_airflow.bat (racine du projet), ou l'interface d'Airflow.
"""

# Rien de lourd n'est importé ici : Airflow relit ce fichier en permanence.
import json
import logging
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.sdk import Param, dag, get_current_context, task
from airflow.sdk.exceptions import (
    AirflowException,
    AirflowFailException,
    AirflowSkipException,
)

RACINE = Path(__file__).resolve().parents[1]
EXPERIENCE_ISOLEE = "fer2013_airflow"
CODE_DEJA_EVALUE = 3  # code de sortie de fer2013.evaluate
journal = logging.getLogger(__name__)


# --- Outils communs ----------------------------------------------------------


def environnement() -> dict[str, str]:
    """Variables des commandes : sorties et expérience MLflow isolées par défaut.

    docker-compose.yml fixe déjà ces valeurs ; elles ne servent qu'à protéger
    les vrais résultats si le DAG est lancé autrement.
    """
    isolement = {
        "FER2013_RUN_DIR": str(RACINE / "airflow_run"),
        "FER2013_EXPERIMENT": EXPERIENCE_ISOLEE,
        "FER2013_EXPERIMENT_SMOKE": EXPERIENCE_ISOLEE,
    }
    fixes = {"PYTHONPATH": str(RACINE / "src"), "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    definies = {nom: valeur for nom, valeur in os.environ.items() if valeur}
    return isolement | definies | fixes


def lire_config():
    """Module fer2013.config, avec les emplacements isolés du DAG."""
    os.environ.update(environnement())
    if str(RACINE / "src") not in sys.path:
        sys.path.insert(0, str(RACINE / "src"))
    from fer2013 import config

    return config


def lancer(*arguments: str) -> int:
    """Lance ``python <arguments>``, recopie sa sortie et renvoie son code."""
    journal.info("Commande : python %s", " ".join(arguments))
    with subprocess.Popen(
        [sys.executable, *arguments],
        cwd=RACINE,
        env=environnement(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as processus:
        try:
            for ligne in processus.stdout:
                journal.info(ligne.rstrip())
        except BaseException:  # durée maximale dépassée ou tâche arrêtée
            processus.kill()
            raise
    return processus.returncode


def executer(*arguments: str) -> None:
    """Lance une commande du pipeline ; un code différent de 0 est un échec."""
    code = lancer(*arguments)
    if code != 0:
        raise AirflowException(
            f"La commande a échoué (code {code}) : voir les lignes ci-dessus."
        )


def option_limite() -> list[str]:
    """Option --limit-per-class, absente pour les données complètes."""
    limite = get_current_context()["params"]["limit_per_class"]
    return [] if limite is None else ["--limit-per-class", str(limite)]


def entrainer(sous_commande: str, *options: str) -> None:
    """Lance une étape d'entraînement de fer2013.train (avec reprise ou non)."""
    if get_current_context()["params"]["reprendre"]:
        options = (*options, "--reprendre")
    executer("-m", "fer2013.train", sous_commande, *option_limite(), *options)


# --- DAG ---------------------------------------------------------------------


@dag(
    dag_id="fer2013_pipeline",
    description="FER2013 : prétraitement, PCA, régression logistique, évaluation",
    doc_md=__doc__,
    schedule=None,  # lancement manuel uniquement
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    tags=["fer2013", "machine-learning", "mlflow"],
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    params={
        "limit_per_class": Param(
            50,
            type=["null", "integer"],
            minimum=10,
            title="Images par classe",
            description="Nombre maximal d'images par classe. Vide = données "
            "complètes (plusieurs heures de calcul possibles).",
        ),
        "sans_baseline_brute": Param(
            True,
            type="boolean",
            title="Sans les modèles sur pixels bruts",
            description="N'entraîne pas les modèles sans PCA, les plus longs.",
        ),
        "evaluer_test": Param(
            False,
            type="boolean",
            title="Évaluer sur le jeu de test",
            description="Mesure finale, une seule fois par modèle. Si désactivé, "
            "la tâche evaluer_test est ignorée.",
        ),
        "reevaluer": Param(
            False,
            type="boolean",
            title="Autoriser une réévaluation",
            description="Refait l'évaluation d'un modèle déjà évalué. A éviter : le "
            "jeu de test ne doit pas servir à régler le modèle.",
        ),
        "reprendre": Param(
            True,
            type="boolean",
            title="Reprendre",
            description="Ignore les configurations déjà entraînées avec les mêmes "
            "paramètres.",
        ),
    },
)
def fer2013_pipeline():
    """Enchaîne toutes les étapes du projet, une tâche à la fois."""

    @task(execution_timeout=timedelta(minutes=15))
    def verifier_donnees() -> None:
        """Vérifie l'isolement des sorties, puis les dossiers et effectifs FER2013.

        Les contrôles des données sont ceux de ``scripts/check_env.py``.
        """
        config = lire_config()
        vrais = [RACINE / nom for nom in ("data", "models", "evaluation", "mlartifacts")]
        sorties = (
            config.PROCESSED_DIR,
            config.MODELS_DIR,
            config.EVALUATION_DIR,
            config.MLARTIFACTS_DIR,
        )
        for sortie in sorties:
            if any(sortie.resolve().is_relative_to(vrai) for vrai in vrais):
                raise AirflowFailException(
                    f"{sortie} contient les vrais résultats de l'équipe : le DAG "
                    "refuse d'y écrire. Vérifiez les variables FER2013_*_DIR."
                )
        journal.info("Sorties isolées dans : %s", config.RUN_DIR)
        code = lancer("scripts/check_env.py")
        if code == 2:
            raise AirflowFailException(
                f"Données FER2013 absentes ou incomplètes dans {config.DATA_DIR} : "
                "il faut train/<classe> et test/<classe> (détail ci-dessus)."
            )
        if code != 0:
            raise AirflowFailException("Environnement Python incomplet : voir ci-dessus.")

    @task(execution_timeout=timedelta(hours=1))
    def preprocessing() -> None:
        """Prépare les images avec PyTorch et découpe train / validation."""
        executer("-m", "fer2013.preprocessing", *option_limite())

    @task(execution_timeout=timedelta(minutes=30))
    def analyse_pca() -> None:
        """Analyse la variance expliquée par la PCA, ajustée sur train."""
        executer("-m", "fer2013.pca_analyse", *option_limite())

    @task(execution_timeout=timedelta(hours=4))
    def grille() -> None:
        """Compare les nombres de composantes et les valeurs de C."""
        entrainer("grille")

    @task(execution_timeout=timedelta(hours=2))
    def desequilibre() -> None:
        """Refait les valeurs de C avec des classes pondérées (balanced)."""
        entrainer("desequilibre", "--pca-grille")

    @task(execution_timeout=timedelta(hours=8))
    def extension() -> None:
        """Essaie plus de composantes, la PCA blanchie et les pixels bruts."""
        brute = get_current_context()["params"]["sans_baseline_brute"]
        entrainer("extension", *(["--sans-baseline-brute"] if brute else []))

    @task(execution_timeout=timedelta(minutes=15))
    def selectionner() -> None:
        """Retient la configuration la plus simple parmi les meilleures."""
        executer("-m", "fer2013.train", "selectionner", *option_limite())

    @task(execution_timeout=timedelta(hours=1))
    def entrainer_final() -> None:
        """Réentraîne la configuration retenue sur train + validation."""
        entrainer("final")

    @task(execution_timeout=timedelta(minutes=30))
    def evaluer_test() -> None:
        """Évalue le modèle final sur le jeu de test, une seule fois.

        Ignorée si ``evaluer_test`` est désactivé ou si le modèle est déjà évalué.
        """
        params = get_current_context()["params"]
        if not params["evaluer_test"]:
            raise AirflowSkipException(
                "Évaluation non demandée (evaluer_test = false) : le jeu de test "
                "n'est pas ouvert."
            )
        experience = environnement()["FER2013_EXPERIMENT_SMOKE"]
        if params["limit_per_class"] is not None and experience != EXPERIENCE_ISOLEE:
            raise AirflowFailException(
                "Évaluation d'un essai réduit refusée hors de l'expérience "
                f"{EXPERIENCE_ISOLEE} (expérience actuelle : {experience})."
            )
        options = ["--reevaluer"] if params["reevaluer"] else []
        code = lancer("-m", "fer2013.evaluate", *option_limite(), *options)
        if code == CODE_DEJA_EVALUE:
            raise AirflowSkipException(
                "Ce modèle final est déjà évalué. Le jeu de test donne une mesure "
                "finale, une seule fois : il ne doit pas servir à régler le modèle."
            )
        if code != 0:
            raise AirflowException(f"L'évaluation a échoué (code {code}).")

    # none_failed : le résumé est écrit même si l'évaluation a été ignorée.
    @task(trigger_rule="none_failed", execution_timeout=timedelta(minutes=10))
    def resume() -> None:
        """Écrit le résumé du lancement (JSON et Markdown), sans score de test."""
        contexte = get_current_context()
        params, run_id = dict(contexte["params"]), contexte["run_id"]
        dag_id = contexte["dag"].dag_id
        etats = contexte["ti"].get_task_states(dag_id=dag_id, run_ids=[run_id])[run_id]
        etats.pop(contexte["ti"].task_id, None)  # cette tâche n'est pas terminée

        config = lire_config()
        modeles = config.dossier_sortie(config.MODELS_DIR, params["limit_per_class"])
        selection = json.loads(
            (modeles / "meilleure_config.json").read_text(encoding="utf-8")
        )
        validation = selection["metriques_validation"]
        contenu = {
            "run_id": run_id,
            "date": datetime.now().astimezone().isoformat(timespec="seconds"),
            "parametres_dag": params,
            "etats_taches": {nom: str(etat) for nom, etat in etats.items()},
            "experience_mlflow": selection["mlflow"]["experience"],
            "configurations_comparees": selection["nb_runs_compares"],
            "configuration_retenue": selection["mlflow"]["run_name"],
            "run_final": selection["mlflow"]["run_final"],
            "validation": {
                nom: validation[nom] for nom in ("val_macro_f1", "val_accuracy")
            },
        }
        dossier = config.RUN_DIR / "resumes" / re.sub(r"[^\w.-]", "_", run_id)
        dossier.mkdir(parents=True, exist_ok=True)
        (dossier / "resume.json").write_text(
            json.dumps(contenu, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        lignes = [f"# Lancement {run_id}", ""]
        for nom, valeur in contenu.items():
            if isinstance(valeur, dict):
                lignes.append(f"- {nom} :")
                lignes += [f"  - {cle} : {v}" for cle, v in valeur.items()]
            else:
                lignes.append(f"- {nom} : {valeur}")
        if params["limit_per_class"] is not None:
            lignes += ["", "Essai réduit : scores non représentatifs."]
        (dossier / "resume.md").write_text("\n".join(lignes) + "\n", encoding="utf-8")
        for ligne in lignes:
            journal.info(ligne)
        journal.info("Résumé écrit dans : %s", dossier)

    (
        verifier_donnees()
        >> preprocessing()
        >> analyse_pca()
        >> grille()
        >> desequilibre()
        >> extension()
        >> selectionner()
        >> entrainer_final()
        >> evaluer_test()
        >> resume()
    )


fer2013_pipeline()
