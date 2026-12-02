"""Entraînement : PCA + régression logistique multinomiale, suivi par MLflow.

Sous-commandes :
    grille         compare les nombres de composantes et les valeurs de C
    desequilibre   refait les valeurs de C avec class_weight=balanced
    extension      plus de composantes, PCA blanchie, pixels bruts sans PCA
    selectionner   retient une configuration (macro-F1 de validation)
    final          réentraîne la configuration retenue sur train + val
    tout           les cinq étapes, dans cet ordre
    figure         refait la figure de synthèse (déjà faite par selectionner)

Règle de sélection : parmi les configurations dont le macro-F1 de validation
est à 0,003 au plus du meilleur, on retient la plus simple, c'est-à-dire le
moins de composantes (sans PCA = la plus complexe), puis le plus petit C, puis
class_weight none avant balanced, puis sans blanchiment avant avec.

Une configuration relancée compte une seule fois : seul son run terminé le plus
récent est comparé, les autres restent dans MLflow.

Le jeu de test n'est jamais chargé ici : l'apprentissage se fait sur train et
la comparaison sur la validation.

Usage : python -m fer2013.train <sous-commande> [options]
"""

import argparse
import json
import platform
import sys
import time
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cached_property
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from matplotlib.figure import Figure
from mlflow.entities import Run
from mlflow.exceptions import MlflowException
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from fer2013 import config, suivi
from fer2013.pca_analyse import BLEU, GRIS, creer_pca
from fer2013.preprocessing import VERSION_CACHE, charger_donnees

GRILLE_PCA = (50, 100, 150, 200)
GRILLE_C = (0.01, 0.1, 1.0, 3.0, 10.0)
# Extension de la grille. 0 composante = pixels bruts, sans PCA.
EXTENSION_PCA, EXTENSION_PCA_C = (300, 400, 600), (0.1, 1.0, 10.0)
EXTENSION_BLANCHIE, EXTENSION_BLANCHIE_C = (100, 200, 300), (0.01, 0.1, 1.0)
EXTENSION_BRUTE_C = (0.01, 0.1, 1.0)
NB_C_BALANCED = 3
PHASES_COMPAREES = ("grille", "desequilibre", "extension")
TOLERANCE = 0.003  # écart de macro-F1 jugé négligeable (règle de sélection)
# Mesure préalable de la durée sans PCA : petit échantillon, peu d'itérations.
MESURE_IMAGES, MESURE_ITERATIONS, MESURE_REPETITIONS = 4000, 20, 15
DUREE_LONGUE = 600  # secondes
BRUIT_VALIDATION = 0.01  # ordre de grandeur rappelé sur la figure de synthèse
SANS_PCA = "sans PCA"
# Familles de la figure de synthèse : couleur et marqueur.
FAMILLES = {
    "PCA simple": (BLEU, "o"),
    "PCA blanchie": ("#eb6834", "s"),
    "classes pondérées (balanced)": ("#1baf7a", "^"),
}
SOLVER = "lbfgs"
MAX_ITER = 1000
LABELS = list(config.LABEL_VERS_NOM)
NOMS_FR = list(config.LABEL_VERS_NOM.values())


@dataclass(frozen=True)
class Configuration:
    """Hyperparamètres comparés (0 composante = pixels bruts, sans PCA)."""

    pca_components: int
    C: float
    class_weight: str | None = None
    whiten: bool = False

    @property
    def nom(self) -> str:
        """Nom du run MLflow : pca100_C1_cwnone, pca100_whiten_C1_cwnone, nopca_..."""
        projection = f"pca{self.pca_components}" if self.pca_components else "nopca"
        if self.whiten:
            projection += "_whiten"
        return f"{projection}_C{self.C:g}_cw{self.class_weight or 'none'}"


# --- Modèle ------------------------------------------------------------------


def creer_classifieur(configuration: Configuration) -> LogisticRegression:
    """Régression logistique multinomiale avec régularisation L2 (défaut)."""
    return LogisticRegression(
        C=configuration.C,
        class_weight=configuration.class_weight,
        solver=SOLVER,
        max_iter=MAX_ITER,
        random_state=config.SEED,
    )


def ajuster(
    modele: LogisticRegression | Pipeline, X: np.ndarray, y: np.ndarray
) -> dict[str, float]:
    """Ajuste le modèle ; renvoie durée, itérations et convergence (0 ou 1)."""
    with warnings.catch_warnings(record=True) as alertes:
        warnings.simplefilter("always")
        debut = time.perf_counter()
        modele.fit(X, y)
        duree = time.perf_counter() - debut
    non_convergence = False
    for alerte in alertes:
        if issubclass(alerte.category, ConvergenceWarning):
            non_convergence = True
        else:  # les autres avertissements restent visibles
            warnings.warn_explicit(
                alerte.message, alerte.category, alerte.filename, alerte.lineno
            )
    classifieur = modele[-1] if isinstance(modele, Pipeline) else modele
    return {
        "fit_seconds": duree,
        "training_time": duree,  # même valeur, nom utilisé dans le sujet
        "n_iter": int(classifieur.n_iter_.max()),
        "converged": int(not non_convergence),
    }


def creer_pipeline(configuration: Configuration) -> Pipeline:
    """Modèle complet, des pixels à la classe (sans étape PCA si 0 composante)."""
    etapes = [("logreg", creer_classifieur(configuration))]
    if configuration.pca_components:
        pca = creer_pca(configuration.pca_components)
        etapes.insert(0, ("pca", pca.set_params(whiten=configuration.whiten)))
    return Pipeline(etapes)


@dataclass(frozen=True)
class Projection:
    """Train et val projetés par une même PCA, ajustée sur train."""

    Z_train: np.ndarray
    Z_val: np.ndarray
    variance: np.ndarray  # part de variance expliquée cumulée
    ecarts_types: np.ndarray  # écart-type de chaque composante sur train

    def extraire(self, k: int, whiten: bool) -> tuple[np.ndarray, np.ndarray]:
        """Train et val tels que les donnerait une PCA à k composantes.

        Blanchir (``whiten=True`` de scikit-learn) revient à diviser chaque
        composante par son écart-type : pas besoin d'ajuster une autre PCA.
        """
        Z_train, Z_val = self.Z_train[:, :k], self.Z_val[:, :k]
        if whiten:
            return Z_train / self.ecarts_types[:k], Z_val / self.ecarts_types[:k]
        # Copie contiguë : même disposition en mémoire qu'une PCA à k.
        return np.ascontiguousarray(Z_train), np.ascontiguousarray(Z_val)


def projeter(X_train: np.ndarray, X_val: np.ndarray, k_max: int) -> Projection:
    """Ajuste une seule PCA sur train et projette train et val.

    Les k premières colonnes sont la projection d'une PCA à k composantes.
    """
    limite = min(X_train.shape)
    if k_max > limite:
        raise ValueError(
            f"{k_max} composantes demandées, maximum {limite} avec ces données."
        )
    pca = creer_pca(k_max).fit(X_train)
    cumul = np.cumsum(pca.explained_variance_ratio_.astype(np.float64))
    # Même plancher que scikit-learn, pour ne pas diviser par zéro.
    ecarts_types = np.sqrt(pca.explained_variance_)
    ecarts_types = np.maximum(ecarts_types, np.finfo(ecarts_types.dtype).eps)
    return Projection(pca.transform(X_train), pca.transform(X_val), cumul, ecarts_types)


class Entrees:
    """Données train et val, avec une PCA ajustée une seule fois, si besoin.

    ``prevoir`` doit être appelé avant ``matrices``.
    """

    def __init__(self, limit: int | None) -> None:
        donnees = charger_donnees(limit, inclure_test=False)
        self.X_train, self.y_train = donnees.X_train, donnees.y_train
        self.X_val, self.y_val = donnees.X_val, donnees.y_val
        self.k_max = 0
        self.garder_pixels = True

    def prevoir(self, configurations: Iterable[Configuration]) -> None:
        """Fixe la taille de la PCA et l'utilité des pixels bruts ensuite."""
        valeurs_k = [configuration.pca_components for configuration in configurations]
        self.k_max = max(valeurs_k)
        self.garder_pixels = 0 in valeurs_k

    @cached_property
    def projection(self) -> Projection:
        """PCA à ``k_max`` composantes, calculée à la première utilisation."""
        nb = len(self.X_train)
        print(f"PCA à {self.k_max} composantes sur {nb} images...", flush=True)
        projection = projeter(self.X_train, self.X_val, self.k_max)
        if not self.garder_pixels:  # libère la mémoire
            del self.X_train, self.X_val
        return projection

    def matrices(
        self, configuration: Configuration
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Entrées train et val du classifieur, et part de variance conservée."""
        k = configuration.pca_components
        if not k:  # pixels bruts : toute la variance est conservée
            return self.X_train, self.X_val, 1.0
        T, V = self.projection.extraire(k, configuration.whiten)
        return T, V, float(self.projection.variance[k - 1])


def estimer_duree_brute(X: np.ndarray, y: np.ndarray) -> float:
    """Estime la durée (s) d'un ajustement sans PCA de MAX_ITER itérations.

    Chaque itération parcourt toutes les images : sa durée est mesurée sur un
    échantillon, puis supposée proportionnelle au nombre d'images. La plus
    courte de plusieurs mesures est gardée, les autres étant ralenties par le
    reste du PC : l'estimation vaut donc pour un PC au repos.
    """
    pas = -(-len(X) // MESURE_IMAGES)  # une image sur ``pas`` : toutes les classes
    X_mesure, y_mesure = np.ascontiguousarray(X[::pas]), y[::pas]
    classifieur = creer_classifieur(Configuration(0, 1.0))
    classifieur.set_params(max_iter=MESURE_ITERATIONS)
    mesures = [
        ajuster(classifieur, X_mesure, y_mesure) for _ in range(MESURE_REPETITIONS)
    ]
    mesure = min(m["fit_seconds"] / m["n_iter"] for m in mesures)
    par_iteration = mesure * len(X) / len(X_mesure)
    duree = par_iteration * MAX_ITER
    print(
        f"Sans PCA : environ {duree / 60:.1f} min par ajustement sur un PC au repos "
        f"si les {MAX_ITER} itérations sont nécessaires, à {1000 * par_iteration:.1f} ms "
        f"l'une (mesuré sur {len(X_mesure)} images : {1000 * mesure:.1f} ms).",
        flush=True,
    )
    if duree > DUREE_LONGUE:
        print(
            "[ATTENTION] Plus de 10 min par ajustement : pour passer cette partie, "
            "Ctrl+C puis relancez avec --reprendre --sans-baseline-brute.",
            flush=True,
        )
    return duree


# --- Métriques et artifacts --------------------------------------------------


def metriques_validation(y: np.ndarray, predit: np.ndarray) -> dict[str, float]:
    """Accuracy, moyennes macro, puis F1 et rappel de chaque classe."""
    precision, rappel, f1, _ = precision_recall_fscore_support(
        y, predit, labels=LABELS, zero_division=0
    )
    metriques = {
        "val_accuracy": accuracy_score(y, predit),
        "val_macro_f1": f1.mean(),
        "val_macro_precision": precision.mean(),
        "val_macro_recall": rappel.mean(),
    }
    for classe, label in config.CLASSE_VERS_LABEL.items():
        metriques[f"val_f1_{classe}"] = f1[label]
        metriques[f"val_recall_{classe}"] = rappel[label]
    return {nom: float(valeur) for nom, valeur in metriques.items()}


def metriques_train(y: np.ndarray, predit: np.ndarray) -> dict[str, float]:
    """Accuracy et macro-F1 sur train, pour repérer le surapprentissage."""
    return {
        "train_accuracy": float(accuracy_score(y, predit)),
        "train_macro_f1": float(
            f1_score(y, predit, labels=LABELS, average="macro", zero_division=0)
        ),
    }


def figure_confusion(y: np.ndarray, predit: np.ndarray, titre: str) -> Figure:
    """Matrice de confusion : effectifs, couleur = part de la vraie classe."""
    matrice = confusion_matrix(y, predit, labels=LABELS)
    parts = matrice / np.maximum(matrice.sum(axis=1, keepdims=True), 1)
    figure = Figure(figsize=(7.5, 6.5), layout="constrained")
    axe = figure.subplots()
    image = axe.imshow(parts, cmap="Blues", vmin=0, vmax=1)
    for (i, j), effectif in np.ndenumerate(matrice):
        couleur = "white" if parts[i, j] > 0.5 else "black"
        axe.text(j, i, str(effectif), ha="center", va="center", color=couleur)
    axe.set_xticks(range(len(NOMS_FR)), NOMS_FR, rotation=45, ha="right")
    axe.set_yticks(range(len(NOMS_FR)), NOMS_FR)
    axe.set(xlabel="Classe prédite", ylabel="Vraie classe", title=titre)
    figure.colorbar(image, ax=axe, label="Part de la vraie classe")
    return figure


def enregistrer_artifacts(y: np.ndarray, predit: np.ndarray, nom: str) -> None:
    """Ajoute au run actif la matrice de confusion et le rapport (validation)."""
    figure = figure_confusion(y, predit, f"Validation - {nom}")
    mlflow.log_figure(figure, "matrice_confusion_val.png")
    rapport = classification_report(
        y, predit, labels=LABELS, target_names=NOMS_FR, digits=4, zero_division=0
    )
    mlflow.log_text(rapport, "rapport_classification_val.txt")


# --- Runs MLflow -------------------------------------------------------------


def parametres_run(
    configuration: Configuration, n_train: int, n_val: int, limit: int | None
) -> dict[str, object]:
    """Paramètres enregistrés ; ils identifient aussi un run déjà fait."""
    return {
        "pca_components": configuration.pca_components,
        "whiten": configuration.whiten,
        "C": float(configuration.C),
        "class_weight": configuration.class_weight or "none",
        "solver": SOLVER,
        "max_iter": MAX_ITER,
        "seed": config.SEED,
        "version_cache": VERSION_CACHE,
        "limit_per_class": limit or "none",
        "n_train": n_train,
        "n_val": n_val,
    }


def lire_parametres(run: Run) -> dict[str, str]:
    """Paramètres d'un run (du texte) ; les plus anciens n'ont pas ``whiten``."""
    return {"whiten": "False"} | run.data.params


def deja_faites(id_experience: str) -> set[frozenset]:
    """Jeux de paramètres des runs terminés."""
    return {
        frozenset(lire_parametres(run).items())
        for run in suivi.runs_termines(id_experience)
    }


def runs_comparables(limit: int | None, phases: tuple[str, ...]) -> list[Run]:
    """Runs terminés de ces phases sur les mêmes données, le plus récent d'abord.

    Mêmes données = même version du cache et même --limit-per-class, donc même
    validation.
    """
    return [
        run
        for run in suivi.runs_termines(suivi.configurer(limit))
        if suivi.phase_run(run) in phases
        and run.data.params.get("version_cache") == str(VERSION_CACHE)
        and run.data.params.get("limit_per_class") == str(limit or "none")
    ]


def avertir_doublons(nb_ignores: int) -> None:
    """Signale les runs remplacés par un run plus récent de même nom."""
    if nb_ignores:
        print(f"[ATTENTION] {nb_ignores} runs anciens ignorés, conservés dans MLflow.")


def avertir_relance(commande: str, limit: int | None) -> None:
    """Sans --reprendre, signale au départ que des runs terminés existent déjà."""
    # final vient toujours après d'autres phases : seuls les runs finals comptent.
    phases = ("final",) if commande == "final" else (*PHASES_COMPAREES, "final")
    nb = len(runs_comparables(limit, phases))
    if nb:
        print(
            f"[ATTENTION] {nb} runs terminés existent déjà dans l'expérience "
            f"{suivi.nom_experience(limit)} pour les mêmes données.\n"
            "  Une configuration relancée sera enregistrée une deuxième fois (seul "
            "le run le plus récent comptera). Pour l'éviter :\n"
            "  - ajoutez --reprendre : les configurations terminées sont ignorées ;\n"
            "  - ou repartez de zéro : arrêtez MLflow, supprimez mlflow.db et "
            "mlartifacts\\\n"
            "    (efface toutes les expériences), puis relancez.\n"
            "  L'entraînement continue.",
            flush=True,
        )


def executer_configurations(
    configurations: Sequence[Configuration],
    phase: str,
    lot: str,
    limit: int | None,
    reprendre: bool,
    entrees: Entrees | None = None,
) -> None:
    """Entraîne et enregistre une liste de configurations, un run chacune.

    ``entrees``, déjà prévues par l'appelant, servent à partager une même PCA
    entre plusieurs appels.
    """
    id_experience = suivi.configurer(limit)
    preparees = entrees is not None
    if entrees is None:
        entrees = Entrees(limit)
    y_train, y_val = entrees.y_train, entrees.y_val
    faites = deja_faites(id_experience) if reprendre else set()
    a_faire = []
    for configuration in configurations:
        parametres = parametres_run(configuration, len(y_train), len(y_val), limit)
        if frozenset((k, str(v)) for k, v in parametres.items()) in faites:
            print(f"Déjà fait, ignoré : {configuration.nom}")
        else:
            a_faire.append((configuration, parametres))
    if not a_faire:
        print("Aucune configuration à entraîner.")
        return

    if not preparees:
        entrees.prevoir(configuration for configuration, _ in a_faire)
    if any(not configuration.pca_components for configuration, _ in a_faire):
        estimer_duree_brute(entrees.X_train, y_train)
    for numero, (configuration, parametres) in enumerate(a_faire, start=1):
        T, V, variance = entrees.matrices(configuration)
        print(f"[{numero}/{len(a_faire)}] {configuration.nom}...", flush=True)
        with suivi.suivre_run(configuration.nom, phase, lot, limit):
            mlflow.log_params(parametres)
            classifieur = creer_classifieur(configuration)
            metriques = ajuster(classifieur, T, y_train)
            predit = classifieur.predict(V)
            metriques |= metriques_validation(y_val, predit)
            metriques |= metriques_train(y_train, classifieur.predict(T))
            metriques["pca_explained_variance"] = variance
            mlflow.log_metrics(metriques)
            enregistrer_artifacts(y_val, predit, configuration.nom)
        print(
            f"    macro-F1 val {metriques['val_macro_f1']:.4f}, "
            f"{metriques['fit_seconds']:.1f} s, {metriques['n_iter']} itérations"
            + ("" if metriques["converged"] else " [ATTENTION : non convergé]"),
            flush=True,
        )


# --- Comparaison et sélection ------------------------------------------------


def trier_par_simplicite(resultats: pd.DataFrame) -> pd.DataFrame:
    """Trie de la configuration la plus simple à la plus complexe.

    Moins de composantes (sans PCA en dernier), puis plus petit C, puis
    class_weight none avant balanced, puis sans blanchiment avant avec.
    """
    cles = pd.DataFrame(
        {
            "composantes": resultats["pca_components"].replace(0, config.NB_PIXELS + 1),
            "C": resultats["C"],
            "poids": resultats["class_weight"] != "none",
            "whiten": resultats["whiten"],
        }
    )
    return resultats.loc[cles.sort_values(list(cles)).index]


def classer_runs(
    limit: int | None,
    phases: tuple[str, ...] = PHASES_COMPAREES,
    avertir: bool = True,
) -> pd.DataFrame:
    """Une ligne par configuration, de la meilleure à la moins bonne.

    Seul le run terminé le plus récent de chaque nom compte. À égalité de
    macro-F1, la configuration la plus simple passe devant.
    """
    runs = runs_comparables(limit, phases)
    uniques: dict[str, Run] = {}
    for run in runs:  # du plus récent au plus ancien
        uniques.setdefault(run.info.run_name, run)
    if avertir:
        avertir_doublons(len(runs) - len(uniques))
    lignes = [_ligne_resultat(run) for run in uniques.values()]
    if not lignes:
        raise ValueError(
            "Aucun run terminé à comparer : lancez d'abord la sous-commande grille "
            "(avec le même --limit-per-class)."
        )
    return trier_par_simplicite(pd.DataFrame(lignes)).sort_values(
        "val_macro_f1", ascending=False, kind="stable", ignore_index=True
    )


def _ligne_resultat(run: Run) -> dict[str, object]:
    """Met un run à plat : identité, paramètres typés, métriques."""
    ligne = {
        "run_name": run.info.run_name,
        "run_id": run.info.run_id,
        "phase": suivi.phase_run(run),
        "lot": run.data.tags.get("lot", ""),
        "debut": datetime.fromtimestamp(run.info.start_time / 1000).isoformat(),
        **lire_parametres(run),
        **dict(sorted(run.data.metrics.items())),
    }
    ligne["pca_components"] = int(ligne["pca_components"])
    ligne["C"] = float(ligne["C"])
    ligne["whiten"] = ligne["whiten"] == "True"
    return ligne


def afficher_tableau(resultats: pd.DataFrame) -> None:
    """Affiche les résultats ; la première colonne est le rang du classement."""
    colonnes = {
        "pca_components": "PCA",
        "whiten": "blanchie",
        "C": "C",
        "class_weight": "poids",
        "val_macro_f1": "macro-F1 val",
        "val_accuracy": "accuracy val",
        "train_macro_f1": "macro-F1 train",
        "fit_seconds": "durée (s)",
        "n_iter": "itérations",
        "converged": "convergé",
    }
    tableau = resultats[list(colonnes)].rename(columns=colonnes)
    tableau.index = tableau.index + 1
    tableau["PCA"] = tableau["PCA"].astype(str).replace("0", "sans")
    tableau["blanchie"] = tableau["blanchie"].map({True: "oui", False: "non"})
    tableau["C"] = tableau["C"].map("{:g}".format)
    tableau["durée (s)"] = tableau["durée (s)"].map("{:.1f}".format)
    tableau["itérations"] = tableau["itérations"].astype(int)
    tableau["convergé"] = tableau["convergé"].map({1.0: "oui", 0.0: "NON"})
    print(tableau.to_string(float_format="{:.4f}".format))


def dossier_grille(limit: int | None) -> Path:
    """Dossier des résultats comparés (CSV et figure de synthèse)."""
    return config.dossier_sortie(config.EVALUATION_DIR, limit) / "grille"


def enregistrer_resultats(resultats: pd.DataFrame, limit: int | None) -> Path:
    """Écrit resultats_grille.csv et renvoie son chemin."""
    chemin = dossier_grille(limit) / "resultats_grille.csv"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    resultats.to_csv(chemin, index=False)
    return chemin


def publier_resultats(limit: int | None) -> None:
    """Écrit resultats_grille.csv et affiche le tableau trié."""
    resultats = classer_runs(limit)
    chemin = enregistrer_resultats(resultats, limit)
    print(
        "\nRésultats triés par macro-F1 de validation "
        f"({len(resultats)} configurations) :"
    )
    afficher_tableau(resultats)
    print(f"Tableau complet : {chemin}")


def ecrire_json(chemin: Path, contenu: dict) -> None:
    """Écrit un JSON lisible en UTF-8, en créant le dossier si besoin."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(
        json.dumps(contenu, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def maintenant() -> str:
    """Date et heure locales, avec le fuseau."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def chemin_meilleure_config(limit: int | None) -> Path:
    """Emplacement de meilleure_config.json."""
    return config.dossier_sortie(config.MODELS_DIR, limit) / "meilleure_config.json"


def chemin_modele_final(limit: int | None) -> Path:
    """Emplacement du modèle final ; sa description est à côté, en .json."""
    return config.dossier_sortie(config.MODELS_DIR, limit) / "modele_final.joblib"


def lire_configuration(parametres: dict) -> Configuration:
    """Configuration décrite par la clé ``parametres`` d'un fichier JSON."""
    return Configuration(
        parametres["pca_components"],
        parametres["C"],
        parametres["class_weight"],
        parametres.get("whiten", False),  # absent des fichiers plus anciens
    )


def lire_meilleure_config(limit: int | None) -> tuple[Configuration, dict]:
    """Relit la configuration retenue, en refusant celle d'un autre cache."""
    chemin = chemin_meilleure_config(limit)
    if not chemin.is_file():
        raise FileNotFoundError(
            f"{chemin} introuvable : lancez d'abord la sous-commande selectionner."
        )
    contenu = json.loads(chemin.read_text(encoding="utf-8"))
    if (contenu["version_cache"], contenu["limit_per_class"]) != (VERSION_CACHE, limit):
        raise ValueError(
            f"{chemin} correspond à d'autres données : relancez selectionner."
        )
    return lire_configuration(contenu["parametres"]), contenu


# --- Figure de synthèse ------------------------------------------------------


def tableau_synthese(resultats: pd.DataFrame) -> pd.DataFrame:
    """Meilleure ligne (macro-F1 de validation) par famille et nombre de composantes.

    Les modèles sans PCA forment une famille à part, pondérés ou non.
    """
    # Une seule ligne par configuration : la plus récente.
    uniques = resultats.sort_values("debut", ascending=False).drop_duplicates("run_name")
    simple, blanchie, ponderee = FAMILLES
    familles = np.select(
        [
            uniques["pca_components"] == 0,
            uniques["class_weight"] == "balanced",
            uniques["whiten"],
        ],
        [SANS_PCA, ponderee, blanchie],
        default=simple,
    )
    uniques = trier_par_simplicite(uniques.assign(famille=familles)).sort_values(
        "val_macro_f1", ascending=False, kind="stable"
    )
    colonnes = ["famille", "pca_components", "C", "class_weight", "whiten"]
    colonnes += ["val_macro_f1", "val_accuracy", "train_macro_f1", "run_name", "run_id"]
    return (
        uniques.drop_duplicates(["famille", "pca_components"])
        .sort_values(["famille", "pca_components"], ignore_index=True)[colonnes]
    )


def figure_synthese(synthese: pd.DataFrame, retenue: pd.Series | None) -> Figure:
    """Macro-F1 selon le nombre de composantes, et surapprentissage.

    À gauche, une courbe par famille (meilleur C pour chaque k) et le modèle
    sans PCA en référence ; à droite, train et validation pour la PCA simple.
    ``retenue`` est la ligne de resultats_grille.csv à mettre en évidence.
    """
    figure = Figure(figsize=(13, 5.4), layout="constrained")
    axe, axe_ecart = figure.subplots(1, 2, width_ratios=(1.7, 1))
    for famille, (couleur, marqueur) in FAMILLES.items():
        lignes = synthese[synthese["famille"] == famille]
        if len(lignes):
            axe.plot(
                lignes["pca_components"], lignes["val_macro_f1"],
                color=couleur, marker=marqueur, ms=7, lw=2, label=famille,
            )
    brute = synthese[synthese["famille"] == SANS_PCA]
    if len(brute):
        score = brute["val_macro_f1"].iloc[0]
        axe.axhline(score, color=GRIS, ls="--", lw=1)
        axe.plot(
            config.NB_PIXELS, score, "D", color=GRIS, ms=8,
            label=f"{SANS_PCA} ({config.NB_PIXELS} pixels)",
        )
    if retenue is not None:
        axe.plot(
            retenue["pca_components"] or config.NB_PIXELS, retenue["val_macro_f1"],
            "o", ms=17, mfc="none", mec="black", mew=1.8, ls="none",
            label=f"retenue : {retenue['run_name']}",
        )
    axe.set(
        title="Meilleur C pour chaque nombre de composantes",
        ylabel="Macro-F1 de validation",
    )
    axe.legend(fontsize=9)

    simple = synthese[synthese["famille"] == next(iter(FAMILLES))]
    for colonne, nom, style, couleur in (
        ("train_macro_f1", "train", "--", GRIS),
        ("val_macro_f1", "validation", "-", BLEU),
    ):
        axe_ecart.plot(
            simple["pca_components"], simple[colonne],
            color=couleur, ls=style, marker="o", ms=6, lw=2, label=nom,
        )
    axe_ecart.set(title="PCA simple : écart train / validation", ylabel="Macro-F1")
    axe_ecart.legend(fontsize=9)

    for zone, lignes in ((axe, synthese), (axe_ecart, simple)):
        valeurs_k = sorted(set(lignes["pca_components"].replace(0, config.NB_PIXELS)))
        zone.set_xscale("log")
        zone.set_xticks(valeurs_k, [str(k) for k in valeurs_k], rotation=45)
        zone.minorticks_off()
        zone.set_xlabel("Nombre de composantes (échelle logarithmique)")
        zone.grid(alpha=0.25)
        zone.spines[["top", "right"]].set_visible(False)
    figure.supxlabel(
        f"Les écarts inférieurs à environ {BRUIT_VALIDATION:g} restent dans le bruit "
        "de la validation.".replace("0.", "0,"),
        fontsize=10,
    )
    return figure


def publier_synthese(limit: int | None) -> Path:
    """Écrit synthese_grille.csv et .png à partir de resultats_grille.csv."""
    dossier = dossier_grille(limit)
    source = dossier / "resultats_grille.csv"
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} introuvable : lancez d'abord la sous-commande grille."
        )
    # "none" est une valeur de class_weight, pas une donnée manquante.
    resultats = pd.read_csv(source, keep_default_na=False, na_values=[""])
    retenue = None
    try:
        nom = lire_meilleure_config(limit)[1]["mlflow"]["run_name"]
        retenue = resultats[resultats["run_name"] == nom].iloc[0]
    except (FileNotFoundError, ValueError, IndexError):
        print("[ATTENTION] Configuration retenue inconnue : absente de la figure.")
    synthese = tableau_synthese(resultats)
    synthese.to_csv(dossier / "synthese_grille.csv", index=False)
    chemin = dossier / "synthese_grille.png"
    figure_synthese(synthese, retenue).savefig(chemin, dpi=150)
    print(f"Figure de synthèse : {chemin}")
    return chemin


# --- Sous-commandes ----------------------------------------------------------


def lancer_grille(
    valeurs_pca: Iterable[int],
    valeurs_c: Iterable[float],
    lot: str,
    limit: int | None,
    reprendre: bool,
) -> None:
    """Compare toutes les combinaisons PCA x C, sans pondération des classes."""
    valeurs_c = list(valeurs_c)
    configurations = [Configuration(k, c) for k in valeurs_pca for c in valeurs_c]
    executer_configurations(configurations, "grille", lot, limit, reprendre)
    publier_resultats(limit)


def composantes_grille(limit: int | None) -> int:
    """Nombre de composantes du meilleur run de la grille.

    Sert quand meilleure_config.json n'existe pas encore ou date d'une autre
    grille : sous-commande tout et DAG Airflow.
    """
    grille = classer_runs(limit, ("grille",), avertir=False)
    return int(grille.iloc[0]["pca_components"])


def lancer_desequilibre(
    k: int | None,
    valeurs_c: Iterable[float],
    lot: str,
    limit: int | None,
    reprendre: bool,
) -> None:
    """Refait les valeurs de C avec des classes pondérées (balanced).

    Sans ``k``, reprend la projection de meilleure_config.json.
    """
    modele = Configuration(k, 1.0) if k else lire_meilleure_config(limit)[0]
    configurations = [replace(modele, C=c, class_weight="balanced") for c in valeurs_c]
    executer_configurations(configurations, "desequilibre", lot, limit, reprendre)
    publier_resultats(limit)


def configurations_extension(
    k_limite: int, sans_baseline_brute: bool
) -> list[Configuration]:
    """Configurations non pondérées de l'extension, les plus longues à la fin."""
    configurations = [
        Configuration(k, c) for k in EXTENSION_PCA for c in EXTENSION_PCA_C
    ]
    configurations += [
        Configuration(k, c, whiten=True)
        for k in EXTENSION_BLANCHIE
        for c in EXTENSION_BLANCHIE_C
    ]
    trop_grands = sorted(
        {c.pca_components for c in configurations if c.pca_components > k_limite}
    )
    if trop_grands:  # essais réduits seulement
        print(
            f"[ATTENTION] PCA à {', '.join(map(str, trop_grands))} composantes "
            f"ignorée : maximum {k_limite} avec ces données."
        )
    configurations = [c for c in configurations if c.pca_components <= k_limite]
    if sans_baseline_brute:
        print("Modèles sans PCA ignorés (--sans-baseline-brute).")
    else:
        configurations += [Configuration(0, c) for c in EXTENSION_BRUTE_C]
    return configurations


def variantes_balanced(
    configurations: Sequence[Configuration], limit: int | None
) -> list[Configuration]:
    """Meilleure projection de la liste, pondérée, avec ses meilleures valeurs de C."""
    par_nom = {configuration.nom: configuration for configuration in configurations}
    noms = classer_runs(limit, avertir=False)["run_name"]
    classees = [par_nom[nom] for nom in noms if nom in par_nom]
    meilleure = classees[0]
    print(f"Meilleure configuration de l'extension : {meilleure.nom}")
    valeurs_c = [c.C for c in classees if replace(c, C=meilleure.C) == meilleure]
    return [
        replace(meilleure, C=c, class_weight="balanced")
        for c in valeurs_c[:NB_C_BALANCED]
    ]


def lancer_extension(
    lot: str, limit: int | None, reprendre: bool, sans_baseline_brute: bool
) -> None:
    """Prolonge la grille : plus de composantes, PCA blanchie, pixels bruts.

    La meilleure de ces configurations est ensuite refaite avec des classes
    pondérées. Une seule PCA est ajustée pour toute l'extension.
    """
    entrees = Entrees(limit)
    k_limite = min(entrees.X_train.shape)
    configurations = configurations_extension(k_limite, sans_baseline_brute)
    if not configurations:
        raise ValueError("Trop peu d'images pour l'extension.")
    entrees.prevoir(configurations)
    executer_configurations(configurations, "extension", lot, limit, reprendre, entrees)
    ponderees = variantes_balanced(configurations, limit)
    executer_configurations(ponderees, "extension", lot, limit, reprendre, entrees)
    publier_resultats(limit)


def candidats_tolerance(resultats: pd.DataFrame) -> pd.DataFrame:
    """Configurations à TOLERANCE au plus du meilleur score, la plus simple d'abord."""
    ecart = resultats["val_macro_f1"].max() - resultats["val_macro_f1"]
    return trier_par_simplicite(resultats[ecart <= TOLERANCE + 1e-12])


def bords_grille(resultats: pd.DataFrame, retenue: pd.Series) -> list[str]:
    """Hyperparamètres de la configuration retenue situés au bord des essais.

    Le nombre de composantes est comparé aux essais de même blanchiment, et C
    aux essais de même projection et de même pondération.
    """
    k = retenue["pca_components"]
    meme_blanchiment = resultats["whiten"] == retenue["whiten"]
    avec_pca = resultats["pca_components"] > 0
    meme_projection = meme_blanchiment & (resultats["pca_components"] == k)
    meme_poids = resultats["class_weight"] == retenue["class_weight"]
    dimensions = [("C", retenue["C"], resultats.loc[meme_projection & meme_poids, "C"])]
    if k:
        valeurs_k = resultats.loc[meme_blanchiment & avec_pca, "pca_components"]
        dimensions.insert(0, ("nombre de composantes", k, valeurs_k))
    bords = []
    for nom, valeur, valeurs in dimensions:
        if valeur == valeurs.max():
            bords.append(f"{nom} = {valeur:g} (maximum essayé)")
        elif valeur == valeurs.min():
            bords.append(f"{nom} = {valeur:g} (minimum essayé)")
    return bords


def afficher_classes(retenue: pd.Series) -> None:
    """F1 et rappel de validation de chaque classe."""
    print(f"\n{'classe':<10}{'F1 val':>10}{'rappel val':>12}")
    for classe, label in config.CLASSE_VERS_LABEL.items():
        f1, rappel = retenue[f"val_f1_{classe}"], retenue[f"val_recall_{classe}"]
        print(f"{config.LABEL_VERS_NOM[label]:<10}{f1:>10.4f}{rappel:>12.4f}")


def conserver_run_final(nom: str, limit: int | None) -> str | None:
    """Run final déjà noté dans meilleure_config.json, s'il est toujours valable.

    Il ne l'est que si la configuration retenue, de nom ``nom``, n'a pas changé.
    """
    try:
        ancien = lire_meilleure_config(limit)[1]["mlflow"]
    except (FileNotFoundError, ValueError):  # première sélection, ou autre cache
        return None
    run_final = ancien.get("run_final")
    if run_final and ancien["run_name"] != nom:
        print(
            f"[ATTENTION] La configuration retenue change ({ancien['run_name']} -> "
            f"{nom}) : l'ancien modèle final n'est plus valable, relancez la "
            "sous-commande final."
        )
        return None
    return run_final


def selectionner(limit: int | None) -> None:
    """Retient une configuration et écrit meilleure_config.json.

    Parmi celles dont le macro-F1 de validation est à TOLERANCE au plus du
    meilleur, retient la plus simple : moins de composantes (sans PCA = la plus
    complexe), puis plus petit C, puis class_weight none avant balanced, puis
    sans blanchiment avant avec. Un seul run compte par configuration, le plus
    récent.
    """
    resultats = classer_runs(limit)
    candidats = candidats_tolerance(resultats)
    retenue = candidats.iloc[0]
    print(f"\nMeilleur macro-F1 de validation (sur {len(resultats)} configurations) :")
    afficher_tableau(resultats.head(1))
    print(f"\nCandidats à {TOLERANCE} au plus du meilleur, le plus simple d'abord :")
    afficher_tableau(candidats)
    print(f"\nConfiguration retenue (la plus simple) : {retenue['run_name']}")
    afficher_classes(retenue)
    bords = bords_grille(resultats, retenue)
    if bords:
        print(f"\n[ATTENTION] Au bord de la grille étendue : {', '.join(bords)}.")
    poids = retenue["class_weight"]
    contenu = {
        "parametres": {
            "pca_components": int(retenue["pca_components"]),
            "whiten": bool(retenue["whiten"]),
            "C": float(retenue["C"]),
            "class_weight": None if poids == "none" else poids,
            "solver": SOLVER,
            "max_iter": MAX_ITER,
            "seed": config.SEED,
        },
        "version_cache": VERSION_CACHE,
        "limit_per_class": limit,
        "converged": bool(retenue["converged"]),
        "metriques_validation": {
            nom: float(retenue[nom]) for nom in resultats if nom.startswith("val_")
        },
        "selection": {
            "tolerance": TOLERANCE,
            "meilleur_macro_f1": float(resultats["val_macro_f1"].iloc[0]),
            "candidats": candidats[["run_name", "run_id", "val_macro_f1"]].to_dict(
                "records"
            ),
            "bords_de_grille": bords,
        },
        "mlflow": {
            "experience": suivi.nom_experience(limit),
            "run_id": retenue["run_id"],
            "run_name": retenue["run_name"],
            # None tant que la sous-commande final n'a pas été lancée.
            "run_final": conserver_run_final(retenue["run_name"], limit),
            "runs_compares": dict(zip(resultats["run_name"], resultats["run_id"])),
        },
        "nb_runs_compares": len(resultats),
        "date": maintenant(),
    }
    chemin = chemin_meilleure_config(limit)
    ecrire_json(chemin, contenu)
    print(f"Sélection enregistrée : {chemin}")
    enregistrer_resultats(resultats, limit)  # la figure relit ce fichier
    publier_synthese(limit)


def final_deja_fait(chemin: Path, run_selection: str, dernier: Run | None) -> bool:
    """Indique si le modèle sauvegardé vient de cette sélection et du dernier run."""
    if dernier is None or not chemin.is_file():
        return False
    try:
        description = json.loads(chemin.with_suffix(".json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return (
        description["run_final"] == dernier.info.run_id
        and description["run_selection"] == run_selection
        and description["taille_fichier_octets"] == chemin.stat().st_size
    )


def lancer_final(lot: str, limit: int | None, reprendre: bool) -> None:
    """Entraîne le modèle final et note son run dans meilleure_config.json.

    Seul le run final terminé le plus récent de la configuration compte. Avec
    ``reprendre``, un modèle final déjà à jour est conservé.
    """
    configuration, selection = lire_meilleure_config(limit)
    nom = f"final_{configuration.nom}"
    anciens = [r for r in runs_comparables(limit, ("final",)) if r.info.run_name == nom]
    dernier = anciens[0] if anciens else None
    chemin = chemin_modele_final(limit)
    if reprendre and final_deja_fait(chemin, selection["mlflow"]["run_id"], dernier):
        print(f"Déjà fait, ignoré : {nom}")
        run_final = dernier.info.run_id
        avertir_doublons(len(anciens) - 1)
    else:
        run_final = entrainer_final(configuration, selection, chemin, lot, limit)
        avertir_doublons(len(anciens))
    selection["mlflow"]["run_final"] = run_final
    ecrire_json(chemin_meilleure_config(limit), selection)


def entrainer_final(
    configuration: Configuration,
    selection: dict,
    chemin: Path,
    lot: str,
    limit: int | None,
) -> str:
    """Réentraîne la configuration retenue sur train + val et la sauvegarde.

    L'ajout de la validation est voulu : les choix sont terminés, et
    ``test_en_double`` a été défini par rapport à train + val.
    Aucune métrique de test n'est calculée ici. Renvoie l'identifiant du run.
    """
    suivi.configurer(limit)
    donnees = charger_donnees(limit, inclure_test=False)
    X = np.concatenate((donnees.X_train, donnees.X_val))
    y = np.concatenate((donnees.y_train, donnees.y_val))
    del donnees
    modele = creer_pipeline(configuration)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    print(f"Modèle final {configuration.nom} sur {len(y)} images...", flush=True)
    with suivi.suivre_run(f"final_{configuration.nom}", "final", lot, limit) as run:
        mlflow.log_params(parametres_run(configuration, len(y), 0, limit))
        # Ici la durée comprend la PCA, contrairement aux runs de la grille.
        metriques = ajuster(modele, X, y)
        variance = 1.0  # sans PCA, toute la variance est conservée
        if configuration.pca_components:
            variance = modele["pca"].explained_variance_ratio_.astype(np.float64).sum()
        metriques["pca_explained_variance"] = float(variance)
        mlflow.log_metrics(metriques)
        joblib.dump(modele, chemin)
        description = {
            "parametres": selection["parametres"],
            "version_cache": VERSION_CACHE,
            "limit_per_class": limit,
            "classes": config.CLASSE_VERS_LABEL,
            "entree": "pixels float32 dans [0, 1], 2304 colonnes",
            "nb_images": len(y),
            "jeux_utilises": ["train", "val"],
            "ajustement": metriques,
            "taille_fichier_octets": chemin.stat().st_size,
            "run_selection": selection["mlflow"]["run_id"],
            "run_final": run.info.run_id,
            "versions": {
                "python": platform.python_version(),
                "scikit-learn": sklearn.__version__,
                "numpy": np.__version__,
                "joblib": joblib.__version__,
                "mlflow": mlflow.__version__,
            },
            "date": maintenant(),
        }
        ecrire_json(chemin.with_suffix(".json"), description)
        mlflow.log_artifact(str(chemin), "modele")
        mlflow.log_artifact(str(chemin.with_suffix(".json")), "modele")
    print(f"Modèle sauvegardé : {chemin} ({metriques['fit_seconds']:.1f} s)")
    if not metriques["converged"]:
        print(f"[ATTENTION] Non convergé après {metriques['n_iter']} itérations.")
    return run.info.run_id


def lancer_tout(
    valeurs_pca: Iterable[int],
    valeurs_c: Iterable[float],
    lot: str,
    limit: int | None,
    reprendre: bool,
    sans_baseline_brute: bool,
) -> None:
    """Enchaîne grille, desequilibre, extension, selectionner et final."""
    valeurs_c = list(valeurs_c)
    lancer_grille(valeurs_pca, valeurs_c, lot, limit, reprendre)
    lancer_desequilibre(composantes_grille(limit), valeurs_c, lot, limit, reprendre)
    lancer_extension(lot, limit, reprendre, sans_baseline_brute)
    selectionner(limit)
    lancer_final(lot, limit, reprendre)


# --- Ligne de commande -------------------------------------------------------


def entier_positif(texte: str) -> int:
    """Type argparse : entier >= 1."""
    valeur = int(texte)
    if valeur < 1:
        raise argparse.ArgumentTypeError("un entier positif est attendu")
    return valeur


def _reel_positif(texte: str) -> float:
    """Type argparse : réel fini > 0."""
    valeur = float(texte)
    if not 0 < valeur < float("inf"):
        raise argparse.ArgumentTypeError("un nombre positif est attendu")
    return valeur


def creer_parseur() -> argparse.ArgumentParser:
    """Décrit les sous-commandes et leurs options."""
    limite = argparse.ArgumentParser(add_help=False)
    limite.add_argument(
        "--limit-per-class",
        type=entier_positif,
        metavar="N",
        help="essai réduit sur le cache limit_N (expérience et dossiers séparés)",
    )
    reprise = argparse.ArgumentParser(add_help=False, parents=[limite])
    reprise.add_argument(
        "--reprendre", action="store_true",
        help="ignore les configurations déjà terminées avec les mêmes paramètres",
    )
    entrainement = argparse.ArgumentParser(add_help=False, parents=[reprise])
    entrainement.add_argument(
        "--c", type=_reel_positif, nargs="+", default=GRILLE_C, metavar="C",
        help="valeurs de C à tester (sans effet sur l'extension)",
    )
    brute = argparse.ArgumentParser(add_help=False)
    brute.add_argument(
        "--sans-baseline-brute", action="store_true",
        help="extension : n'entraîne pas les modèles sans PCA (les plus longs)",
    )
    grille = argparse.ArgumentParser(add_help=False, parents=[entrainement])
    grille.add_argument(
        "--pca", type=entier_positif, nargs="+", default=GRILLE_PCA, metavar="K",
        help="nombres de composantes à tester (sans effet sur l'extension)",
    )

    parseur = argparse.ArgumentParser(
        prog="python -m fer2013.train",
        description="Entraîne et compare les modèles PCA + régression logistique.",
    )
    sous = parseur.add_subparsers(dest="commande", required=True, metavar="sous-commande")
    sous.add_parser("grille", parents=[grille], help="compare PCA x C")
    desequilibre = sous.add_parser(
        "desequilibre", parents=[entrainement], help="teste class_weight=balanced"
    )
    projection = desequilibre.add_mutually_exclusive_group()
    projection.add_argument(
        "--pca", type=entier_positif, metavar="K",
        help="nombre de composantes (défaut : celui de meilleure_config.json)",
    )
    projection.add_argument(
        "--pca-grille", action="store_true",
        help="nombre de composantes du meilleur run de la grille, comme tout",
    )
    sous.add_parser(
        "extension", parents=[reprise, brute],
        help="plus de composantes, PCA blanchie, pixels bruts",
    )
    sous.add_parser("selectionner", parents=[limite], help="retient une configuration")
    sous.add_parser("final", parents=[reprise], help="réentraîne sur train + val")
    sous.add_parser("tout", parents=[grille, brute], help="enchaîne les cinq étapes")
    sous.add_parser("figure", parents=[limite], help="refait la figure de synthèse")
    return parseur


def executer(args: argparse.Namespace) -> None:
    """Lance la sous-commande demandée."""
    limit = args.limit_per_class
    if args.commande in ("selectionner", "figure"):  # n'entraînent rien
        (selectionner if args.commande == "selectionner" else publier_synthese)(limit)
        return
    lot, reprendre = suivi.nouveau_lot(), args.reprendre
    if not reprendre:
        avertir_relance(args.commande, limit)
    if args.commande == "grille":
        lancer_grille(args.pca, args.c, lot, limit, reprendre)
    elif args.commande == "desequilibre":
        k = composantes_grille(limit) if args.pca_grille else args.pca
        lancer_desequilibre(k, args.c, lot, limit, reprendre)
    elif args.commande == "extension":
        lancer_extension(lot, limit, reprendre, args.sans_baseline_brute)
    elif args.commande == "final":
        lancer_final(lot, limit, reprendre)
    else:
        lancer_tout(
            args.pca, args.c, lot, limit, reprendre, args.sans_baseline_brute
        )


def main() -> int:
    """Point d'entrée : 0 = réussi, 1 = erreur, 130 = interrompu (Ctrl+C)."""
    args = creer_parseur().parse_args()
    debut = time.perf_counter()
    try:
        executer(args)
    except KeyboardInterrupt:
        print(
            "\n[INTERROMPU] Les runs terminés sont conservés : relancez la même "
            "commande avec --reprendre pour continuer.",
            file=sys.stderr,
        )
        return 130
    except (OSError, ValueError, MlflowException) as erreur:
        print(f"[ERREUR] {erreur}", file=sys.stderr)
        return 1
    print(f"\nTerminé en {time.perf_counter() - debut:.1f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
