"""Évaluation finale du modèle sur le jeu de test.

C'est le seul module autorisé à charger le jeu de test. Rien n'y est ajusté :
le modèle final (PCA comprise) est relu tel quel et sert seulement à prédire.

Un modèle final est évalué une seule fois. Le jeu de test ne doit pas guider
les réglages : une nouvelle évaluation du même modèle exige ``--reevaluer``.

Trois jeux sont présentés : le test complet, le test sans doublons (images
absentes de train et de val) et les doublons seuls.

Usage : python -m fer2013.evaluate [--limit-per-class N] [--reevaluer]
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from mlflow.exceptions import MlflowException
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from fer2013 import config, suivi
from fer2013.doublons import empreintes
from fer2013.preprocessing import VERSION_CACHE, Donnees, charger_donnees
from fer2013.train import (
    LABELS,
    NOMS_FR,
    chemin_modele_final,
    dossier_grille,
    ecrire_json,
    entier_positif,
    lire_configuration,
    lire_meilleure_config,
    maintenant,
)

CLASSES = list(config.CLASSE_VERS_LABEL)  # noms des dossiers, dans l'ordre des labels
# Jeux présentés : préfixe des métriques MLflow et titre.
PREFIXES = {"complet": "test", "sans_doublons": "testclean", "doublons": "testflagged"}
TITRES = {
    "complet": "Test complet",
    "sans_doublons": "Test sans doublons",
    "doublons": "Doublons seuls",
}
JEUX_PRINCIPAUX = ("complet", "sans_doublons")
METRIQUES_GLOBALES = (
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
)
METRIQUES_CLASSE = ("precision", "recall", "f1", "support")
NB_BOOTSTRAP = 1000
NB_CONFUSIONS = 5
NB_COLONNES = 8  # images par ligne dans les figures d'exemples
# Paire de confusions citée en exemple dans le sujet.
PAIRES_SUJET = (("peur", "surprise"), ("joie", "tristesse"))


class EvaluationDejaFaite(RuntimeError):
    """Ce modèle final a déjà été évalué sur le jeu de test."""


@dataclass(frozen=True)
class Predictions:
    """Images de test et prédictions, une ligne par image."""

    images: np.ndarray  # pixels dans [0, 1]
    y: np.ndarray
    predit: np.ndarray
    confiance: np.ndarray  # probabilité de la classe prédite
    en_double: np.ndarray  # l'image existe aussi dans train ou val
    labels_copies: np.ndarray  # (N, 7) : classes des copies dans train + val

    def masques(self) -> dict[str, np.ndarray]:
        """Lignes de chacun des trois jeux."""
        return {
            "complet": np.ones(len(self.y), dtype=bool),
            "sans_doublons": ~self.en_double,
            "doublons": self.en_double,
        }

    @property
    def contradictoires(self) -> np.ndarray:
        """Doublons dont le label diffère de celui de TOUTES leurs copies."""
        return self.en_double & ~self.labels_copies[np.arange(len(self.y)), self.y]


# --- Modèle et garde-fou -----------------------------------------------------


def charger_modele(limit: int | None) -> tuple[Pipeline, dict]:
    """Relit le modèle final et sa description, après contrôle de cohérence."""
    chemin = chemin_modele_final(limit)
    chemin_json = chemin.with_suffix(".json")
    if not (chemin.is_file() and chemin_json.is_file()):
        raise FileNotFoundError(
            f"{chemin} ou son .json introuvable : entraînez d'abord le modèle final "
            "(scripts\\run_train.bat)."
        )
    description = json.loads(chemin_json.read_text(encoding="utf-8"))
    donnees_modele = (description["version_cache"], description["limit_per_class"])
    if donnees_modele != (VERSION_CACHE, limit):
        raise ValueError(
            f"{chemin_json} ne correspond pas aux données demandées : version du cache "
            f"et limite {donnees_modele}, attendu {(VERSION_CACHE, limit)}."
        )
    if description["taille_fichier_octets"] != chemin.stat().st_size:
        raise ValueError(f"{chemin} ne correspond pas à {chemin_json.name}.")
    modele = joblib.load(chemin)
    if list(modele.classes_) != LABELS:
        raise ValueError(f"Classes inattendues dans le modèle : {list(modele.classes_)}")
    return modele, description


def verifier_premiere_evaluation(
    id_experience: str, run_final: str, reevaluer: bool
) -> bool:
    """Refuse d'évaluer deux fois le même modèle final, sauf ``reevaluer``.

    Renvoie True s'il s'agit d'une réévaluation.
    """
    existantes = [
        run.info.run_id
        for run in suivi.runs_termines(id_experience)
        if suivi.phase_run(run) == "evaluation"
        and run.data.tags.get("run_final") == run_final
    ]
    if not existantes:
        return False
    rappel = (
        "Le jeu de test ne doit pas servir à régler le modèle : il donne une mesure "
        "finale, une seule fois."
    )
    if not reevaluer:
        raise EvaluationDejaFaite(
            f"Ce modèle final est déjà évalué (run MLflow {existantes[0]}). {rappel} "
            "Ajoutez --reevaluer seulement pour refaire les mêmes sorties."
        )
    print(f"[ATTENTION] Réévaluation du même modèle final. {rappel}", flush=True)
    return True


def lire_validation(description: dict, limit: int | None) -> dict[str, float] | None:
    """Métriques de validation de la configuration du modèle, si disponibles."""
    try:
        selection = lire_meilleure_config(limit)[1]
        if lire_configuration(selection["parametres"]) != lire_configuration(
            description["parametres"]
        ):
            raise ValueError("meilleure_config.json décrit une autre configuration.")
    except (FileNotFoundError, ValueError) as erreur:
        print(f"[ATTENTION] Pas de comparaison avec la validation : {erreur}")
        return None
    return selection["metriques_validation"]


# --- Prédictions -------------------------------------------------------------


def _pixels_uint8(X: np.ndarray) -> np.ndarray:
    """Retrouve les pixels entiers d'origine (inverse de ``normaliser``)."""
    return np.rint(X * 255).astype(np.uint8)


def trouver_labels_copies(donnees: Donnees) -> np.ndarray:
    """Classes des copies exactes de chaque image de test dans train + val."""
    h_connus = np.concatenate(
        [empreintes(_pixels_uint8(X)) for X in (donnees.X_train, donnees.X_val)]
    )
    y_connus = np.concatenate((donnees.y_train, donnees.y_val))
    h_test = empreintes(_pixels_uint8(donnees.X_test))
    uniques, groupes = np.unique(h_connus, return_inverse=True)
    labels_groupes = np.zeros((len(uniques), len(LABELS)), dtype=bool)
    labels_groupes[groupes, y_connus] = True
    positions = np.minimum(np.searchsorted(uniques, h_test), len(uniques) - 1)
    trouvees = uniques[positions] == h_test
    if not np.array_equal(trouvees, donnees.test_en_double):
        raise ValueError(
            "test_en_double ne correspond pas aux images du cache : relancez "
            "scripts\\run_preprocess.bat --force."
        )
    return labels_groupes[positions] & trouvees[:, None]


def predire(modele: Pipeline, donnees: Donnees) -> Predictions:
    """Prédit le jeu de test ; le modèle n'est pas modifié."""
    predit = modele.predict(donnees.X_test)
    probabilites = modele.predict_proba(donnees.X_test)
    return Predictions(
        images=donnees.X_test,
        y=donnees.y_test,
        predit=predit,
        confiance=probabilites[np.arange(len(predit)), predit],
        en_double=donnees.test_en_double,
        labels_copies=trouver_labels_copies(donnees),
    )


# --- Métriques ---------------------------------------------------------------


def scores_matrices(matrices: np.ndarray) -> dict[str, np.ndarray]:
    """Métriques d'une ou plusieurs matrices de confusion (..., 7, 7).

    Une classe sans image dans le jeu n'a pas de score (NaN) et ne compte pas
    dans les moyennes. Une classe présente mais jamais prédite a une précision
    de 0, comme ``zero_division=0`` dans scikit-learn.
    """
    M = np.asarray(matrices, dtype=np.float64)
    corrects = np.diagonal(M, axis1=-2, axis2=-1)
    support, predites = M.sum(axis=-1), M.sum(axis=-2)
    presentes = support > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        par_classe = {
            "precision": np.where(predites > 0, corrects / predites, 0.0),
            "recall": corrects / support,
            "f1": 2 * corrects / (support + predites),
        }
        scores = {
            nom: np.where(presentes, valeurs, np.nan)
            for nom, valeurs in par_classe.items()
        }
        nb_presentes, total = presentes.sum(axis=-1), support.sum(axis=-1)
        for nom, valeurs in par_classe.items():
            somme = np.where(presentes, valeurs, 0.0).sum(axis=-1)
            scores[f"macro_{nom}"] = somme / nb_presentes
        somme_f1 = np.where(presentes, par_classe["f1"] * support, 0.0).sum(axis=-1)
        scores["weighted_f1"] = somme_f1 / total
        scores["accuracy"] = corrects.sum(axis=-1) / total
    return scores | {"support": support}


def intervalles_bootstrap(matrice: np.ndarray) -> dict[str, tuple[float, float]]:
    """Intervalles à 95 % de l'accuracy et du macro-F1 (bootstrap, percentiles).

    Tirer n images avec remise puis compter les couples (vraie classe, classe
    prédite) revient à tirer la matrice de confusion selon une loi multinomiale.
    C'est le même bootstrap, sans recalculer les prédictions de chaque tirage.
    """
    n = int(matrice.sum())
    if n == 0:
        return {nom: (np.nan, np.nan) for nom in ("accuracy", "macro_f1")}
    rng = np.random.default_rng(config.SEED)
    tirages = rng.multinomial(n, matrice.ravel() / n, size=NB_BOOTSTRAP)
    scores = scores_matrices(tirages.reshape(-1, *matrice.shape))
    return {
        nom: tuple(np.percentile(scores[nom], (2.5, 97.5)).tolist())
        for nom in ("accuracy", "macro_f1")
    }


def calculer_matrices(predictions: Predictions) -> dict[str, np.ndarray]:
    """Matrice de confusion (lignes = vraies classes) de chaque jeu."""
    return {
        jeu: confusion_matrix(
            predictions.y[masque], predictions.predit[masque], labels=LABELS
        )
        if masque.any()
        else np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
        for jeu, masque in predictions.masques().items()
    }


def metriques_mlflow(
    scores: dict[str, dict], intervalles: dict[str, dict]
) -> dict[str, float]:
    """Noms MLflow (test_f1_angry...) ; les valeurs non définies sont omises."""
    metriques = {}
    for jeu, prefixe in PREFIXES.items():
        for nom in METRIQUES_GLOBALES:
            metriques[f"{prefixe}_{nom}"] = scores[jeu][nom]
        for nom in METRIQUES_CLASSE:
            for classe, valeur in zip(CLASSES, scores[jeu][nom]):
                metriques[f"{prefixe}_{nom}_{classe}"] = valeur
        for nom, (bas, haut) in intervalles.get(jeu, {}).items():
            metriques[f"{prefixe}_{nom}_ic95_bas"] = bas
            metriques[f"{prefixe}_{nom}_ic95_haut"] = haut
    return {nom: float(v) for nom, v in metriques.items() if not np.isnan(v)}


# --- Tableaux ----------------------------------------------------------------


def tableau_classes(scores: dict[str, dict]) -> pd.DataFrame:
    """Précision, rappel, F1 et effectif par jeu et par classe."""
    return pd.concat(
        [
            pd.DataFrame(
                {"jeu": jeu, "classe": CLASSES, "nom": NOMS_FR}
                | {nom: scores[jeu][nom] for nom in METRIQUES_CLASSE}
            )
            for jeu in PREFIXES
        ],
        ignore_index=True,
    )


def comparer_classes(scores: dict[str, dict]) -> pd.DataFrame:
    """Test complet et sans doublons côte à côte ; écart = complet - sans doublons."""
    tableau = pd.DataFrame({"classe": CLASSES, "nom": NOMS_FR})
    for nom in METRIQUES_CLASSE:
        complet, propre = (scores[jeu][nom] for jeu in JEUX_PRINCIPAUX)
        tableau[f"{nom}_complet"] = complet
        tableau[f"{nom}_sans_doublons"] = propre
        tableau[f"{nom}_ecart"] = complet - propre
    return tableau


def lister_confusions(matrice: np.ndarray) -> pd.DataFrame:
    """Confusions (vraie classe -> classe prédite), de la plus à la moins fréquente."""
    support = matrice.sum(axis=1)
    lignes = [
        (NOMS_FR[i], NOMS_FR[j], int(nombre), nombre / support[i])
        for (i, j), nombre in np.ndenumerate(matrice)
        if i != j and nombre > 0
    ]
    colonnes = ["vraie_classe", "classe_predite", "nombre", "part_vraie_classe"]
    return pd.DataFrame(lignes, columns=colonnes).sort_values(
        "nombre", ascending=False, kind="stable", ignore_index=True
    )


def lister_paires(matrice: np.ndarray) -> pd.DataFrame:
    """Paires de classes confondues entre elles, dans les deux sens additionnés.

    ``part`` rapporte ce total aux images des deux classes : elle permet de
    comparer des paires d'effectifs différents.
    """
    support = matrice.sum(axis=1)
    lignes = []
    for i in LABELS:
        for j in LABELS[i + 1 :]:
            aller, retour = int(matrice[i, j]), int(matrice[j, i])
            effectif = support[i] + support[j]
            part = (aller + retour) / effectif if effectif else np.nan
            lignes.append((NOMS_FR[i], NOMS_FR[j], aller, retour, aller + retour, part))
    colonnes = ["classe_a", "classe_b", "a_vers_b", "b_vers_a", "total", "part"]
    return pd.DataFrame(lignes, columns=colonnes).sort_values(
        "total", ascending=False, kind="stable", ignore_index=True
    )


def comparer_repartitions(matrice: np.ndarray) -> pd.DataFrame:
    """Nombre d'images par vraie classe et par classe prédite (rapport > 1 : trop)."""
    vraies, predites = matrice.sum(axis=1), matrice.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rapport = np.where(vraies > 0, predites / vraies, np.nan)
    return pd.DataFrame(
        {
            "classe": NOMS_FR,
            "images_vraies": vraies,
            "images_predites": predites,
            "rapport": rapport,
        }
    )


def decrire_contradictoires(predictions: Predictions) -> pd.DataFrame:
    """Doublons impossibles à retrouver par mémorisation (label différent des copies)."""
    indices = np.flatnonzero(predictions.contradictoires)
    return pd.DataFrame(
        {
            "indice_test": indices,
            "label_test": [NOMS_FR[label] for label in predictions.y[indices]],
            "labels_copies": [_noms_copies(predictions, i) for i in indices],
            "classe_predite": [NOMS_FR[label] for label in predictions.predit[indices]],
            "probabilite": predictions.confiance[indices],
        }
    )


def _noms_copies(predictions: Predictions, i: int) -> str:
    """Classes des copies d'une image de test, par exemple "joie/neutre"."""
    return "/".join(NOMS_FR[label] for label in np.flatnonzero(predictions.labels_copies[i]))


def bilan_doublons(predictions: Predictions, scores: dict[str, dict]) -> dict:
    """Mesure de la mémorisation : doublons comparés au test sans doublons."""
    corrects = predictions.predit == predictions.y
    contradictoires = predictions.contradictoires
    concordants = predictions.en_double & ~contradictoires
    comme_copie = predictions.labels_copies[np.arange(len(corrects)), predictions.predit]
    accuracy_doublons = float(scores["doublons"]["accuracy"])
    accuracy_propre = float(scores["sans_doublons"]["accuracy"])
    return {
        "nb_doublons": int(predictions.en_double.sum()),
        "accuracy_doublons": accuracy_doublons,
        "accuracy_sans_doublons": accuracy_propre,
        "ecart": accuracy_doublons - accuracy_propre,
        "nb_concordants": int(concordants.sum()),
        "accuracy_concordants": float(corrects[concordants].mean())
        if concordants.any()
        else np.nan,
        "nb_contradictoires": int(contradictoires.sum()),
        "contradictoires_predits_comme_leur_copie": int(
            comme_copie[contradictoires].sum()
        ),
    }


# --- Figures -----------------------------------------------------------------


def figure_matrices(matrice: np.ndarray, titre: str) -> Figure:
    """Matrice de confusion : effectifs à gauche, parts de la vraie classe à droite."""
    support = matrice.sum(axis=1, keepdims=True)
    parts = matrice / np.maximum(support, 1)
    figure = Figure(figsize=(15, 6.5), layout="constrained")
    figure.suptitle(titre)
    for axe, normalisee in zip(figure.subplots(1, 2), (False, True)):
        image = axe.imshow(parts, cmap="Blues", vmin=0, vmax=1)
        for (i, j), part in np.ndenumerate(parts):
            texte = str(matrice[i, j])
            if normalisee:
                texte = f"{100 * part:.1f}" if support[i, 0] else "-"
            couleur = "white" if part > 0.5 else "black"
            axe.text(j, i, texte, ha="center", va="center", color=couleur)
        axe.set_xticks(range(len(NOMS_FR)), NOMS_FR, rotation=45, ha="right")
        axe.set_yticks(range(len(NOMS_FR)), NOMS_FR)
        axe.set(
            xlabel="Classe prédite",
            ylabel="Vraie classe",
            title="% de la vraie classe" if normalisee else "Nombre d'images",
        )
    figure.colorbar(image, ax=figure.axes, label="Part de la vraie classe")
    return figure


def _legende(predictions: Predictions, i: int) -> str:
    """Vraie classe, classe prédite et probabilité d'une image."""
    return (
        f"vrai : {NOMS_FR[predictions.y[i]]}\n"
        f"prédit : {NOMS_FR[predictions.predit[i]]}\n"
        f"p = {predictions.confiance[i]:.2f}"
    )


def _legende_copie(predictions: Predictions, i: int) -> str:
    """Légende habituelle, plus le label des copies."""
    return f"{_legende(predictions, i)}\ncopies : {_noms_copies(predictions, i)}"


def figure_images(
    predictions: Predictions,
    titre: str,
    lignes: Sequence[tuple[str, np.ndarray]],
    legende: Callable[[Predictions, int], str] = _legende,
) -> Figure:
    """Planche d'images de test : une ligne par couple (étiquette, indices)."""
    nb_lignes = max(len(lignes), 1)
    figure = Figure(figsize=(1.7 * NB_COLONNES, 2.5 * nb_lignes + 0.6), layout="constrained")
    figure.suptitle(titre)
    axes = figure.subplots(nb_lignes, NB_COLONNES, squeeze=False)
    for axe in axes.ravel():
        axe.set(xticks=[], yticks=[])
        axe.spines[:].set_visible(False)
    for rang, (etiquette, indices) in enumerate(lignes):
        axes[rang, 0].set_ylabel(etiquette, fontsize=10)
        for axe, i in zip(axes[rang], indices):
            axe.imshow(
                predictions.images[i].reshape(config.TAILLE_IMAGE, -1),
                cmap="gray", vmin=0, vmax=1,
            )
            axe.set_title(legende(predictions, i), fontsize=8)
    if not any(len(indices) for _, indices in lignes):
        figure.text(0.5, 0.45, "Aucune image dans ce cas", ha="center", fontsize=12)
    return figure


def plus_confiants(
    predictions: Predictions, masque: np.ndarray, nombre: int
) -> np.ndarray:
    """Indices des prédictions les plus sûres parmi celles du masque."""
    indices = np.flatnonzero(masque)
    ordre = np.argsort(-predictions.confiance[indices], kind="stable")
    return indices[ordre[:nombre]]


def exemples_confusions(
    predictions: Predictions, confusions: pd.DataFrame
) -> list[tuple[str, np.ndarray]]:
    """Images tirées au hasard (graine fixe) dans les 3 confusions principales."""
    rng = np.random.default_rng(config.SEED)
    lignes = []
    for confusion in confusions.head(3).itertuples():
        vraie = NOMS_FR.index(confusion.vraie_classe)
        predite = NOMS_FR.index(confusion.classe_predite)
        indices = np.flatnonzero(
            (predictions.y == vraie) & (predictions.predit == predite)
        )
        if len(indices) > NB_COLONNES:
            indices = np.sort(rng.choice(indices, NB_COLONNES, replace=False))
        etiquette = (
            f"{confusion.vraie_classe} -> {confusion.classe_predite}\n"
            f"({confusion.nombre} images)"
        )
        lignes.append((etiquette, indices))
    return lignes


def creer_figures(
    predictions: Predictions, matrices: dict[str, np.ndarray], confusions: pd.DataFrame
) -> dict[str, Figure]:
    """Toutes les figures de l'évaluation, par nom de fichier."""
    figures = {
        f"matrice_confusion_{jeu}.png": figure_matrices(
            matrices[jeu], f"{TITRES[jeu]} ({matrices[jeu].sum()} images)"
        )
        for jeu in JEUX_PRINCIPAUX
    }
    figures["exemples_confusions.png"] = figure_images(
        predictions,
        "Test complet : exemples des 3 confusions les plus fréquentes",
        exemples_confusions(predictions, confusions),
    )
    corrects = predictions.predit == predictions.y
    erreurs = plus_confiants(predictions, ~corrects, 2 * NB_COLONNES)
    figures["erreurs_confiantes.png"] = figure_images(
        predictions,
        "Test complet : erreurs commises avec la plus forte probabilité",
        [("", erreurs[:NB_COLONNES]), ("", erreurs[NB_COLONNES:])],
    )
    figures["corrects_confiants.png"] = figure_images(
        predictions,
        "Test complet : bonnes prédictions les plus sûres de chaque classe",
        [
            (nom, plus_confiants(predictions, corrects & (predictions.y == label), NB_COLONNES))
            for label, nom in config.LABEL_VERS_NOM.items()
        ],
    )
    contradictoires = np.flatnonzero(predictions.contradictoires)
    figures["doublons_contradictoires.png"] = figure_images(
        predictions,
        f"Doublons dont le label diffère de toutes leurs copies ({len(contradictoires)})",
        [("", contradictoires[:NB_COLONNES])],
        _legende_copie,
    )
    return figures


# --- Rapport -----------------------------------------------------------------


def _nombre(valeur: float) -> str:
    """Nombre à 4 décimales, ou "-" s'il n'est pas défini."""
    return "-" if np.isnan(valeur) else f"{valeur:.4f}"


def _texte_tableau(tableau: pd.DataFrame) -> str:
    """Tableau aligné, sans index."""
    if tableau.empty:
        return "(aucune)"
    return tableau.to_string(index=False, float_format=_nombre, na_rep="-")


def section_globale(scores: dict[str, dict], intervalles: dict[str, dict]) -> str:
    """Métriques globales des trois jeux, puis intervalles de confiance."""
    lignes = [f"{'':<18}" + "".join(f"{TITRES[jeu]:>20}" for jeu in PREFIXES)]
    effectifs = "".join(f"{int(scores[jeu]['support'].sum()):>20}" for jeu in PREFIXES)
    lignes.append(f"{'images':<18}{effectifs}")
    for nom in METRIQUES_GLOBALES:
        valeurs = "".join(f"{_nombre(scores[jeu][nom]):>20}" for jeu in PREFIXES)
        lignes.append(f"{nom:<18}{valeurs}")
    lignes.append(f"\nIntervalles de confiance à 95 % ({NB_BOOTSTRAP} tirages bootstrap) :")
    for jeu in JEUX_PRINCIPAUX:
        for nom, (bas, haut) in intervalles[jeu].items():
            lignes.append(f"  {TITRES[jeu]:<20}{nom:<10}[{_nombre(bas)} ; {_nombre(haut)}]")
    if not all((scores[jeu]["support"] > 0).all() for jeu in PREFIXES):
        lignes.append("Une classe sans image dans un jeu ne compte pas dans ses moyennes.")
    return "\n".join(lignes)


def section_confusions(matrice: np.ndarray, scores: dict) -> str:
    """Classes faciles et difficiles, confusions, paires et répartition."""
    paires = lister_paires(matrice)
    repartition = comparer_repartitions(matrice)
    blocs = []
    for nom, titre in (("f1", "F1"), ("recall", "rappel")):
        valeurs = pd.Series(scores[nom], index=NOMS_FR).dropna()
        valeurs = valeurs.sort_values(ascending=False, kind="stable")
        classement = ", ".join(f"{classe} {v:.4f}" for classe, v in valeurs.items())
        blocs.append(f"Classes de la mieux à la moins bien reconnue ({titre}) :\n  {classement}")
    blocs.append(
        f"{NB_CONFUSIONS} confusions les plus fréquentes :\n"
        + _texte_tableau(lister_confusions(matrice).head(NB_CONFUSIONS))
    )
    blocs.append(
        "Paires les plus confondues entre elles (part = total / images des deux classes) :\n"
        + _texte_tableau(paires.head(NB_CONFUSIONS))
    )
    lignes = ["Question du sujet, peur/surprise contre joie/tristesse :"]
    for a, b in PAIRES_SUJET:
        paire = paires[(paires["classe_a"] == a) & (paires["classe_b"] == b)].iloc[0]
        lignes.append(
            f"  {a} / {b} : {paire['total']} confusions, part {_nombre(paire['part'])}"
        )
    blocs.append("\n".join(lignes))
    texte = "Répartition des prédictions (rapport > 1 : classe trop souvent prédite) :\n"
    texte += _texte_tableau(repartition)
    if repartition["rapport"].notna().any():
        extreme = repartition.loc[repartition["rapport"].idxmax()]
        texte += f"\nRapport le plus élevé : {extreme['classe']} ({extreme['rapport']:.2f})"
    blocs.append(texte)
    return "\n\n".join(blocs)


def section_doublons(bilan: dict) -> str:
    """Effet des images de test déjà vues à l'entraînement."""
    return "\n".join(
        (
            f"Accuracy sur les {bilan['nb_doublons']} doublons : "
            f"{_nombre(bilan['accuracy_doublons'])} ; sur le test sans doublons : "
            f"{_nombre(bilan['accuracy_sans_doublons'])} (écart {_nombre(bilan['ecart'])}).",
            "Un écart positif mesure l'avantage dû à la mémorisation de ces images.",
            f"Doublons de même label qu'au moins une copie : {bilan['nb_concordants']}, "
            f"accuracy {_nombre(bilan['accuracy_concordants'])}.",
            f"Doublons de label différent de toutes leurs copies : "
            f"{bilan['nb_contradictoires']}, dont "
            f"{bilan['contradictoires_predits_comme_leur_copie']} prédits avec le label "
            "d'une copie (impossibles à retrouver par mémorisation).",
        )
    )


def section_validation(
    validation: dict[str, float] | None, scores: dict[str, dict]
) -> str:
    """Écart de généralisation ; positif = validation meilleure que le test complet."""
    if validation is None:
        return "Comparaison impossible : métriques de validation indisponibles."
    noms = [nom for nom in METRIQUES_GLOBALES if f"val_{nom}" in validation]
    lignes = []
    for nom in noms:
        valeurs = [scores[jeu][nom] for jeu in JEUX_PRINCIPAUX]
        lignes.append((nom, validation[f"val_{nom}"], *valeurs))
    for nom in ("f1", "recall"):
        for label, classe in enumerate(CLASSES):
            valeurs = [scores[jeu][nom][label] for jeu in JEUX_PRINCIPAUX]
            lignes.append(
                (f"{nom} {NOMS_FR[label]}", validation[f"val_{nom}_{classe}"], *valeurs)
            )
    tableau = pd.DataFrame(
        lignes, columns=["metrique", "validation", "test_complet", "test_sans_doublons"]
    )
    tableau["ecart"] = tableau["validation"] - tableau["test_complet"]
    return (
        _texte_tableau(tableau)
        + "\necart = validation - test complet. La validation a servi à choisir la "
        "configuration (modèle entraîné\nsur train seul) ; le modèle évalué ici est "
        "réentraîné sur train + val. Aucun réglage n'est refait."
    )


def rediger_rapport(
    entete: str,
    matrices: dict[str, np.ndarray],
    scores: dict[str, dict],
    intervalles: dict[str, dict],
    doublons: dict,
    validation: dict[str, float] | None,
) -> str:
    """Rapport complet en texte."""
    comparaison = comparer_classes(scores).drop(columns="classe")
    sections = [
        ("Métriques globales", section_globale(scores, intervalles)),
        *(
            (
                f"Par classe : {nom}",
                _texte_tableau(
                    comparaison[["nom", *(c for c in comparaison if c.startswith(f"{nom}_"))]]
                ),
            )
            for nom in ("precision", "recall", "f1")
        ),
        *(
            (f"Confusions - {TITRES[jeu]}", section_confusions(matrices[jeu], scores[jeu]))
            for jeu in JEUX_PRINCIPAUX
        ),
        ("Doublons entre test et entraînement", section_doublons(doublons)),
        ("Validation et test", section_validation(validation, scores)),
    ]
    blocs = [f"=== {titre} ===\n{texte}" for titre, texte in sections]
    return "\n\n".join([entete, *blocs]) + "\n"


def rapport_sklearn(predictions: Predictions, masque: np.ndarray) -> str:
    """Rapport de classification de scikit-learn, sur les classes présentes."""
    y, predit = predictions.y[masque], predictions.predit[masque]
    presentes = [label for label in LABELS if np.any(y == label)]
    if not presentes:
        return "Aucune image dans ce jeu.\n"
    return classification_report(
        y,
        predit,
        labels=presentes,
        target_names=[NOMS_FR[label] for label in presentes],
        digits=4,
        zero_division=0,
    )


# --- Sorties -----------------------------------------------------------------


def _sans_nan(valeur: object) -> object:
    """Convertit en types JSON ; une valeur non définie devient null."""
    if isinstance(valeur, dict):
        return {cle: _sans_nan(v) for cle, v in valeur.items()}
    if isinstance(valeur, (list, tuple, np.ndarray)):
        return [_sans_nan(v) for v in valeur]
    if isinstance(valeur, np.generic):
        valeur = valeur.item()
    if isinstance(valeur, float) and np.isnan(valeur):
        return None
    return valeur


def ecrire_tableaux(
    dossier: Path,
    predictions: Predictions,
    matrices: dict[str, np.ndarray],
    scores: dict[str, dict],
) -> None:
    """Écrit les CSV : classes, confusions, paires, répartition, doublons."""
    tableaux = {
        "metriques_par_classe": tableau_classes(scores),
        "comparaison_classes": comparer_classes(scores),
        "doublons_contradictoires": decrire_contradictoires(predictions),
    }
    for jeu in JEUX_PRINCIPAUX:
        matrice = matrices[jeu]
        effectifs = pd.DataFrame(matrice, index=NOMS_FR, columns=NOMS_FR)
        parts = effectifs.div(effectifs.sum(axis=1).replace(0, np.nan), axis=0)
        for suffixe, tableau in (("", effectifs), ("_normalisee", parts)):
            tableau.to_csv(
                dossier / f"matrice_confusion{suffixe}_{jeu}.csv", index_label="vraie_classe"
            )
        tableaux[f"confusions_{jeu}"] = lister_confusions(matrice)
        tableaux[f"paires_confondues_{jeu}"] = lister_paires(matrice)
        tableaux[f"repartition_predictions_{jeu}"] = comparer_repartitions(matrice)
    for nom, tableau in tableaux.items():
        tableau.to_csv(dossier / f"{nom}.csv", index=False)


def produire_sorties(
    predictions: Predictions,
    validation: dict[str, float] | None,
    contexte: dict,
    dossier: Path,
) -> tuple[dict, dict[str, float]]:
    """Calcule et écrit tous les résultats dans ``dossier``.

    ``contexte`` décrit le modèle et les runs ; il est recopié dans le JSON.
    Renvoie le contenu de metriques_test.json et les métriques pour MLflow.
    """
    dossier.mkdir(parents=True, exist_ok=True)
    matrices = calculer_matrices(predictions)
    scores = {jeu: scores_matrices(matrice) for jeu, matrice in matrices.items()}
    intervalles = {jeu: intervalles_bootstrap(matrices[jeu]) for jeu in JEUX_PRINCIPAUX}
    doublons = bilan_doublons(predictions, scores)

    ecrire_tableaux(dossier, predictions, matrices, scores)
    for jeu, masque in predictions.masques().items():
        (dossier / f"rapport_classification_{jeu}.txt").write_text(
            rapport_sklearn(predictions, masque), encoding="utf-8"
        )
    entete = f"Évaluation finale sur le jeu de test - {contexte['configuration']}"
    entete += f"\nRun du modèle final : {contexte['run_final']}\nDate : {contexte['date']}"
    rapport = rediger_rapport(
        entete, matrices, scores, intervalles, doublons, validation
    )
    (dossier / "rapport_test.txt").write_text(rapport, encoding="utf-8")
    confusions = lister_confusions(matrices["complet"])
    for nom, figure in creer_figures(predictions, matrices, confusions).items():
        figure.savefig(dossier / nom, dpi=120)

    contenu = contexte | {"doublons": doublons, "validation": validation, "jeux": {}}
    for jeu, matrice in matrices.items():
        contenu["jeux"][jeu] = {
            "nb_images": int(matrice.sum()),
            **{nom: scores[jeu][nom] for nom in METRIQUES_GLOBALES},
            "ic95": intervalles.get(jeu),
            "par_classe": {
                classe: {nom: scores[jeu][nom][label] for nom in METRIQUES_CLASSE}
                for label, classe in enumerate(CLASSES)
            },
            "matrice_confusion": matrice,
        }
    contenu = _sans_nan(contenu)
    ecrire_json(dossier / "metriques_test.json", contenu)
    return contenu, metriques_mlflow(scores, intervalles)


def evaluer(limit_per_class: int | None = None, reevaluer: bool = False) -> dict:
    """Évalue le modèle final sur le jeu de test et enregistre tout dans MLflow.

    Lève EvaluationDejaFaite si ce modèle final a déjà été évalué, sauf avec
    ``reevaluer``. Renvoie le contenu de metriques_test.json.
    """
    limit = limit_per_class
    modele, description = charger_modele(limit)
    run_final = description["run_final"]
    # Contrôle fait avant d'ouvrir le jeu de test.
    reevaluation = verifier_premiere_evaluation(
        suivi.configurer(limit), run_final, reevaluer
    )
    validation = lire_validation(description, limit)
    configuration = lire_configuration(description["parametres"])
    print(f"Évaluation de {configuration.nom} sur le jeu de test...", flush=True)
    predictions = predire(modele, charger_donnees(limit, inclure_test=True))

    dossier = config.dossier_sortie(config.EVALUATION_DIR, limit) / "test"
    lot = suivi.nouveau_lot()
    with suivi.suivre_run(f"evaluation_{configuration.nom}", "evaluation", lot, limit) as run:
        mlflow.set_tags(
            {
                "stage": "evaluation_test",
                "run_final": run_final,
                "reevaluation": str(reevaluation).lower(),
            }
        )
        mlflow.log_params(
            {
                "pca_components": configuration.pca_components,
                "whiten": configuration.whiten,
                "C": configuration.C,
                "class_weight": configuration.class_weight or "none",
                "version_cache": VERSION_CACHE,
                "limit_per_class": limit or "none",
                "n_test": len(predictions.y),
                "n_test_en_double": int(predictions.en_double.sum()),
                "n_bootstrap": NB_BOOTSTRAP,
                "seed": config.SEED,
            }
        )
        contexte = {
            "configuration": configuration.nom,
            "parametres": description["parametres"],
            "version_cache": VERSION_CACHE,
            "limit_per_class": limit,
            "run_final": run_final,
            "run_evaluation": run.info.run_id,
            "reevaluation": reevaluation,
            "date": maintenant(),
        }
        contenu, metriques = produire_sorties(predictions, validation, contexte, dossier)
        mlflow.log_metrics(metriques)
        mlflow.log_artifacts(str(dossier), "evaluation_test")
        synthese = dossier_grille(limit) / "synthese_grille.png"
        if synthese.is_file():
            mlflow.log_artifact(str(synthese), "grille")
    print("\n" + (dossier / "rapport_test.txt").read_text(encoding="utf-8"))
    print(f"Résultats écrits dans : {dossier}")
    return contenu


def main() -> int:
    """Point d'entrée : 0 = réussi, 1 = erreur, 3 = déjà évalué, 130 = Ctrl+C."""
    parser = argparse.ArgumentParser(
        prog="python -m fer2013.evaluate",
        description="Évalue le modèle final sur le jeu de test (une seule fois).",
    )
    parser.add_argument(
        "--limit-per-class",
        type=entier_positif,
        metavar="N",
        help="évalue le modèle d'essai réduit (dossiers smoke)",
    )
    parser.add_argument(
        "--reevaluer",
        action="store_true",
        help="autorise une nouvelle évaluation du même modèle final",
    )
    args = parser.parse_args()
    debut = time.perf_counter()
    try:
        evaluer(args.limit_per_class, args.reevaluer)
    except KeyboardInterrupt:
        print("\n[INTERROMPU] Évaluation non enregistrée.", file=sys.stderr)
        return 130
    except EvaluationDejaFaite as erreur:
        print(f"[REFUS] {erreur}", file=sys.stderr)
        return 3
    except (OSError, ValueError, MlflowException) as erreur:
        print(f"[ERREUR] {erreur}", file=sys.stderr)
        return 1
    print(f"Terminé en {time.perf_counter() - debut:.1f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
