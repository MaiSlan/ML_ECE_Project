"""Analyse de la PCA : variance expliquée, composantes et reconstructions.

La PCA est ajustée sur le jeu d'entraînement seul, avec toutes les composantes.
Le jeu de test n'est jamais chargé.

Usage : python -m fer2013.pca_analyse [--limit-per-class N]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.decomposition import PCA

from fer2013 import config
from fer2013.preprocessing import charger_donnees

REPERES = (50, 100, 150, 200)  # nombres de composantes proposés par le sujet
SEUILS = (0.80, 0.90, 0.95, 0.99)
NB_COMPOSANTES_AFFICHEES = 10
BLEU, GRIS = "#2a78d6", "#777777"


def creer_pca(n_components: int | None) -> PCA:
    """PCA déterministe, commune à l'analyse et à l'entraînement.

    ``covariance_eigh`` calcule une décomposition exacte : les k premières
    composantes ne dépendent pas du nombre demandé. Le choix automatique de
    scikit-learn pourrait prendre un solveur aléatoire, donc approché.
    """
    return PCA(
        n_components=n_components,
        svd_solver="covariance_eigh",
        random_state=config.SEED,
    )


def reconstruire(pca: PCA, X: np.ndarray, k: int) -> np.ndarray:
    """Reconstruit des images à partir de leurs k premières composantes."""
    base = pca.components_[:k]
    return np.clip((X - pca.mean_) @ base.T @ base + pca.mean_, 0.0, 1.0)


def tableau_variance(pca: PCA) -> pd.DataFrame:
    """Part de variance de chaque composante et variance cumulée."""
    ratio = pca.explained_variance_ratio_.astype(np.float64)
    return pd.DataFrame(
        {
            "composante": np.arange(1, len(ratio) + 1),
            "ratio_variance": ratio,
            "variance_cumulee": np.cumsum(ratio),
        }
    )


def composantes_pour(cumul: np.ndarray, seuil: float) -> int:
    """Plus petit nombre de composantes atteignant la part de variance."""
    return int(np.argmax(cumul >= seuil)) + 1


# --- Figures -----------------------------------------------------------------
# Figure est utilisée sans pyplot : rien à configurer, même sans écran.


def figure_variance(cumul: np.ndarray, reperes: list[int]) -> Figure:
    """Variance cumulée : vue complète et zoom sur les premières composantes."""
    figure = Figure(figsize=(12, 4.5), layout="constrained")
    for axe, limite in zip(figure.subplots(1, 2), (len(cumul), 250)):
        limite = min(limite, len(cumul))
        axe.plot(np.arange(1, limite + 1), 100 * cumul[:limite], color=BLEU, lw=2)
        axe.set(
            xlabel="Nombre de composantes",
            ylabel="Variance cumulée (%)",
            xlim=(0, limite),
            ylim=(0, 102),
        )
        axe.grid(alpha=0.25)
        axe.spines[["top", "right"]].set_visible(False)
        for k in reperes:
            axe.axvline(k, color=GRIS, ls="--", lw=1)
    for k in reperes:  # étiquettes sur le zoom seulement, sinon illisibles
        axe.plot(k, 100 * cumul[k - 1], "o", color=BLEU, ms=7)
        axe.annotate(
            f"{k} : {100 * cumul[k - 1]:.1f} %",
            (k, 100 * cumul[k - 1]),
            xytext=(5, -16),  # sous la courbe
            textcoords="offset points",
        )
    figure.axes[0].set_title("Toutes les composantes")
    axe.set_title("Zoom sur les premières composantes")
    return figure


def figure_composantes(pca: PCA) -> Figure:
    """Image moyenne puis premières composantes, en images 48x48."""
    forme = (config.TAILLE_IMAGE, config.TAILLE_IMAGE)
    figure = Figure(figsize=(12, 4.6), layout="constrained")
    axes = figure.subplots(2, 6).ravel()
    for axe in axes:
        axe.axis("off")
    axes[0].imshow(pca.mean_.reshape(forme), cmap="gray")
    axes[0].set_title("Image moyenne")
    for i, composante in enumerate(pca.components_[:NB_COMPOSANTES_AFFICHEES]):
        borne = np.abs(composante).max()  # zéro = gris moyen
        axes[i + 1].imshow(
            composante.reshape(forme), cmap="gray", vmin=-borne, vmax=borne
        )
        part = 100 * pca.explained_variance_ratio_[i]
        axes[i + 1].set_title(f"Comp. {i + 1} ({part:.1f} %)")
    return figure


def figure_reconstruction(
    pca: PCA, X_val: np.ndarray, y_val: np.ndarray, reperes: list[int]
) -> Figure:
    """Une image de validation par classe et ses reconstructions."""
    labels = list(config.LABEL_VERS_NOM)
    X = X_val[[np.flatnonzero(y_val == label)[0] for label in labels]]
    colonnes = [("Originale", X)]
    colonnes += [(f"{k} composantes", reconstruire(pca, X, k)) for k in reperes]
    figure = Figure(figsize=(2 * len(colonnes), 2 * len(labels)), layout="constrained")
    axes = figure.subplots(len(labels), len(colonnes), squeeze=False)
    for j, (titre, images) in enumerate(colonnes):
        axes[0, j].set_title(titre)
        for i, image in enumerate(images):
            axes[i, j].imshow(
                image.reshape(config.TAILLE_IMAGE, -1), cmap="gray", vmin=0, vmax=1
            )
            axes[i, j].set(xticks=[], yticks=[])
    for i, label in enumerate(labels):
        axes[i, 0].set_ylabel(config.LABEL_VERS_NOM[label])
    return figure


# --- Analyse -----------------------------------------------------------------


def afficher_resume(cumul: np.ndarray, reperes: list[int]) -> None:
    """Affiche les chiffres utiles au choix du nombre de composantes."""
    print("\nVariance cumulée :")
    for k in reperes:
        print(f"  {k:>4} composantes : {100 * cumul[k - 1]:.2f} %")
    print("Composantes nécessaires :")
    for seuil in SEUILS:
        print(f"  {100 * seuil:.0f} % de variance : {composantes_pour(cumul, seuil)}")


def analyser(limit_per_class: int | None = None) -> Path:
    """Ajuste la PCA complète, écrit les résultats et renvoie leur dossier."""
    donnees = charger_donnees(limit_per_class, inclure_test=False)
    print(f"PCA complète sur {len(donnees.X_train)} images...", flush=True)
    debut = time.perf_counter()
    pca = creer_pca(None).fit(donnees.X_train)
    print(f"PCA ajustée en {time.perf_counter() - debut:.1f} s.")

    variance = tableau_variance(pca)
    cumul = variance["variance_cumulee"].to_numpy()
    # Un petit essai peut avoir moins de composantes que certains repères.
    reperes = [k for k in REPERES if k <= len(cumul)]

    dossier = config.dossier_sortie(config.EVALUATION_DIR, limit_per_class) / "pca"
    dossier.mkdir(parents=True, exist_ok=True)
    variance.to_csv(dossier / "variance_cumulee.csv", index=False)
    figures = {
        "variance_cumulee.png": figure_variance(cumul, reperes),
        "composantes.png": figure_composantes(pca),
        "reconstruction.png": figure_reconstruction(
            pca, donnees.X_val, donnees.y_val, reperes
        ),
    }
    for nom, figure in figures.items():
        figure.savefig(dossier / nom, dpi=120)
    afficher_resume(cumul, reperes)
    print(f"\nRésultats écrits dans : {dossier}")
    return dossier


def main() -> int:
    """Point d'entrée : renvoie 0 si l'analyse a réussi, 1 en cas d'erreur."""
    parser = argparse.ArgumentParser(
        prog="python -m fer2013.pca_analyse",
        description="Analyse la PCA ajustée sur le jeu d'entraînement.",
    )
    parser.add_argument(
        "--limit-per-class",
        type=int,
        metavar="N",
        help="utilise le cache réduit correspondant (essai rapide)",
    )
    args = parser.parse_args()
    debut = time.perf_counter()
    try:
        analyser(args.limit_per_class)
    except (OSError, ValueError) as erreur:
        print(f"[ERREUR] {erreur}", file=sys.stderr)
        return 1
    print(f"Terminé en {time.perf_counter() - debut:.1f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
