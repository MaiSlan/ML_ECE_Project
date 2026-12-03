"""Génère notebooks/FER2013_ML.ipynb à partir de ce script et de analyses.md.

- Le code, les titres et les introductions des sections sont écrits ici.
- Les textes d'interprétation viennent de notebooks/analyses.md : un bloc par
  titre ``## ANALYSE_n`` (n = 1 à 11), avec des sous-blocs facultatifs
  ``## ANALYSE_nb``, ``## ANALYSE_nc``... Un bloc principal absent, vide ou
  resté à "A rediger" est remplacé par un texte visible.
- analyses.md est créé s'il n'existe pas, et jamais modifié ensuite.

Place des blocs dans une section : ``ANALYSE_n`` suit le premier groupe de
cellules, ``ANALYSE_nb`` le deuxième, etc. Les blocs en trop vont à la fin de
la section. Le détail est rappelé en tête de analyses.md.

Le notebook généré n'a pas de sorties : scripts\\run_notebook.bat --executer le
régénère puis l'exécute. Deux générations donnent exactement le même fichier.

Usage : python scripts/build_notebook.py [--sortie FICHIER] [--analyses FICHIER]
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

RACINE = Path(__file__).resolve().parent.parent
NOTEBOOK = RACINE / "notebooks" / "FER2013_ML.ipynb"
ANALYSES = RACINE / "notebooks" / "analyses.md"
A_REDIGER = "A rediger"
TITRE_BLOC = re.compile(r"^##[ \t]+ANALYSE_(\d+)([a-z]?)[ \t]*$", re.MULTILINE)
# Titre qui ressemble à un bloc : mal écrit, il serait avalé par le précédent.
TITRE_SUSPECT = re.compile(r"^#+[ \t]*ANALYSE.*$", re.MULTILINE | re.IGNORECASE)


@dataclass(frozen=True)
class Section:
    """Une section : introduction, puis groupes de cellules de code.

    Chaque groupe est un couple (description, cellules). La description indique
    dans analyses.md à quoi correspond le bloc placé après le groupe.
    """

    numero: int
    titre: str
    intro: str
    groupes: tuple[tuple[str, tuple[str, ...]], ...]


# --- Section 0 : configuration -----------------------------------------------

INTRO_CONFIGURATION = """
Cette partie prépare l'environnement, en local comme sur Google Colab, puis importe le code du projet (`src/fer2013`). Le notebook ne contient pas de logique métier : il appelle ces fonctions et affiche leurs résultats.

- `MODE_RAPIDE = True` : essai sur 50 images par classe, dans un dossier temporaire séparé. Les chiffres obtenus ne sont pas représentatifs.
- `RECALCULER = True` : lance l'entraînement à la section 7, complet (long) ou réduit à 50 images par classe (quelques minutes) si `MODE_RAPIDE = True`. Les configurations déjà terminées sont conservées. Valeur par défaut : `True` sur Colab, `False` en local.

**En local**, avec `RECALCULER = False`, le notebook affiche les résultats déjà enregistrés. Ceux du mode rapide sont préparés par `scripts\\run_notebook.bat --smoke`.

**Sur Colab**, les résultats enregistrés ne sont pas dans le dépôt : tout exécuter lance donc le pipeline (préparation, entraînement, puis une seule évaluation sur le jeu de test), complet ou réduit selon `MODE_RAPIDE`, sans autre étape. Après une interruption de l'entraînement, tout réexécuter dans la même session reprend là où il s'était arrêté. Après un changement d'option, redémarrer le noyau et tout réexécuter.
"""

CONFIGURATION = (
    """
# Options du notebook
import os
import sys

COLAB = "google.colab" in sys.modules
URL_DEPOT = "https://github.com/MaiSlan/ML_ECE_Project.git"
MODE_RAPIDE = False
RECALCULER = COLAB  # Colab : True, car le dépôt cloné ne contient aucun résultat

# scripts\\run_notebook.bat --smoke active le mode rapide sans modifier cette cellule.
MODE_RAPIDE = MODE_RAPIDE or os.environ.get("FER2013_MODE_RAPIDE") == "1"
""",
    """
# Code du projet : dépôt cloné sur Colab, dossier parent en local
import subprocess
from pathlib import Path

if COLAB:
    RACINE = Path.cwd() / "ML_ECE_Project"
    if not RACINE.is_dir():
        subprocess.run(["git", "clone", "--depth", "1", URL_DEPOT, str(RACINE)], check=True)
    requirements = str(RACINE / "requirements.txt")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", requirements], check=True)
else:
    depart = Path(os.environ.get("FER2013_RACINE") or Path.cwd()).resolve()
    candidats = [d for d in (depart, *depart.parents) if (d / "src/fer2013/config.py").is_file()]
    if not candidats:
        raise FileNotFoundError("Projet introuvable : ouvrez le notebook depuis notebooks\\\\.")
    RACINE = candidats[0]

sys.path.insert(0, str(RACINE / "src"))
os.environ["PYTHONPATH"] = str(RACINE / "src")  # pour les commandes lancées avec "!"

# Mêmes réglages que scripts\\_env.bat, à faire avant l'import de NumPy
os.environ.setdefault("OMP_NUM_THREADS", str(min(8, os.cpu_count() or 8)))
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, os.environ["OMP_NUM_THREADS"])
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"  # message inutile ici

print("Environnement :", "Google Colab" if COLAB else "local")
print("Threads de calcul :", os.environ["OMP_NUM_THREADS"])
""",
    """
# Mode rapide : toutes les sorties vont dans un dossier temporaire séparé
import tempfile

ESSAI = Path(os.environ.get("FER2013_ESSAI_DIR") or Path(tempfile.gettempdir()) / "fer2013_notebook_essai")
ESSAI = ESSAI.resolve()
if MODE_RAPIDE:
    ESSAI.mkdir(parents=True, exist_ok=True)
    for dossier in ("PROCESSED", "MODELS", "EVALUATION", "MLARTIFACTS"):
        os.environ[f"FER2013_{dossier}_DIR"] = str(ESSAI / dossier.lower())
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(ESSAI / 'mlflow.db').as_posix()}"


class SortieSansChemin:
    \"\"\"Affiche des chemins relatifs au projet au lieu de ceux de la machine.\"\"\"

    def __init__(self, sortie):
        self.sortie = sortie

    def write(self, texte):
        for base, nom in ((ESSAI, "(essai)"), (RACINE, "."), (Path.home(), "~")):
            texte = texte.replace(str(base), nom).replace(base.as_posix(), nom)
        return self.sortie.write(texte)

    def __getattr__(self, nom):
        return getattr(self.sortie, nom)


sys.stdout, sys.stderr = SortieSansChemin(sys.stdout), SortieSansChemin(sys.stderr)
""",
    """
# Bibliothèques et modules du projet
import json
import platform
import shutil
import time
from collections import Counter

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from IPython.display import Image, display
from PIL import Image as ImagePIL
from sklearn.metrics import classification_report

from fer2013 import config, doublons, evaluate, pca_analyse, preprocessing, suivi, train

%matplotlib inline
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.precision", 4, "display.max_columns", None)

LIMITE = 50 if MODE_RAPIDE else None
if MODE_RAPIDE:  # aucun vrai résultat ne doit être touché
    emplacements = [config.PROCESSED_DIR, config.MODELS_DIR, config.EVALUATION_DIR, config.MLARTIFACTS_DIR]
    emplacements.append(Path(suivi.uri_suivi().removeprefix("sqlite:///")))
    if not all(chemin.is_relative_to(ESSAI) for chemin in emplacements):
        raise RuntimeError("Mode rapide mal isolé : redémarrez le noyau et réexécutez tout.")

print(f"Python {platform.python_version()}")
for module in (torch, torchvision, np, pd, sklearn, mlflow):
    print(f"{module.__name__} {module.__version__}")
print("Mode rapide :", MODE_RAPIDE, "| Recalculer :", RECALCULER)
""",
    """
# Petites fonctions d'affichage et de contrôle
CLASSES = list(config.CLASSE_VERS_LABEL)  # noms des dossiers, dans l'ordre des labels
NOMS = list(config.LABEL_VERS_NOM.values())
BLEU, ORANGE = pca_analyse.BLEU, "#eb6834"


def exiger(*chemins, script):
    \"\"\"Arrête la section si un fichier nécessaire manque.\"\"\"
    manquants = [Path(chemin).name for chemin in chemins if not Path(chemin).exists()]
    if not manquants:
        return
    aide = f"lancez d'abord scripts\\\\{script}"
    if COLAB:
        aide = (
            "gardez RECALCULER = True (valeur par défaut sur Colab) dans la première cellule, "
            "redémarrez le noyau et réexécutez tout"
        )
    elif MODE_RAPIDE:
        aide = (
            "lancez scripts\\\\run_notebook.bat --smoke, ou mettez RECALCULER = True dans la première "
            "cellule (entraînement réduit, quelques minutes), redémarrez le noyau et réexécutez tout"
        )
    raise FileNotFoundError(f"Il manque : {', '.join(manquants)}. Pour continuer, {aide}.")


def lire_json(chemin):
    return json.loads(Path(chemin).read_text(encoding="utf-8"))


def afficher_images(dossier, *noms, largeur=950):
    \"\"\"Affiche des figures déjà enregistrées.\"\"\"
    for nom in noms:
        display(Image(filename=str(dossier / nom), width=largeur))


def planche(images, titres, colonnes, cote=1.5):
    \"\"\"Grille d'images 48x48 en niveaux de gris.\"\"\"
    lignes = -(-len(images) // colonnes)
    figure, axes = plt.subplots(
        lignes, colonnes, figsize=(cote * colonnes, cote * 1.15 * lignes), layout="constrained"
    )
    for axe, image, titre in zip(axes.ravel(), images, titres):
        axe.imshow(image.reshape(config.TAILLE_IMAGE, -1), cmap="gray", vmin=0, vmax=255)
        axe.set_title(titre, fontsize=9)
    for axe in axes.ravel():
        axe.axis("off")
    plt.show()
""",
)


# --- Sections 1 à 11 ---------------------------------------------------------

SECTIONS = (
    Section(
        1,
        "Contexte et objectif",
        """
Le but est de reconnaître l'émotion d'un visage parmi 7 classes, à partir des images 48x48 en niveaux de gris de FER2013. La question centrale du sujet est : jusqu'où peut-on aller avec un modèle relativement simple ?

- **Modèle imposé** : une PCA pour réduire la dimension, puis une régression logistique multinomiale (scikit-learn). Aucun réseau de neurones profond n'est utilisé ; PyTorch sert au chargement et au prétraitement.
- **Métrique de choix** : le macro-F1, moyenne des F1 des 7 classes avec le même poids pour chacune. L'accuracy seule favoriserait les classes les plus nombreuses, car les effectifs sont déséquilibrés. Accuracy, précision, rappel et matrices de confusion sont aussi donnés.
- **Discipline de test** : le train sert à apprendre, la validation à choisir les hyperparamètres, et le jeu de test à mesurer le modèle final une seule fois.
- **Numérotation** : les labels suivent le sujet. Elle diffère de l'ordre alphabétique des dossiers, que torchvision utiliserait par défaut ; le tableau ci-dessous montre la correspondance.
""",
        (
            (
                "contexte, classes et numérotation",
                (
                    """
pd.DataFrame(
    {
        "label du sujet": config.CLASSE_VERS_LABEL.values(),
        "dossier": CLASSES,
        "émotion": NOMS,
        "label par défaut de torchvision": [sorted(CLASSES).index(c) for c in CLASSES],
    }
).style.hide(axis="index")
""",
                ),
            ),
        ),
    ),
    Section(
        2,
        "Téléchargement du dataset",
        """
Les images viennent du dataset Kaggle [msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013), rangé en `data/train/<classe>` et `data/test/<classe>`. Si ces dossiers existent, ils sont utilisés tels quels ; sinon, sur Colab, le téléchargement est tenté avec `kagglehub`. Cette section vérifie la structure et compte les fichiers sans ouvrir aucune image.
""",
        (
            (
                "structure et nombre de fichiers",
                (
                    """
def donnees_presentes():
    return all((config.DATA_DIR / split).is_dir() for split in ("train", "test"))


if COLAB and not donnees_presentes():
    try:
        import kagglehub

        source = Path(kagglehub.dataset_download("msambare/fer2013"))
        for split in ("train", "test"):
            shutil.copytree(source / split, config.DATA_DIR / split, dirs_exist_ok=True)
    except Exception as erreur:  # pas de réseau, module absent, accès refusé...
        print(f"Téléchargement automatique impossible ({type(erreur).__name__}).")

if not donnees_presentes():  # archive Kaggle déposée à la main
    for dossier in (config.DATA_DIR, Path.cwd()):
        for nom in ("archive.zip", "fer2013.zip"):
            if (dossier / nom).is_file() and not donnees_presentes():
                shutil.unpack_archive(dossier / nom, config.DATA_DIR)

if not donnees_presentes():
    raise FileNotFoundError(
        "Dataset FER2013 absent. Téléchargez archive.zip sur "
        "https://www.kaggle.com/datasets/msambare/fer2013, puis :\\n"
        "  - en local : décompressez-le pour obtenir data\\\\train et data\\\\test ;\\n"
        "  - sur Colab : déposez archive.zip dans le panneau Fichiers (dossier /content).\\n"
        "Réexécutez ensuite cette cellule."
    )
print("Dossiers train et test présents.")
""",
                    """
# FER2013Dataset vérifie les 7 dossiers et liste les fichiers, sans les ouvrir
jeux = {split: preprocessing.FER2013Dataset(config.DATA_DIR / split) for split in ("train", "test")}
fichiers = pd.DataFrame(
    {split: preprocessing.compter_par_classe(np.asarray(jeu.targets)) for split, jeu in jeux.items()}
)
fichiers.loc["total"] = fichiers.sum()
fichiers
""",
                ),
            ),
        ),
    ),
    Section(
        3,
        "Exploration des données",
        """
Avant tout entraînement, on regarde la taille du jeu, la répartition des classes, le format des images et leur contenu. On cherche aussi les images en double, car des copies placées à la fois dans l'apprentissage et l'évaluation fausseraient les mesures. Les images affichées viennent uniquement de `data/train`. Pour le test, seuls les nombres écrits dans `meta.json` par le module de prétraitement sont utilisés.
""",
        (
            (
                "format des images, répartition et déséquilibre des classes",
                (
                    """
exiger(config.DATA_DIR / "train", script="run_preprocess.bat")
# Construit le cache s'il est absent ; meta.json contient les effectifs et les doublons
cache = preprocessing.preparer_donnees(LIMITE)
meta = lire_json(cache / "meta.json")
if MODE_RAPIDE:
    print("[ATTENTION] Mode rapide : 50 images par classe, effectifs non représentatifs.")
""",
                    """
# Format, taille et mode de couleur de chaque fichier de data/train
formats = Counter()
for chemin, _ in jeux["train"].samples:
    with ImagePIL.open(chemin) as image:
        formats[image.format, image.size, image.mode] += 1
pd.DataFrame(
    [(*cle, nombre) for cle, nombre in formats.items()],
    columns=["format", "taille", "mode (L = niveaux de gris)", "images"],
)
""",
                    """
# data/train = train + validation du découpage de la section 4
effectifs = pd.DataFrame(meta["effectifs"])
effectifs["data/train"] = effectifs["train"] + effectifs["val"]
effectifs["data/test"] = effectifs["test"]
effectifs.index = NOMS
effectifs = effectifs[["data/train", "data/test"]]

figure, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
for axe, jeu in zip(axes, effectifs):
    barres = axe.bar(NOMS, effectifs[jeu], color=BLEU, width=0.7)
    axe.bar_label(barres, padding=2)
    axe.set(title=f"{jeu} : {effectifs[jeu].sum()} images", ylabel="Nombre d'images")
    axe.tick_params(axis="x", rotation=30)
plt.show()
""",
                    """
bilan = effectifs.copy()
for jeu in effectifs:
    bilan[f"{jeu} (%)"] = (100 * effectifs[jeu] / effectifs[jeu].sum()).round(2)
display(bilan)
for jeu in effectifs:
    grande, petite = effectifs[jeu].idxmax(), effectifs[jeu].idxmin()
    rapport = effectifs[jeu].max() / effectifs[jeu].min()
    print(f"{jeu} : rapport de déséquilibre {rapport:.1f} ({grande} / {petite})")
""",
                ),
            ),
            (
                "exemples d'images, images moyennes, intensité des pixels",
                (
                    """
# Toutes les images de data/train, en pixels entiers de 0 à 255
X_brut, y_brut = preprocessing.charger_dossier(config.DATA_DIR / "train", LIMITE)
print("Tableau des images :", X_brut.shape, X_brut.dtype)

rng = np.random.default_rng(config.SEED)
choix = [rng.choice(np.flatnonzero(y_brut == label), 8, replace=False) for label in range(7)]
planche(X_brut[np.concatenate(choix)], np.repeat(NOMS, 8), colonnes=8, cote=1.2)
""",
                    """
# Image moyenne de chaque classe
moyennes = [X_brut[y_brut == label].mean(axis=0) for label in range(7)]
planche(moyennes, NOMS, colonnes=7, cote=1.7)
""",
                    """
# Luminosité (moyenne) et contraste (écart-type) de chaque image
pixels = pd.DataFrame(
    {"classe": y_brut, "luminosité": X_brut.mean(axis=1), "contraste": X_brut.std(axis=1)}
)
statistiques = pixels.groupby("classe").agg(["mean", "std"]).round(1)
statistiques.index = NOMS
display(statistiques)
print(f"Pixels : minimum {X_brut.min()}, maximum {X_brut.max()}, moyenne {X_brut.mean():.1f}")
uniformes = int((pixels["contraste"] == 0).sum())
print("Images uniformes (un seul niveau de gris) :", uniformes)
""",
                    """
figure, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
histogramme = np.bincount(X_brut.ravel(), minlength=256)
axes[0].bar(range(256), 100 * histogramme / histogramme.sum(), width=1, color=BLEU)
axes[0].set(title="Tous les pixels", xlabel="Niveau de gris", ylabel="Part des pixels (%)")
for axe, colonne in zip(axes[1:], ("luminosité", "contraste")):
    axe.hist(pixels[colonne], bins=60, color=BLEU)
    axe.set(title=f"{colonne.capitalize()} des images", xlabel="Niveau de gris", ylabel="Images")
plt.show()
""",
                ),
            ),
            (
                "images en double",
                (
                    """
# Doublons exacts, comptés par doublons.py pendant la préparation
preprocessing.afficher_doublons(meta["doublons"])
""",
                    """
# Contrôle : les empreintes recalculées ici donnent le même nombre d'images de data/train
tailles = np.bincount(doublons.numeroter_groupes(doublons.empreintes(X_brut)))
print("Images en double recomptées :", tailles[tailles > 1].sum())

copies = pd.DataFrame({"images de test": meta["effectifs"]["test"]})
copies["déjà dans data/train"] = meta["doublons"]["test_dans_train_val"]["par_classe"]
copies["part (%)"] = (100 * copies.iloc[:, 1] / copies.iloc[:, 0]).round(1)
copies.index = NOMS
copies
""",
                ),
            ),
        ),
    ),
    Section(
        4,
        "Préparation des données",
        """
Chaque image est convertie en niveaux de gris, mise en 48x48, transformée en tenseur PyTorch puis aplatie en un vecteur de 2304 valeurs. Les pixels sont divisés par 255 pour être entre 0 et 1 ; la PCA les centre ensuite avec la moyenne du train seul.

`data/train` est découpé en train (environ 90 %) et validation (environ 10 %) avec `StratifiedGroupKFold`. La stratification garde les proportions des classes. Les groupes rassemblent les images identiques : sans eux, une même image pourrait être apprise puis retrouvée en validation, ce qui gonflerait artificiellement le score et fausserait le choix des hyperparamètres. Le jeu de test officiel reste intact et n'est pas chargé ici (`inclure_test=False`).
""",
        (
            (
                "transformations, découpage, fuite de données, mise à l'échelle",
                (
                    """
exiger(config.DATA_DIR / "train", script="run_preprocess.bat")
del X_brut  # libère la mémoire
print(preprocessing.creer_transformations())
tenseur, label = jeux["train"][0]
print("\\nUne image :", tuple(tenseur.shape), tenseur.dtype, "->", tuple(tenseur.flatten().shape))
""",
                    """
cache = preprocessing.preparer_donnees(LIMITE)  # cache réutilisé s'il est valide
donnees = preprocessing.charger_donnees(LIMITE, inclure_test=False)
for nom in ("train", "val"):
    X = getattr(donnees, f"X_{nom}")
    print(f"X_{nom} : {X.shape}, {X.dtype}, valeurs de {X.min():.0f} à {X.max():.0f}")
print("Jeu de test chargé :", donnees.X_test is not None)
""",
                    """
# Effectifs et proportions de chaque classe dans les deux jeux
decoupage = pd.DataFrame(
    {nom: preprocessing.compter_par_classe(getattr(donnees, f"y_{nom}")) for nom in ("train", "val")}
)
decoupage.index = NOMS
for nom in ("train", "val"):
    decoupage[f"{nom} (%)"] = (100 * decoupage[nom] / decoupage[nom].sum()).round(2)
display(decoupage)
print("Tailles :", len(donnees.y_train), "train,", len(donnees.y_val), "validation")
print("Méthode :", meta["parametres"]["decoupage"], "| graine :", meta["parametres"]["seed"])
print("Images de validation aussi présentes dans train :", meta["doublons"]["val_dans_train"])
""",
                ),
            ),
        ),
    ),
    Section(
        5,
        "Réduction de dimension par PCA",
        """
La PCA remplace les 2304 pixels, très corrélés entre eux, par un petit nombre de composantes classées par variance expliquée. Elle est ajustée sur le train seul. On regarde la variance conservée, les premières composantes affichées comme des images, et des visages reconstruits avec plusieurs nombres de composantes k. La variance expliquée ne dit pas si une composante aide à séparer les émotions : k est donc choisi ensuite par le macro-F1 de validation, parmi les valeurs du dernier tableau.
""",
        (
            (
                "variance expliquée et nombre de composantes nécessaires",
                (
                    """
exiger(preprocessing.dossier_cache(LIMITE) / "meta.json", script="run_preprocess.bat")
debut = time.perf_counter()
pca_complete = pca_analyse.creer_pca(None).fit(donnees.X_train)
print(f"PCA complète ajustée en {time.perf_counter() - debut:.1f} s")
cumul = pca_analyse.tableau_variance(pca_complete)["variance_cumulee"].to_numpy()
reperes = [k for k in pca_analyse.REPERES if k <= len(cumul)]
display(pca_analyse.figure_variance(cumul, reperes))
""",
                    """
pd.DataFrame(
    {
        "variance à conserver": [f"{100 * seuil:.0f} %" for seuil in pca_analyse.SEUILS],
        "composantes nécessaires": [pca_analyse.composantes_pour(cumul, s) for s in pca_analyse.SEUILS],
    }
).style.hide(axis="index")
""",
                ),
            ),
            (
                "composantes affichées en images et reconstructions",
                (
                    """
display(pca_analyse.figure_composantes(pca_complete))
""",
                    """
# Une image de validation par classe, reconstruite avec k composantes
display(pca_analyse.figure_reconstruction(pca_complete, donnees.X_val, donnees.y_val, reperes))
""",
                ),
            ),
            (
                "valeurs de k comparées",
                (
                    """
# Valeurs de k essayées à la section 7 : grille du sujet, puis extension
valeurs_k = [k for k in train.GRILLE_PCA + train.EXTENSION_PCA if k <= len(cumul)]
pd.DataFrame(
    {
        "k": valeurs_k,
        "origine": ["grille" if k in train.GRILLE_PCA else "extension" for k in valeurs_k],
        "variance conservée (%)": [round(100 * cumul[k - 1], 2) for k in valeurs_k],
        "dimension divisée par": [round(config.NB_PIXELS / k, 1) for k in valeurs_k],
    }
).style.hide(axis="index").format(precision=2)
""",
                ),
            ),
        ),
    ),
    Section(
        6,
        "Entraînement d'un premier modèle",
        """
On entraîne ici un modèle de référence, étape par étape : PCA à 200 composantes, puis régression logistique multinomiale avec C = 1 et le solveur `lbfgs`. C est l'inverse de la force de la régularisation L2 : plus il est petit, plus les poids sont contraints. Le modèle est mesuré sur la validation, jamais sur le test, et n'est pas enregistré dans MLflow.
""",
        (
            (
                "modèle de référence, convergence et scores de validation",
                (
                    """
exiger(preprocessing.dossier_cache(LIMITE) / "meta.json", script="run_preprocess.bat")
reference = train.Configuration(pca_components=200, C=1.0)

# 1. PCA ajustée sur train, puis appliquée à train et à la validation
debut = time.perf_counter()
pca = pca_analyse.creer_pca(reference.pca_components)
Z_train = pca.fit_transform(donnees.X_train)
Z_val = pca.transform(donnees.X_val)
print(f"PCA : {donnees.X_train.shape} -> {Z_train.shape} en {time.perf_counter() - debut:.1f} s")
""",
                    """
# 2. Régression logistique
classifieur = train.creer_classifieur(reference)
print(classifieur)
mesures = train.ajuster(classifieur, Z_train, donnees.y_train)
print(f"Durée : {mesures['fit_seconds']:.1f} s")
print(f"Itérations : {mesures['n_iter']} (maximum {train.MAX_ITER})")
print("Convergence :", "oui" if mesures["converged"] else "NON")
""",
                    """
# 3. Scores sur la validation, et sur train pour repérer le surapprentissage
predit_val = classifieur.predict(Z_val)
scores_val = train.metriques_validation(donnees.y_val, predit_val)
scores_train = train.metriques_train(donnees.y_train, classifieur.predict(Z_train))
display(
    pd.DataFrame(
        {
            "train": [scores_train["train_accuracy"], scores_train["train_macro_f1"]],
            "validation": [scores_val["val_accuracy"], scores_val["val_macro_f1"]],
        },
        index=["accuracy", "macro-F1"],
    )
)
print(
    classification_report(
        donnees.y_val, predit_val, labels=train.LABELS, target_names=NOMS, digits=4, zero_division=0
    )
)
""",
                    """
display(train.figure_confusion(donnees.y_val, predit_val, f"Validation - {reference.nom}"))
""",
                ),
            ),
        ),
    ),
    Section(
        7,
        "Optimisation des hyperparamètres",
        """
Plusieurs configurations sont comparées sur la même validation : la grille du sujet (k et C), des classes pondérées (`balanced`), puis une extension avec plus de composantes, une PCA blanchie et les pixels bruts sans PCA. Les résultats affichés ont été enregistrés par `scripts\\run_train.bat`, ou par la cellule suivante si `RECALCULER = True`.

**Règle de sélection** : parmi les configurations dont le macro-F1 de validation est à 0,003 au plus du meilleur, on retient la plus simple. On préfère dans l'ordre le moins de composantes (sans PCA = la plus complexe), le plus petit C, les classes non pondérées, puis la PCA non blanchie.
""",
        (
            (
                "tableau complet des configurations",
                (
                    """
# Entraînement seulement sur demande, réduit en mode rapide ; ce qui est déjà terminé est conservé
if RECALCULER:
    arguments = ["tout", "--reprendre"]
    if MODE_RAPIDE:  # sorties et base MLflow isolées à la section 0
        arguments += ["--limit-per-class", str(LIMITE)]
    train.executer(train.creer_parseur().parse_args(arguments))

fichier_grille = train.dossier_grille(LIMITE) / "resultats_grille.csv"
exiger(fichier_grille, train.chemin_meilleure_config(LIMITE), script="run_train.bat")
""",
                    """
# "none" est une valeur de class_weight, pas une donnée manquante
resultats = pd.read_csv(fichier_grille, keep_default_na=False, na_values=[""])
configuration_retenue, selection = train.lire_meilleure_config(LIMITE)
retenue = resultats[resultats["run_name"] == configuration_retenue.nom].iloc[0]
print(len(resultats), "configurations, de la meilleure à la moins bonne :\\n")
train.afficher_tableau(resultats)
""",
                ),
            ),
            (
                "influence de k, de C, du blanchiment et de la pondération",
                (
                    """
display(train.figure_synthese(train.tableau_synthese(resultats), retenue))
""",
                    """
# PCA simple, classes non pondérées : effet de k, puis effet de C
simples = resultats[
    (resultats["pca_components"] > 0) & ~resultats["whiten"] & (resultats["class_weight"] == "none")
]
figure, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True, layout="constrained")
axes_et_noms = (("pca_components", "C", "Nombre de composantes k"), ("C", "pca_components", "C (échelle log)"))
for axe, (abscisse, serie, titre) in zip(axes, axes_et_noms):
    groupes = list(simples.groupby(serie))
    couleurs = plt.cm.Blues(np.linspace(0.35, 1, len(groupes)))
    for couleur, (valeur, lignes) in zip(couleurs, groupes):
        lignes = lignes.sort_values(abscisse)
        nom = "k" if serie == "pca_components" else "C"
        axe.plot(lignes[abscisse], lignes["val_macro_f1"], "o-", color=couleur, label=f"{nom} = {valeur:g}")
    axe.set(xlabel=titre, ylabel="Macro-F1 de validation")
    axe.grid(alpha=0.25)
    axe.legend(fontsize=9)
axes[1].set_xscale("log")
plt.show()
""",
                    """
# Comparaisons deux à deux : un seul réglage change, les autres sont identiques
def comparer(colonne, valeur_a, valeur_b):
    cles = [c for c in ("pca_components", "C", "class_weight", "whiten") if c != colonne]
    a, b = (resultats[resultats[colonne] == v][[*cles, "val_macro_f1"]] for v in (valeur_a, valeur_b))
    return a.merge(b, on=cles, suffixes=("_a", "_b")).sort_values(cles, ignore_index=True)


def nommer(ligne):
    texte = f"k = {ligne.pca_components}" if ligne.pca_components else "sans PCA"
    return f"{texte}, C = {ligne.C:g}" + (", blanchie" if getattr(ligne, "whiten", False) else "")


figure, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
comparaisons = (
    ("PCA simple ou blanchie", comparer("whiten", False, True), "simple", "blanchie"),
    ("Classes pondérées ou non", comparer("class_weight", "none", "balanced"), "none", "balanced"),
)
for axe, (titre, paires, nom_a, nom_b) in zip(axes, comparaisons):
    axe.hlines(paires.index, paires["val_macro_f1_a"], paires["val_macro_f1_b"], color="#bbbbbb", lw=2)
    axe.plot(paires["val_macro_f1_a"], paires.index, "o", ms=13, mfc="none", mew=2, color=BLEU, label=nom_a)
    axe.plot(paires["val_macro_f1_b"], paires.index, "s", ms=8, color=ORANGE, label=nom_b)
    axe.set_yticks(paires.index, [nommer(ligne) for ligne in paires.itertuples()])
    axe.set(title=titre, xlabel="Macro-F1 de validation")
    axe.grid(axis="x", alpha=0.25)
    axe.legend()
plt.show()
""",
                ),
            ),
            (
                "règle de sélection et configuration retenue",
                (
                    """
candidats = train.candidats_tolerance(resultats)
print(f"Meilleur macro-F1 de validation : {resultats['val_macro_f1'].max():.4f}")
print(f"Candidats à {train.TOLERANCE} au plus du meilleur, le plus simple d'abord :\\n")
train.afficher_tableau(candidats)

print("\\nConfiguration retenue (meilleure_config.json) :", configuration_retenue.nom)
print("Identique au premier candidat :", candidats.iloc[0]["run_name"] == configuration_retenue.nom)
print("Au bord des valeurs essayées :", selection["selection"]["bords_de_grille"] or "non")
train.afficher_classes(retenue)
""",
                ),
            ),
        ),
    ),
    Section(
        8,
        "Suivi des expériences avec MLflow",
        """
Chaque configuration entraînée est un run MLflow : paramètres (k, C, solveur, itérations maximales...), métriques (accuracy, macro-F1, durée...) et artifacts (matrice de confusion et rapport de classification). Le tag `phase` indique l'étape (grille, desequilibre, extension, final, evaluation) et le tag `lot` la date du lancement, pour distinguer deux entraînements. Les runs `final` et `evaluation` n'ont pas de score de validation.

Pour comparer les runs dans l'interface web, lancer `scripts\\run_mlflow.bat` puis ouvrir http://127.0.0.1:5000. Cette section lit seulement la base du projet.
""",
        (
            (
                "organisation et comparaison des runs",
                (
                    """
uri = suivi.uri_suivi()
if uri.startswith("sqlite:///"):  # sinon MLflow créerait une base vide
    exiger(uri.removeprefix("sqlite:///"), script="run_train.bat")
mlflow.set_tracking_uri(uri)
experience = mlflow.get_experiment_by_name(suivi.nom_experience(LIMITE))
if experience is None:
    raise RuntimeError("Aucune expérience enregistrée : lancez d'abord scripts\\\\run_train.bat.")
runs = mlflow.search_runs([experience.experiment_id], order_by=["metrics.val_macro_f1 DESC"])
print(f"Expérience {experience.name} : {len(runs)} runs")
runs.groupby(["tags.phase", "tags.lot"]).size().rename("runs").reset_index()
""",
                    """
colonnes = {
    "tags.mlflow.runName": "run",
    "tags.phase": "phase",
    "params.pca_components": "k",
    "params.whiten": "blanchie",
    "params.C": "C",
    "params.class_weight": "poids",
    "params.solver": "solveur",
    "params.max_iter": "max_iter",
    "metrics.val_macro_f1": "macro-F1 val",
    "metrics.train_macro_f1": "macro-F1 train",
    "metrics.training_time": "durée (s)",
}
tableau = runs[list(colonnes)].rename(columns=colonnes).round(4)
with pd.option_context("display.max_rows", None):
    display(tableau.astype(object).where(tableau.notna(), "-"))
""",
                    """
# Captures de l'interface web, si elles existent
for capture in sorted((RACINE / "docs" / "captures").glob("mlflow_*.png")):
    print(capture.name)
    display(Image(filename=str(capture), width=950))
""",
                ),
            ),
        ),
    ),
    Section(
        9,
        "Évaluation finale",
        """
**Le jeu de test est évalué une seule fois**, avec le modèle final (configuration retenue, réentraînée sur train + validation). Si cette évaluation existe déjà, le notebook affiche les résultats enregistrés et ne la relance pas. Aucun réglage n'est modifié après cette mesure.

Trois jeux sont présentés : le test complet, le test sans les images déjà présentes dans `data/train`, et ces doublons seuls. Les intervalles de confiance à 95 % viennent d'un bootstrap.
""",
        (
            (
                "métriques globales et intervalles de confiance",
                (
                    """
dossier_test = config.dossier_sortie(config.EVALUATION_DIR, LIMITE) / "test"
fichier_metriques = dossier_test / "metriques_test.json"
description_modele = train.chemin_modele_final(LIMITE).with_suffix(".json")
if fichier_metriques.is_file():
    print("Évaluation déjà faite : affichage des résultats enregistrés.")
else:
    exiger(train.chemin_modele_final(LIMITE), description_modele, script="run_train.bat")
    evaluate.evaluer(LIMITE)  # première et unique évaluation de ce modèle

test = lire_json(fichier_metriques)
if description_modele.is_file() and lire_json(description_modele)["run_final"] != test["run_final"]:
    raise RuntimeError(
        "Les résultats enregistrés viennent d'un autre modèle final : lancez scripts\\\\run_evaluate.bat."
    )
print("Modèle :", test["configuration"], "| évalué le", test["date"])
""",
                    """
lignes = {"nb_images": "images"} | {nom: nom for nom in evaluate.METRIQUES_GLOBALES}
globales = pd.DataFrame(
    {evaluate.TITRES[jeu]: [bloc[nom] for nom in lignes] for jeu, bloc in test["jeux"].items()},
    index=lignes.values(),
)
display(globales.style.format("{:.4f}", na_rep="-").format("{:.0f}", subset=pd.IndexSlice[["images"], :]))

pd.DataFrame(
    [
        (evaluate.TITRES[jeu], nom, test["jeux"][jeu][nom], *test["jeux"][jeu]["ic95"][nom])
        for jeu in evaluate.JEUX_PRINCIPAUX
        for nom in ("accuracy", "macro_f1")
    ],
    columns=["jeu", "métrique", "valeur", "IC 95 % bas", "IC 95 % haut"],
)
""",
                ),
            ),
            (
                "résultats par classe et matrices de confusion",
                (
                    """
par_classe = pd.read_csv(dossier_test / "metriques_par_classe.csv")
for jeu, titre in evaluate.TITRES.items():
    print(titre)
    display(par_classe[par_classe["jeu"] == jeu].drop(columns=["jeu", "classe"]).set_index("nom"))
""",
                    """
for jeu, titre in evaluate.TITRES.items():
    print(f"=== {titre} ===")
    print((dossier_test / f"rapport_classification_{jeu}.txt").read_text(encoding="utf-8"))
""",
                    """
afficher_images(dossier_test, "matrice_confusion_complet.png", "matrice_confusion_sans_doublons.png")
""",
                ),
            ),
            (
                "comparaison entre validation et test",
                (
                    """
# Validation : modèle entraîné sur train ; test : modèle final réentraîné sur train + validation
validation, complet = test["validation"], test["jeux"]["complet"]
if validation is None:
    print("Métriques de validation indisponibles.")
else:
    noms = [nom for nom in evaluate.METRIQUES_GLOBALES if f"val_{nom}" in validation]
    lignes = [(nom, validation[f"val_{nom}"], complet[nom]) for nom in noms]
    for classe, nom in zip(CLASSES, NOMS):
        lignes.append((f"f1 {nom}", validation[f"val_f1_{classe}"], complet["par_classe"][classe]["f1"]))
    ecarts = pd.DataFrame(lignes, columns=["métrique", "validation", "test complet"])
    ecarts["écart"] = ecarts["validation"] - ecarts["test complet"]
    display(ecarts)
""",
                ),
            ),
        ),
    ),
    Section(
        10,
        "Analyse des erreurs",
        """
On cherche quelles émotions sont confondues entre elles, et on regarde des images bien et mal classées avec leur vraie classe et la classe prédite. On mesure aussi l'effet des images de test déjà vues à l'entraînement. Les tableaux et figures ont été enregistrés pendant l'unique évaluation : aucune image de test n'est relue ici.
""",
        (
            (
                "principales confusions et répartition des prédictions",
                (
                    """
exiger(
    *(dossier_test / nom for nom in ("confusions_complet.csv", "erreurs_confiantes.png")),
    script="run_evaluate.bat",
)
print("Confusions les plus fréquentes (test complet)")
display(pd.read_csv(dossier_test / "confusions_complet.csv").head(10))
print("Paires de classes confondues, dans les deux sens")
display(pd.read_csv(dossier_test / "paires_confondues_complet.csv").head(10))
""",
                    """
print("Matrice normalisée : % de chaque vraie classe (test complet)")
normalisee = pd.read_csv(dossier_test / "matrice_confusion_normalisee_complet.csv", index_col=0)
display((100 * normalisee).style.format("{:.1f}").background_gradient(cmap="Blues", vmin=0, vmax=100))
print("Répartition des prédictions (rapport > 1 : classe trop souvent prédite)")
display(pd.read_csv(dossier_test / "repartition_predictions_complet.csv"))
""",
                ),
            ),
            (
                "images bien et mal classées",
                (
                    """
afficher_images(dossier_test, "exemples_confusions.png", "erreurs_confiantes.png")
""",
                    """
afficher_images(dossier_test, "corrects_confiants.png")
""",
                ),
            ),
            (
                "effet des doublons entre test et entraînement",
                (
                    """
libelles = {
    "nb_doublons": "images de test déjà dans data/train",
    "accuracy_doublons": "accuracy sur ces doublons",
    "accuracy_sans_doublons": "accuracy sur le test sans doublons",
    "ecart": "écart entre les deux",
    "nb_concordants": "doublons de même label qu'une copie",
    "accuracy_concordants": "accuracy sur ces doublons concordants",
    "nb_contradictoires": "doublons de label différent de toutes leurs copies",
    "contradictoires_predits_comme_leur_copie": "dont prédits avec le label d'une copie",
}
valeurs = [test["doublons"][cle] for cle in libelles]
textes = ["-" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v) for v in valeurs]
pd.DataFrame({"mesure": libelles.values(), "valeur": textes}).style.hide(axis="index")
""",
                    """
display(pd.read_csv(dossier_test / "doublons_contradictoires.csv"))
afficher_images(dossier_test, "doublons_contradictoires.png")
""",
                ),
            ),
        ),
    ),
    Section(
        11,
        "Conclusion",
        """
Le tableau ci-dessous rassemble les chiffres clés, relus dans les fichiers JSON enregistrés par le pipeline : aucun nombre n'est recopié à la main.
""",
        (
            (
                "conclusion générale",
                (
                    """
exiger(train.chemin_meilleure_config(LIMITE), script="run_train.bat")
exiger(fichier_metriques, script="run_evaluate.bat")
selection = lire_json(train.chemin_meilleure_config(LIMITE))
test = lire_json(fichier_metriques)


def avec_intervalle(jeu, nom):
    bloc = test["jeux"][jeu]
    if bloc[nom] is None:
        return "-"
    bas, haut = bloc["ic95"][nom]
    return f"{bloc[nom]:.4f} [{bas:.4f} ; {haut:.4f}]"


parametres = selection["parametres"]
bilan = {
    "Configuration retenue": selection["mlflow"]["run_name"],
    "Composantes PCA": parametres["pca_components"] or "sans PCA",
    "C": f"{parametres['C']:g}",
    "Configurations comparées": selection["nb_runs_compares"],
    "Macro-F1 de validation": f"{selection['metriques_validation']['val_macro_f1']:.4f}",
    "Accuracy de validation": f"{selection['metriques_validation']['val_accuracy']:.4f}",
}
for jeu in evaluate.JEUX_PRINCIPAUX:
    for nom, titre in (("macro_f1", "Macro-F1"), ("accuracy", "Accuracy")):
        bilan[f"{titre}, {evaluate.TITRES[jeu].lower()} [IC 95 %]"] = avec_intervalle(jeu, nom)
pd.DataFrame({"mesure": bilan.keys(), "valeur": map(str, bilan.values())}).style.hide(axis="index")
""",
                ),
            ),
        ),
    ),
)


# --- Analyses ----------------------------------------------------------------


def lettre(rang: int) -> str:
    """Suffixe du bloc qui suit le groupe ``rang`` : "", "b", "c"..."""
    return "" if rang == 0 else chr(ord("a") + rang)


def modele_analyses() -> str:
    """Contenu initial de analyses.md : mode d'emploi et 11 titres."""
    lignes = [
        "<!--",
        "Textes d'interprétation du notebook, insérés par scripts/build_notebook.py.",
        "Un bloc par titre ANALYSE_n ; les sous-blocs (ANALYSE_5b...) sont facultatifs.",
        "Ce commentaire, placé avant le premier titre, n'apparaît pas dans le notebook.",
        "Après modification : scripts\\run_notebook.bat --executer",
        "",
        "Chaque bloc est placé juste après les cellules indiquées :",
    ]
    for section in SECTIONS:
        for rang, (description, _) in enumerate(section.groupes):
            lignes.append(f"  ANALYSE_{section.numero}{lettre(rang)} : {description}")
    lignes += ["-->", ""]
    for section in SECTIONS:
        lignes += [f"## ANALYSE_{section.numero}", "", A_REDIGER, ""]
    return "\n".join(lignes)


def lire_analyses(chemin: Path) -> dict[tuple[int, str], str]:
    """Blocs rédigés, par (section, lettre) ; les blocs vides sont omis."""
    texte = chemin.read_text(encoding="utf-8-sig")  # accepte le BOM du Bloc-notes
    titres = list(TITRE_BLOC.finditer(texte))
    debuts = {titre.start() for titre in titres}
    for suspect in TITRE_SUSPECT.finditer(texte):
        if suspect.start() not in debuts:
            raise ValueError(
                f"{chemin.name} : titre mal écrit « {suspect.group().strip()} » "
                "(attendu : ## ANALYSE_5 ou ## ANALYSE_5b)."
            )
    blocs: dict[tuple[int, str], str] = {}
    fins = [titre.start() for titre in titres[1:]] + [len(texte)]
    for titre, fin in zip(titres, fins):
        cle = (int(titre.group(1)), titre.group(2))
        nom = f"ANALYSE_{cle[0]}{cle[1]}"
        if cle in blocs:
            raise ValueError(f"{chemin.name} : le bloc {nom} est présent deux fois.")
        if not 1 <= cle[0] <= len(SECTIONS):
            raise ValueError(f"{chemin.name} : {nom} ne correspond à aucune section.")
        blocs[cle] = texte[titre.end() : fin].strip()
    attente = {"", A_REDIGER.lower(), "à rédiger"}
    return {cle: bloc for cle, bloc in blocs.items() if bloc.rstrip(".").lower() not in attente}


# --- Notebook ----------------------------------------------------------------


def cellules_configuration() -> list:
    """Titre, sommaire et cellules de configuration."""
    sommaire = [
        "# Classification d'émotions faciales (FER2013)",
        "",
        "PyTorch, PCA, régression logistique multinomiale et suivi MLflow.",
        "",
        "**Sommaire**",
        "",
        "- [0. Configuration](#section-0)",
        *(f"- [{s.numero}. {s.titre}](#section-{s.numero})" for s in SECTIONS),
        "",
        "*Notebook généré par `scripts/build_notebook.py` : modifier ce script ou "
        "`notebooks/analyses.md`, pas le notebook.*",
    ]
    titre = '<a id="section-0"></a>\n## 0. Configuration\n\n'
    cellules = [
        new_markdown_cell("\n".join(sommaire), id="sommaire"),
        new_markdown_cell(titre + INTRO_CONFIGURATION.strip(), id="s0-intro"),
    ]
    cellules += [
        new_code_cell(code.strip(), id=f"s0-code-{i}")
        for i, code in enumerate(CONFIGURATION, start=1)
    ]
    return cellules


def cellules_section(section: Section, blocs: dict[tuple[int, str], str]) -> list:
    """Introduction, code et analyses d'une section."""
    n = section.numero
    titre = f'<a id="section-{n}"></a>\n## {n}. {section.titre}\n\n'
    cellules = [new_markdown_cell(titre + section.intro.strip(), id=f"s{n}-intro")]

    def ajouter_analyse(suffixe: str, texte: str) -> None:
        cellules.append(new_markdown_cell(texte, id=f"s{n}-analyse-{suffixe or 'a'}"))

    numero_code = 0
    places = []
    for rang, (_, codes) in enumerate(section.groupes):
        for code in codes:
            numero_code += 1
            cellules.append(new_code_cell(code.strip(), id=f"s{n}-code-{numero_code}"))
        suffixe = lettre(rang)
        places.append(suffixe)
        if (n, suffixe) in blocs:
            ajouter_analyse(suffixe, blocs[n, suffixe])
        elif not suffixe:
            ajouter_analyse(suffixe, f"> **{A_REDIGER} (ANALYSE_{n})**")
    for numero, suffixe in sorted(blocs):  # sous-blocs sans groupe correspondant
        if numero == n and suffixe not in places:
            ajouter_analyse(suffixe, blocs[numero, suffixe])
    return cellules


def construire(blocs: dict[tuple[int, str], str]) -> nbformat.NotebookNode:
    """Assemble le notebook, sans sorties, avec des identifiants fixes."""
    cellules = cellules_configuration()
    for section in SECTIONS:
        cellules += cellules_section(section, blocs)
    notebook = new_notebook(
        cells=cellules,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
    )
    nbformat.validate(notebook)
    return notebook


def main() -> int:
    """Point d'entrée : 0 = notebook généré, 1 = erreur."""
    parser = argparse.ArgumentParser(description="Génère le notebook du projet.")
    parser.add_argument("--sortie", type=Path, default=NOTEBOOK, metavar="FICHIER")
    parser.add_argument("--analyses", type=Path, default=ANALYSES, metavar="FICHIER")
    args = parser.parse_args()
    try:
        if not args.analyses.exists():
            args.analyses.write_text(modele_analyses(), encoding="utf-8", newline="\n")
            print(f"Créé : {args.analyses}")
        blocs = lire_analyses(args.analyses)
        texte = nbformat.writes(construire(blocs)) + "\n"
        args.sortie.parent.mkdir(parents=True, exist_ok=True)
        args.sortie.write_text(texte, encoding="utf-8", newline="\n")
    except (OSError, ValueError) as erreur:
        print(f"[ERREUR] {erreur}", file=sys.stderr)
        return 1
    manquants = [f"ANALYSE_{s.numero}" for s in SECTIONS if (s.numero, "") not in blocs]
    print(f"Notebook généré, sans sorties : {args.sortie}")
    if manquants:
        print(f"Analyses à rédiger : {', '.join(manquants)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
