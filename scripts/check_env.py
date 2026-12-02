"""Vérifie l'environnement Python et la présence du dataset FER2013.

Usage : python scripts/check_env.py
Code de sortie :
    0  tout est correct
    1  problème de Python ou de bibliothèque
    2  Python et bibliothèques corrects, mais dataset absent ou incomplet

L'emplacement des données vient de la variable d'environnement
FER2013_DATA_DIR (par défaut "data"). Un chemin relatif est interprété
par rapport à la racine du projet.
"""

import importlib
import os
import platform
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
VERSION_MIN = (3, 10)
VERSION_MAX_TESTEE = (3, 13)
MODULES = (
    "torch",
    "torchvision",
    "sklearn",
    "mlflow",
    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
    "PIL",
    "joblib",
)
SPLITS = ("train", "test")
CLASSES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
EXTENSIONS = {".jpg", ".jpeg", ".png"}
URL_DATASET = "https://www.kaggle.com/datasets/msambare/fer2013"


def dossier_donnees() -> Path:
    """Renvoie le dossier des données (FER2013_DATA_DIR ou "data")."""
    # "or" : une variable définie mais vide équivaut à une variable absente.
    # L'opérateur "/" conserve tel quel un chemin déjà absolu.
    return RACINE / (os.environ.get("FER2013_DATA_DIR") or "data")


def verifier_python() -> bool:
    """Affiche la version de Python et contrôle qu'elle est supportée."""
    print(f"Python {platform.python_version()} ({platform.architecture()[0]})")
    print(f"  Exécutable : {sys.executable}")
    if sys.version_info[:2] < VERSION_MIN:
        print("  [ERREUR] Python 3.10 ou plus récent est requis.")
        return False
    if sys.version_info[:2] > VERSION_MAX_TESTEE:
        print("  [ATTENTION] Version non testée (supportées : 3.10 à 3.13).")
    return True


def verifier_modules() -> bool:
    """Importe chaque bibliothèque et affiche sa version."""
    print("\nBibliothèques :")
    ok = True
    for nom in MODULES:
        try:
            module = importlib.import_module(nom)
        except Exception as erreur:  # une DLL manquante lève OSError
            print(f"  [ERREUR] {nom:<12} {type(erreur).__name__} : {erreur}")
            ok = False
        else:
            print(f"  [OK]     {nom:<12} {getattr(module, '__version__', '?')}")
    return ok


def compter_images(dossier: Path) -> int:
    """Compte les fichiers image placés directement dans un dossier."""
    return sum(1 for f in dossier.iterdir() if f.suffix.lower() in EXTENSIONS)


def verifier_donnees(donnees: Path) -> bool:
    """Contrôle les 7 classes de chaque split et affiche les effectifs."""
    print(f"\nDonnées : {donnees}")
    ok = True
    effectifs = {}
    for split in SPLITS:
        for classe in CLASSES:
            dossier = donnees / split / classe
            if not dossier.is_dir():
                print(f"  [ERREUR] Dossier manquant : {dossier}")
                ok = False
                continue
            nombre = compter_images(dossier)
            effectifs[split, classe] = nombre
            if nombre == 0:
                print(f"  [ERREUR] Aucune image dans : {dossier}")
                ok = False

    if effectifs:
        print(f"  {'classe':<10}" + "".join(f"{s:>8}" for s in SPLITS))
        for classe in CLASSES:
            valeurs = (effectifs.get((s, classe), "-") for s in SPLITS)
            print(f"  {classe:<10}" + "".join(f"{v:>8}" for v in valeurs))
        totaux = [
            sum(n for (s, _), n in effectifs.items() if s == split)
            for split in SPLITS
        ]
        print(f"  {'total':<10}" + "".join(f"{t:>8}" for t in totaux))

    if not ok:
        print(f"  Dataset à télécharger : {URL_DATASET}")
        print("  Arborescence attendue : train/<classe> et test/<classe>")
        print("  Autre emplacement possible via la variable FER2013_DATA_DIR.")
    return ok


def main() -> int:
    """Lance tous les contrôles et renvoie le code de sortie."""
    # Évite un plantage si la sortie redirigée ne sait pas coder un caractère.
    sys.stdout.reconfigure(errors="replace")
    python_ok = verifier_python()
    modules_ok = verifier_modules()
    donnees_ok = verifier_donnees(dossier_donnees())
    if not (python_ok and modules_ok):
        print("\nEnvironnement incomplet : voir les lignes [ERREUR] ci-dessus.")
        return 1
    if not donnees_ok:
        print("\nPython et bibliothèques prêts, mais dataset absent ou incomplet.")
        return 2
    print("\nEnvironnement prêt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
