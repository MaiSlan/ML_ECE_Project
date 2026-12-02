"""Chargement et prétraitement de FER2013 avec PyTorch.

Étapes : images -> niveaux de gris 48x48 -> tenseurs uint8 -> vecteurs de
2304 pixels -> découpage train/val stratifié par groupes de doublons (des
images identiques restent dans le même jeu) -> cache .npy sur disque.
La normalisation dans [0, 1] est faite à la lecture du cache (``normaliser``).

Usage : python -m fer2013.preprocessing [--limit-per-class N] [--force]
"""

import argparse
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import PIL
import sklearn
import torch
import torchvision
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from fer2013 import config
from fer2013.doublons import (
    analyser_doublons,
    empreintes,
    numeroter_groupes,
    reperer_test_en_double,
)

TAILLE_LOT = 512
SPLITS = ("train", "val", "test")
# À incrémenter si le contenu du cache change à paramètres identiques.
VERSION_CACHE = 2
METHODE_DECOUPAGE = "StratifiedGroupKFold, groupes = doublons exacts, pli 0"


@dataclass
class Donnees:
    """Les trois jeux : X en float32 dans [0, 1], y en int64.

    ``test_en_double`` (booléen, une valeur par image de test) vaut True si
    l'image existe aussi dans train ou val. Ce champ est informatif : il sert
    à présenter les métriques finales avec et sans doublons, jamais à
    l'apprentissage ni au choix du modèle.

    Les trois champs du test valent None si le test n'a pas été chargé.
    """

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray | None = None
    y_test: np.ndarray | None = None
    test_en_double: np.ndarray | None = None


# --- Lecture des images ------------------------------------------------------


def _ouvrir_image(chemin: str) -> Image.Image:
    """Ouvre une image sans la convertir en RGB (défaut de torchvision).

    Le passage gris -> RGB -> gris serait inutile et coûteux.
    """
    with open(chemin, "rb") as fichier:
        image = Image.open(fichier)
        image.load()
    return image


def creer_transformations() -> transforms.Compose:
    """Niveaux de gris, 48x48, tenseur uint8 (1, 48, 48)."""
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((config.TAILLE_IMAGE, config.TAILLE_IMAGE)),
            transforms.PILToTensor(),
        ]
    )


class FER2013Dataset(ImageFolder):
    """ImageFolder dont les labels suivent la numérotation du sujet."""

    def __init__(self, dossier: Path):
        if not Path(dossier).is_dir():
            raise FileNotFoundError(f"Dossier d'images introuvable : {dossier}")
        super().__init__(
            str(dossier), transform=creer_transformations(), loader=_ouvrir_image
        )

    def find_classes(self, directory):
        """Vérifie les dossiers et renvoie les classes avec leur label."""
        attendues = set(config.CLASSE_VERS_LABEL)
        presentes = {d.name for d in Path(directory).iterdir() if d.is_dir()}
        if inattendues := sorted(presentes - attendues):
            raise ValueError(
                f"Dossier de classe inattendu dans {directory} : "
                f"{', '.join(inattendues)} (attendus : {', '.join(sorted(attendues))})"
            )
        if manquantes := sorted(attendues - presentes):
            raise FileNotFoundError(
                f"Dossier de classe manquant dans {directory} : {', '.join(manquantes)}"
            )
        classes = sorted(attendues, key=config.CLASSE_VERS_LABEL.get)
        return classes, dict(config.CLASSE_VERS_LABEL)


def indices_par_classe(labels: np.ndarray, limite: int, seed: int) -> np.ndarray:
    """Tire au plus ``limite`` indices par classe, de façon reproductible."""
    rng = np.random.default_rng(seed)
    choisis = []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        if len(indices) > limite:
            indices = rng.choice(indices, size=limite, replace=False)
        choisis.append(indices)
    return np.sort(np.concatenate(choisis))


def aplatir(images: torch.Tensor) -> torch.Tensor:
    """Transforme un lot (N, 1, 48, 48) en vecteurs (N, 2304)."""
    return images.flatten(start_dim=1)


def images_vers_tableaux(dataset: Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Lit un dataset par lots ; renvoie X uint8 (N, 2304) et y int64 (N,)."""
    # num_workers=0 : sous Windows, chaque worker relance un Python complet.
    chargeur = DataLoader(dataset, batch_size=TAILLE_LOT, shuffle=False, num_workers=0)
    X = np.empty((len(dataset), config.NB_PIXELS), dtype=np.uint8)
    y = np.empty(len(dataset), dtype=np.int64)
    debut = 0
    for images, labels in chargeur:
        fin = debut + len(labels)
        X[debut:fin] = aplatir(images).numpy()
        y[debut:fin] = labels.numpy()
        debut = fin
    return X, y


def charger_dossier(
    dossier: Path, limit_per_class: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Lit un dossier de classes, éventuellement sous-échantillonné."""
    dataset = FER2013Dataset(dossier)
    if limit_per_class is not None:
        indices = indices_par_classe(
            np.asarray(dataset.targets), limit_per_class, config.SEED
        )
        dataset = Subset(dataset, indices.tolist())
    print(f"Lecture de {len(dataset)} images : {dossier}", flush=True)
    return images_vers_tableaux(dataset)


# --- Transformations des tableaux --------------------------------------------


def normaliser(X: np.ndarray) -> np.ndarray:
    """Convertit des pixels uint8 [0, 255] en float32 [0, 1]."""
    X = X.astype(np.float32)
    X /= 255.0  # sur place, pour ne pas doubler la mémoire
    return X


def separer_train_val(
    y: np.ndarray, groupes: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Renvoie les indices train et val d'un découpage stratifié par groupes.

    Un groupe (images identiques) n'est jamais partagé entre les deux jeux.
    La validation est le premier pli : environ 1/NB_PLIS_VAL des images.
    Une erreur est levée si une classe est absente de l'un des deux jeux, ce
    qui ne peut arriver que sur un très petit échantillon.
    """
    decoupage = StratifiedGroupKFold(
        n_splits=config.NB_PLIS_VAL, shuffle=True, random_state=seed
    )
    idx_train, idx_val = next(decoupage.split(np.zeros(len(y)), y, groupes))
    if not set(y) == set(y[idx_train]) == set(y[idx_val]):
        raise ValueError(
            f"Pas assez d'images ({len(y)}) pour avoir toutes les classes en "
            "train et en validation : augmentez --limit-per-class."
        )
    # Les indices des plis suivent l'ordre des dossiers, donc des classes :
    # on les mélange pour que les lignes ne soient pas triées par label.
    rng = np.random.default_rng(seed)
    return rng.permutation(idx_train), rng.permutation(idx_val)


# --- Cache -------------------------------------------------------------------


def dossier_cache(limit_per_class: int | None = None) -> Path:
    """Dossier du cache ; les caches réduits ont leur propre sous-dossier."""
    if limit_per_class is None:
        return config.PROCESSED_DIR
    return config.PROCESSED_DIR / f"limit_{limit_per_class}"


def parametres_cache(limit_per_class: int | None) -> dict:
    """Paramètres qui doivent être identiques pour réutiliser un cache."""
    return {
        "version_cache": VERSION_CACHE,
        "classes": config.CLASSE_VERS_LABEL,
        "seed": config.SEED,
        "decoupage": METHODE_DECOUPAGE,
        "nb_plis_val": config.NB_PLIS_VAL,
        "taille_image": config.TAILLE_IMAGE,
        "limit_per_class": limit_per_class,
    }


def cache_valide(dossier: Path, limit_per_class: int | None) -> bool:
    """Indique si le cache est complet et correspond aux paramètres."""
    try:
        meta = json.loads((dossier / "meta.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    fichiers = [f"{axe}_{split}.npy" for axe in "Xy" for split in SPLITS]
    fichiers.append("test_en_double.npy")
    return meta.get("parametres") == parametres_cache(limit_per_class) and all(
        (dossier / fichier).is_file() for fichier in fichiers
    )


def compter_par_classe(y: np.ndarray) -> dict[str, int]:
    """Nombre d'images par classe, dans l'ordre des labels."""
    return {
        classe: int(np.count_nonzero(y == label))
        for classe, label in config.CLASSE_VERS_LABEL.items()
    }


def ecrire_cache(
    dossier: Path,
    jeux: dict[str, tuple[np.ndarray, np.ndarray]],
    test_en_double: np.ndarray,
    doublons: dict,
    limit_per_class: int | None,
) -> None:
    """Écrit les .npy puis meta.json.

    meta.json est supprimé au début et réécrit en dernier : un cache
    interrompu en cours d'écriture n'est donc jamais considéré comme valide.
    """
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "meta.json").unlink(missing_ok=True)
    for split, (X, y) in jeux.items():
        np.save(dossier / f"X_{split}.npy", X)
        np.save(dossier / f"y_{split}.npy", y)
    np.save(dossier / "test_en_double.npy", test_en_double)
    meta = {
        "parametres": parametres_cache(limit_per_class),
        "tailles": {split: len(y) for split, (_, y) in jeux.items()},
        "effectifs": {split: compter_par_classe(y) for split, (_, y) in jeux.items()},
        "doublons": doublons,
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "Pillow": PIL.__version__,
        },
        "date_creation": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (dossier / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# --- Fonctions publiques -----------------------------------------------------


def preparer_donnees(limit_per_class: int | None = None, force: bool = False) -> Path:
    """Construit le cache si nécessaire et renvoie son dossier.

    ``limit_per_class`` garde au plus N images par classe dans data/train
    (avant le découpage train/val) et dans data/test. Le minimum est
    NB_PLIS_VAL, pour pouvoir placer chaque classe dans chaque pli. Sur un
    cache réduit, les doublons sont cherchés parmi les seules images tirées :
    leurs nombres ne sont pas représentatifs du jeu complet.
    """
    if limit_per_class is not None and limit_per_class < config.NB_PLIS_VAL:
        raise ValueError(
            f"--limit-per-class doit être au moins égal à {config.NB_PLIS_VAL} "
            "(une image par classe et par pli)."
        )
    dossier = dossier_cache(limit_per_class)
    if not force and cache_valide(dossier, limit_per_class):
        print(f"Cache réutilisé : {dossier}")
        return dossier

    X, y = charger_dossier(config.DATA_DIR / "train", limit_per_class)
    h = empreintes(X)
    idx_train, idx_val = separer_train_val(y, numeroter_groupes(h), config.SEED)
    # Le jeu de test est seulement lu, converti et comparé aux autres jeux :
    # rien n'est ajusté dessus et aucune image n'en est retirée.
    jeux = {
        "train": (X[idx_train], y[idx_train]),
        "val": (X[idx_val], y[idx_val]),
        "test": charger_dossier(config.DATA_DIR / "test", limit_per_class),
    }
    h_train, h_val, h_test = h[idx_train], h[idx_val], empreintes(jeux["test"][0])
    test_en_double = reperer_test_en_double(h_train, h_val, h_test)
    doublons = analyser_doublons(
        h_train, jeux["train"][1], h_val, jeux["val"][1], h_test, jeux["test"][1]
    )
    ecrire_cache(dossier, jeux, test_en_double, doublons, limit_per_class)
    print(f"Cache créé : {dossier}")
    return dossier


def charger_donnees(
    limit_per_class: int | None = None, inclure_test: bool = True
) -> Donnees:
    """Lit le cache : X normalisés dans [0, 1], y et ``test_en_double``.

    Avec ``inclure_test=False``, aucun fichier du jeu de test n'est ouvert :
    c'est le mode obligatoire pour tout le code d'apprentissage et de sélection.
    """
    dossier = dossier_cache(limit_per_class)
    if not cache_valide(dossier, limit_per_class):
        raise FileNotFoundError(
            f"Cache absent ou périmé : {dossier}. "
            "Lancez d'abord scripts\\run_preprocess.bat (ou preparer_donnees())."
        )
    tableaux = {}
    for split in SPLITS if inclure_test else ("train", "val"):
        tableaux[f"X_{split}"] = normaliser(np.load(dossier / f"X_{split}.npy"))
        tableaux[f"y_{split}"] = np.load(dossier / f"y_{split}.npy")
    if inclure_test:
        tableaux["test_en_double"] = np.load(dossier / "test_en_double.npy")
    return Donnees(**tableaux)


# --- Ligne de commande -------------------------------------------------------


def afficher_doublons(doublons: dict) -> None:
    """Affiche le bilan des doublons exacts (nombres seulement)."""
    train = doublons["data_train"]
    nb_test = doublons["test_dans_train_val"]["total"]
    print("\nDoublons exacts (images identiques au pixel près) :")
    print(f"  data/train : {train['groupes']} groupes, {train['images']} images")
    print(
        f"  dont labels contradictoires : {train['groupes_labels_contradictoires']} "
        f"groupes, {train['images_labels_contradictoires']} images"
    )
    print(f"  images de val présentes dans train : {doublons['val_dans_train']}")
    print(f"  images de test présentes dans train ou val : {nb_test}")
    print(f"  images de test en double dans le test : {doublons['test_dans_test']}")


def afficher_resume(dossier: Path) -> None:
    """Affiche les effectifs par classe et les doublons depuis meta.json."""
    meta = json.loads((dossier / "meta.json").read_text(encoding="utf-8"))
    print(f"\n{'label':>5}  {'classe':<10}" + "".join(f"{s:>8}" for s in SPLITS))
    for classe, label in config.CLASSE_VERS_LABEL.items():
        valeurs = "".join(f"{meta['effectifs'][s][classe]:>8}" for s in SPLITS)
        print(f"{label:>5}  {classe:<10}{valeurs}")
    totaux = "".join(f"{meta['tailles'][s]:>8}" for s in SPLITS)
    print(f"{'':>5}  {'total':<10}{totaux}")
    afficher_doublons(meta["doublons"])


def main() -> int:
    """Point d'entrée : renvoie 0 si le cache est prêt, 1 en cas d'erreur."""
    parser = argparse.ArgumentParser(
        prog="python -m fer2013.preprocessing",
        description="Prépare FER2013 : images vers tableaux NumPy en cache.",
    )
    parser.add_argument(
        "--limit-per-class",
        type=int,
        metavar="N",
        help="garde au plus N images par classe (essai rapide, cache séparé, "
        f"minimum {config.NB_PLIS_VAL})",
    )
    parser.add_argument(
        "--force", action="store_true", help="reconstruit le cache même s'il est valide"
    )
    args = parser.parse_args()

    debut = time.perf_counter()
    try:
        dossier = preparer_donnees(args.limit_per_class, args.force)
    except (OSError, ValueError) as erreur:
        print(f"[ERREUR] {erreur}", file=sys.stderr)
        return 1
    afficher_resume(dossier)
    print(f"\nTerminé en {time.perf_counter() - debut:.1f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
