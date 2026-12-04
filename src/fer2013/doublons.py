"""Repérage des images en double exact (mêmes pixels) dans FER2013.

Rien n'est supprimé : les empreintes gardent les copies du même côté du découpage
train/val et signalent les images de test déjà présentes dans train ou val.
"""

import hashlib

import numpy as np

from fer2013 import config


def empreintes(X_uint8: np.ndarray) -> np.ndarray:
    """Empreinte blake2b par image, en hexa car NumPy supprime les octets nuls finaux."""
    if X_uint8.dtype != np.uint8:
        raise TypeError(f"Pixels uint8 attendus, reçu : {X_uint8.dtype}")
    return np.array(
        [hashlib.blake2b(x.tobytes(), digest_size=16).hexdigest() for x in X_uint8],
        dtype="S32",
    )


def numeroter_groupes(hachages: np.ndarray) -> np.ndarray:
    """Un numéro de groupe par image ; images identiques = même numéro."""
    return np.unique(hachages, return_inverse=True)[1]


def _analyser_groupes(hachages: np.ndarray, y: np.ndarray) -> dict[str, int]:
    """Compte les groupes de copies et ceux dont les labels se contredisent."""
    groupes = numeroter_groupes(hachages)
    tailles = np.bincount(groupes)
    couples = np.unique(np.column_stack((groupes, y)), axis=0)
    labels_distincts = np.bincount(couples[:, 0])
    en_double = tailles > 1
    contradictoires = labels_distincts > 1
    return {
        "groupes": int(en_double.sum()),
        "images": int(tailles[en_double].sum()),
        "groupes_labels_contradictoires": int(contradictoires.sum()),
        "images_labels_contradictoires": int(tailles[contradictoires].sum()),
    }


def reperer_test_en_double(
    h_train: np.ndarray, h_val: np.ndarray, h_test: np.ndarray
) -> np.ndarray:
    """True pour chaque image de test présente aussi dans train ou val."""
    return np.isin(h_test, np.concatenate((h_train, h_val)))


def analyser_doublons(
    h_train: np.ndarray,
    y_train: np.ndarray,
    h_val: np.ndarray,
    y_val: np.ndarray,
    h_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Résume les doublons dans et entre les jeux (``val_dans_train`` doit valoir 0)."""
    en_double = reperer_test_en_double(h_train, h_val, h_test)
    return {
        "data_train": _analyser_groupes(
            np.concatenate((h_train, h_val)), np.concatenate((y_train, y_val))
        ),
        "val_dans_train": int(np.isin(h_val, h_train).sum()),
        "test_dans_train_val": {
            "total": int(en_double.sum()),
            "par_classe": {
                classe: int(np.count_nonzero(en_double & (y_test == label)))
                for classe, label in config.CLASSE_VERS_LABEL.items()
            },
        },
        "test_dans_test": _analyser_groupes(h_test, y_test)["images"],
    }
