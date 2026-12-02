"""Repérage des images en double dans FER2013.

Seuls les doublons EXACTS (mêmes pixels, un à un) sont traités. Les
quasi-doublons (recadrage, luminosité, compression...) sont hors périmètre.

Rien n'est supprimé ici : les empreintes servent à garder les copies d'une
image du même côté du découpage train/val, et à signaler les images de test
déjà présentes dans train ou val.
"""

import hashlib

import numpy as np

from fer2013 import config


def empreintes(X_uint8: np.ndarray) -> np.ndarray:
    """Renvoie une empreinte par image (ligne) : blake2b 16 octets, en hexa.

    L'hexadécimal évite les octets nuls finaux, que NumPy supprime à la
    lecture des chaînes de type ``S``.
    """
    if X_uint8.dtype != np.uint8:
        raise TypeError(f"Pixels uint8 attendus, reçu : {X_uint8.dtype}")
    return np.array(
        [hashlib.blake2b(x.tobytes(), digest_size=16).hexdigest() for x in X_uint8],
        dtype="S32",
    )


def numeroter_groupes(hachages: np.ndarray) -> np.ndarray:
    """Donne un numéro de groupe par image ; images identiques = même numéro."""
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
    """Booléen par image de test : True si elle existe aussi dans train ou val."""
    return np.isin(h_test, np.concatenate((h_train, h_val)))


def analyser_doublons(
    h_train: np.ndarray,
    y_train: np.ndarray,
    h_val: np.ndarray,
    y_val: np.ndarray,
    h_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Résume les doublons à partir des empreintes et labels des trois jeux.

    - ``data_train`` : groupes de copies dans data/train entier (train + val) ;
    - ``val_dans_train`` : images de val présentes dans train (0 attendu) ;
    - ``test_dans_train_val`` : images de test présentes dans train ou val ;
    - ``test_dans_test`` : images de test ayant au moins une copie dans le test
      (toutes les copies sont comptées).
    """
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
