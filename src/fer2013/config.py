"""Configuration commune du pipeline : emplacements, constantes et classes.

Les emplacements se règlent par variables d'environnement, lues à l'import et
relatives à la racine. FER2013_RUN_DIR déplace toutes les sorties ; les variables
propres à un dossier restent prioritaires.
"""

import os
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]


def _chemin(variable: str, defaut: Path) -> Path:
    """Lit un chemin dans l'environnement (variable vide = absente)."""
    return RACINE / (os.environ.get(variable) or defaut)


DATA_DIR = _chemin("FER2013_DATA_DIR", Path("data"))
RUN_DIR = _chemin("FER2013_RUN_DIR", Path())  # la racine du projet par défaut
PROCESSED_DIR = _chemin(
    "FER2013_PROCESSED_DIR",
    (RUN_DIR if os.environ.get("FER2013_RUN_DIR") else DATA_DIR) / "processed",
)
MODELS_DIR = _chemin("FER2013_MODELS_DIR", RUN_DIR / "models")
EVALUATION_DIR = _chemin("FER2013_EVALUATION_DIR", RUN_DIR / "evaluation")
MLARTIFACTS_DIR = _chemin("FER2013_MLARTIFACTS_DIR", RUN_DIR / "mlartifacts")


def dossier_sortie(base: Path, limit_per_class: int | None) -> Path:
    """Dossier de sortie ; les essais réduits (smoke) vont dans ``smoke``."""
    return base if limit_per_class is None else base / "smoke"


SEED = 42
# Validation = 1 pli sur 10 de data/train.
NB_PLIS_VAL = 10
TAILLE_IMAGE = 48
NB_PIXELS = TAILLE_IMAGE * TAILLE_IMAGE  # 2304

# Numérotation imposée par le sujet, différente de l'ordre alphabétique de torchvision.
CLASSE_VERS_LABEL = {
    "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "sad": 4,
    "surprise": 5,
    "neutral": 6,
}
LABEL_VERS_NOM = {
    0: "colère",
    1: "dégoût",
    2: "peur",
    3: "joie",
    4: "tristesse",
    5: "surprise",
    6: "neutre",
}
