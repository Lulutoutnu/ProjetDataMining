"""Chargement des données et découpage train / validation / test.

Le jeu Oxford-IIIT Pet fournit un découpage officiel (trainval.txt et test.txt).
Le jeu de test officiel n'est jamais utilisé avant l'évaluation finale.
La validation est tirée du trainval, de façon stratifiée par race.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Racine du dépôt : ce fichier est dans src/
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
TRIMAPS_DIR = ANNOTATIONS_DIR / "trimaps"
SEED = 42


def read_split_file(path: Path) -> pd.DataFrame:
    """Lit trainval.txt ou test.txt.

    Colonnes du fichier : nom de l'image, id de classe (1 à 37),
    espèce (1 = chat, 2 = chien), id de race dans l'espèce.
    """
    cols = ["image", "class_id", "species", "breed_id"]
    return pd.read_csv(path, sep=" ", comment="#", names=cols)


def make_splits(annotations_dir: Path = ANNOTATIONS_DIR, val_size: float = 0.2):
    """Retourne trois DataFrames : train, val, test.

    TODO (équipe) : justifier val_size dans le rapport et vérifier
    qu'aucune image n'apparaît dans deux jeux.
    """
    trainval = read_split_file(annotations_dir / "trainval.txt")
    test = read_split_file(annotations_dir / "test.txt")
    train, val = train_test_split(
        trainval,
        test_size=val_size,
        stratify=trainval["class_id"],
        random_state=SEED,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test