"""Vérifications de augment.py et features_pixel.py sur de vraies images.

Lancer depuis la racine du dépôt :  python -m pytest tests -q
"""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.augment import get_eval_transforms, get_train_transforms
from src.config import IMAGE_SIZE
from src.features_pixel import FEATURE_NAMES, pixel_features

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "images"
TRIMAPS = ROOT / "data" / "annotations" / "trimaps"
NAMES = ["Abyssinian_1", "yorkshire_terrier_93", "Bengal_104"]


def load(name):
    image = np.array(Image.open(IMAGES / f"{name}.jpg").convert("RGB"))
    mask = np.array(Image.open(TRIMAPS / f"{name}.png"))
    return image, mask


@pytest.mark.parametrize("name", NAMES)
def test_eval_shapes_and_mask_values(name):
    image, mask = load(name)
    out = get_eval_transforms()(image=image, mask=mask)
    assert out["image"].shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert out["mask"].shape == (IMAGE_SIZE, IMAGE_SIZE)
    # Le masque ne doit contenir que des classes existantes (pas de valeur intermédiaire).
    assert set(np.unique(out["mask"])) <= set(np.unique(mask))


def test_eval_is_deterministic():
    image, mask = load(NAMES[0])
    t = get_eval_transforms()
    a, b = t(image=image, mask=mask), t(image=image, mask=mask)
    assert np.array_equal(a["image"], b["image"]) and np.array_equal(a["mask"], b["mask"])


def test_eval_without_normalization_keeps_uint8():
    image, mask = load(NAMES[0])
    out = get_eval_transforms(normalize=False)(image=image, mask=mask)
    assert out["image"].dtype == np.uint8


@pytest.mark.parametrize("name", NAMES)
def test_train_keeps_valid_mask_values(name):
    image, mask = load(name)
    t = get_train_transforms()
    for _ in range(30):  # l'augmentation est aléatoire : on répète
        out = t(image=image, mask=mask)
        assert out["image"].shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
        assert set(np.unique(out["mask"])) <= {1, 2, 3}


def test_train_flip_applies_to_image_and_mask_together():
    """Sans rotation ni couleur, un flip doit retourner image et masque pareil."""
    import albumentations as A

    image, mask = load(NAMES[0])
    flip = A.Compose([A.Resize(64, 64), A.HorizontalFlip(p=1.0)])
    base = A.Compose([A.Resize(64, 64)])
    f, b = flip(image=image, mask=mask), base(image=image, mask=mask)
    assert np.array_equal(f["mask"], b["mask"][:, ::-1])
    assert np.array_equal(f["image"], b["image"][:, ::-1])


@pytest.mark.parametrize("name", NAMES)
def test_pixel_features(name):
    image, mask = load(name)
    small = get_eval_transforms(64, normalize=False)(image=image, mask=mask)
    feats = pixel_features(small["image"])
    assert feats.shape == (64 * 64, len(FEATURE_NAMES))
    assert np.isfinite(feats).all()
    assert feats.shape[0] == small["mask"].ravel().shape[0]  # alignés pixel par pixel