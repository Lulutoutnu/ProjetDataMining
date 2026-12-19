"""Augmentation de données pour la segmentation.

Règle essentielle : toute transformation géométrique appliquée à l'image
doit être appliquée au masque. Les transformations de couleur ne touchent
que l'image. L'augmentation s'applique uniquement au jeu d'entraînement.

Les fonctions retournent des objets albumentations. On les appelle ainsi :

    out = transform(image=image, mask=mask)
    image_t, mask_t = out["image"], out["mask"]

Les sorties restent des tableaux numpy (H, W, 3) et (H, W) : la conversion
en tenseurs PyTorch est faite plus tard, dans le Dataset. L'approche
classique n'a pas besoin de tenseurs.
"""
import albumentations as A
import cv2

from src.config import IMAGE_SIZE, NORM_MEAN, NORM_STD


def get_eval_transforms(
    image_size: int = IMAGE_SIZE,
    normalize: bool = True,
    mean=NORM_MEAN,
    std=NORM_STD,
) -> A.Compose:
    """Transformations déterministes (validation, test, prédiction).

    - Redimensionnement carré. Le masque est redimensionné au plus proche
      voisin : une interpolation douce créerait des valeurs intermédiaires
      qui ne correspondent à aucune classe.
    - Normalisation (moyenne et écart-type par canal) de l'image uniquement.
      Avec normalize=False, l'image reste en uint8 (0-255) : c'est ce qu'il
      faut pour calculer les variables de couleur de l'approche classique.
    """
    steps = [A.Resize(image_size, image_size)]
    if normalize:
        steps.append(A.Normalize(mean=mean, std=std))
    return A.Compose(steps)


def get_train_transforms(
    image_size: int = IMAGE_SIZE,
    mean=NORM_MEAN,
    std=NORM_STD,
) -> A.Compose:
    """Transformations aléatoires pour l'entraînement uniquement.

    Géométriques (appliquées à l'image ET au masque) :
    - flip horizontal : un animal reste un animal une fois retourné ;
    - rotation légère (±15°) : variations de pose, sans animal à l'envers.
      Les bords créés par la rotation sont remplis par réflexion (image et
      masque de la même façon), ce qui n'invente pas de classe.
    Photométriques (image seulement) :
    - variations de luminosité, contraste, saturation et teinte : l'éclairage
      varie beaucoup d'une photo à l'autre.

    On évite les rotations de 90° et les retournements verticaux, qui
    produisent des poses irréalistes.
    """
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
            A.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.5
            ),
            A.Normalize(mean=mean, std=std),
        ]
    )