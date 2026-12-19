"""Variables par pixel pour l'approche classique.

Pour chaque pixel on calcule des variables de couleur, de texture, de
contour et de position. Un modèle classique (LightGBM) classe ensuite
chaque pixel indépendamment, à partir de ces variables.

Le contexte (flous, écart-type local) est important : la couleur seule
d'un pixel ne suffit pas à distinguer le poil de l'animal d'un fond proche.
"""
import numpy as np
from scipy import ndimage
from skimage import color

# Échelles (en pixels) des flous gaussiens et des gradients.
SIGMAS_GRADIENT = (1.0, 3.0)
SIGMA_BLUR = 3.0
WINDOW_STD = 5

FEATURE_NAMES = (
    ["R", "G", "B"]
    + ["H", "S", "V"]
    + ["L", "a", "b"]
    + [f"gradient_s{s:g}" for s in SIGMAS_GRADIENT]
    + [f"blur_{c}_s{SIGMA_BLUR:g}" for c in "RGB"]
    + ["std_local_gris"]
    + ["pos_x", "pos_y"]
)


def pixel_features(image: np.ndarray) -> np.ndarray:
    """Retourne un tableau (H * W, n_variables) pour une image RGB uint8 (H, W, 3).

    L'ordre des lignes est celui de `mask.ravel()` : la ligne k correspond
    au pixel k du masque aplati, ce qui permet d'aligner variables et classes.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image attendue de forme (H, W, 3)")
    h, w, _ = image.shape
    rgb = image.astype(np.float32) / 255.0

    # Couleur : RGB, HSV et Lab (Lab sépare mieux luminosité et teinte).
    hsv = color.rgb2hsv(rgb)
    lab = color.rgb2lab(rgb)

    # Contours : norme du gradient de Sobel du niveau de gris, à deux échelles.
    gray = color.rgb2gray(rgb)
    gradients = []
    for sigma in SIGMAS_GRADIENT:
        smooth = ndimage.gaussian_filter(gray, sigma)
        gx = ndimage.sobel(smooth, axis=1)
        gy = ndimage.sobel(smooth, axis=0)
        gradients.append(np.hypot(gx, gy))

    # Contexte : couleur floue (voisinage large) et écart-type local du gris.
    blur = np.stack(
        [ndimage.gaussian_filter(rgb[..., c], SIGMA_BLUR) for c in range(3)], axis=-1
    )
    mean = ndimage.uniform_filter(gray, WINDOW_STD)
    mean_sq = ndimage.uniform_filter(gray**2, WINDOW_STD)
    std_local = np.sqrt(np.clip(mean_sq - mean**2, 0.0, None))

    # Position normalisée entre 0 et 1 (le centre contient plus souvent l'animal).
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    pos_x = xs / max(w - 1, 1)
    pos_y = ys / max(h - 1, 1)

    maps = (
        [rgb[..., c] for c in range(3)]
        + [hsv[..., c] for c in range(3)]
        + [lab[..., c] for c in range(3)]
        + gradients
        + [blur[..., c] for c in range(3)]
        + [std_local, pos_x, pos_y]
    )
    features = np.stack(maps, axis=-1).reshape(h * w, -1).astype(np.float32)
    assert features.shape[1] == len(FEATURE_NAMES)
    return features