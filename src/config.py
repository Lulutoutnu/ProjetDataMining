"""Paramètres partagés par toute l'équipe.

Une seule source de vérité : si une valeur change, elle change ici
et nulle part ailleurs.
"""

# Taille des images après redimensionnement (carré, en pixels).
# 128 pour itérer vite, 256 pour les résultats finaux.
IMAGE_SIZE = 128

# Moyenne et écart-type par canal RGB (valeurs d'ImageNet).
# Attendues par les encodeurs pré-entraînés, et sans danger pour un U-Net de zéro.
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)