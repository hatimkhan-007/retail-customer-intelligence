"""Class-weight helper for imbalanced classification labels."""

from collections.abc import Sequence

import numpy as np
from sklearn.utils.class_weight import compute_class_weight


def class_weights(labels: Sequence[object]) -> dict[object, float]:
    """Return balanced class weights for a non-empty one-dimensional label set."""
    values = np.asarray(labels)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional sequence")
    classes = np.unique(values)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=values)
    return {label: float(weight) for label, weight in zip(classes.tolist(), weights, strict=True)}
