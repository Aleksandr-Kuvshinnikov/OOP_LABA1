from math import ceil

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import load_iris


def load_data() -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    features, target = load_iris(return_X_y=True)
    return features, target


def validate_data(
    features: NDArray[np.float64], target: NDArray[np.int64], test_size: float
) -> None:
    if features.ndim != 2 or features.shape[1] == 0:
        raise ValueError("Features must be a matrix with at least one column.")
    if target.ndim != 1 or len(features) != len(target) or len(target) == 0:
        raise ValueError("There must be one target label for each sample.")
    if features.dtype.kind not in "fiu" or not np.isfinite(features).all():
        raise ValueError("Features must contain only finite numbers.")
    if target.dtype.kind not in "iu":
        raise ValueError("Target labels must be integers.")

    classes, class_sizes = np.unique(target, return_counts=True)
    if len(classes) < 2 or min(class_sizes) < 2:
        raise ValueError("At least two classes with two samples each are required.")

    test_samples = ceil(len(target) * test_size)
    train_samples = len(target) - test_samples
    if min(train_samples, test_samples) < len(classes):
        raise ValueError("Each split needs room for at least one sample per class.")
