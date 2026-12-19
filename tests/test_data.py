import numpy as np
import pytest

from data import load_data, validate_data


def test_iris_passes_validation():
    features, target = load_data()
    validate_data(features, target, test_size=0.2)


@pytest.mark.parametrize("invalid_number", [np.nan, np.inf])
def test_rejects_nonfinite_features(invalid_number):
    features, target = load_data()
    features[0, 0] = invalid_number

    with pytest.raises(ValueError, match="finite numbers"):
        validate_data(features, target, test_size=0.2)


def test_rejects_mismatched_target_length():
    features, target = load_data()

    with pytest.raises(ValueError, match="one target label"):
        validate_data(features, target[:-1], test_size=0.2)


def test_rejects_single_class():
    features, target = load_data()

    with pytest.raises(ValueError, match="At least two classes"):
        validate_data(features, np.zeros_like(target), test_size=0.2)


def test_rejects_split_with_insufficient_room_for_classes():
    features, target = load_data()

    with pytest.raises(ValueError, match="Each split needs room"):
        validate_data(features, target, test_size=0.01)
