from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import load_data, validate_data
from models import MODEL_FACTORIES


Metric = Callable[[NDArray[np.int64], NDArray[np.int64]], float]


def macro_f1(actual: NDArray[np.int64], predicted: NDArray[np.int64]) -> float:
    return float(f1_score(actual, predicted, average="macro", zero_division=0))


METRICS: dict[str, Metric] = {"accuracy": accuracy_score, "f1_macro": macro_f1}


@dataclass(frozen=True)
class ExperimentConfig:
    model: str = "logistic"
    metric: str = "accuracy"
    test_size: float = 0.2
    random_state: int = 42

    def __post_init__(self) -> None:
        if self.model not in MODEL_FACTORIES:
            raise ValueError(f"Unknown model: {self.model}")
        if self.metric not in METRICS:
            raise ValueError(f"Unknown metric: {self.metric}")
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be between 0 and 1 (exclusive).")
        if not 0 <= self.random_state < 2**32:
            raise ValueError("random_state must be between 0 and 4294967295.")


@dataclass(frozen=True)
class ExperimentResult:
    config: ExperimentConfig
    metric_value: float
    train_samples: int
    test_samples: int
    dataset: str = "iris"
    status: str = "success"


def run_experiment(config: ExperimentConfig) -> ExperimentResult:
    features, target = load_data()
    validate_data(features, target, config.test_size)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=target,
    )

    classifier = MODEL_FACTORIES[config.model].create()
    pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", classifier)])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    metric = METRICS[config.metric]
    return ExperimentResult(
        config=config,
        metric_value=float(metric(y_test, predictions)),
        train_samples=len(y_train),
        test_samples=len(y_test),
    )
