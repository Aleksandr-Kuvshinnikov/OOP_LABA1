from abc import ABC, abstractmethod
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier


class Classifier(Protocol):
    def fit(self, X: NDArray[np.float64], y: NDArray[np.int64]) -> Self: ...

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]: ...


class ModelFactory(ABC):
    @abstractmethod
    def create(self) -> Classifier:
        """Return a new, unfitted model."""


class LogisticRegressionFactory(ModelFactory):
    def create(self) -> Classifier:
        return LogisticRegression(max_iter=1000)


class KNeighborsFactory(ModelFactory):
    def create(self) -> Classifier:
        return KNeighborsClassifier(n_neighbors=3)


MODEL_FACTORIES: dict[str, ModelFactory] = {
    "logistic": LogisticRegressionFactory(),
    "knn": KNeighborsFactory(),
}
