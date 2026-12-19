import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

import experiment
from data import load_data
from experiment import METRICS, ExperimentConfig, run_experiment
from main import main
from models import MODEL_FACTORIES


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [("logistic", LogisticRegression), ("knn", KNeighborsClassifier)],
)
def test_factory_creates_fresh_models(name, expected_type):
    factory = MODEL_FACTORIES[name]
    model = factory.create()

    assert isinstance(model, expected_type)
    assert factory.create() is not model


def test_metrics_evaluate_same_predictions_differently():
    actual = np.array([0, 0, 0, 1])
    predicted = np.array([0, 0, 0, 0])

    assert METRICS["accuracy"](actual, predicted) == 0.75
    assert METRICS["f1_macro"](actual, predicted) == pytest.approx(3 / 7)


def test_experiment_calls_selected_strategy(monkeypatch):
    def constant_score(actual, predicted):
        assert actual.shape == predicted.shape == (30,)
        return 0.25

    monkeypatch.setitem(METRICS, "constant", constant_score)

    result = run_experiment(ExperimentConfig(metric="constant"))

    assert result.metric_value == 0.25


def test_scaler_fits_only_training_split(monkeypatch):
    config = ExperimentConfig()
    features, target = load_data()
    X_train, _, _, _ = train_test_split(
        features,
        target,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=target,
    )
    scaler = StandardScaler()
    monkeypatch.setattr(experiment, "StandardScaler", lambda: scaler)

    run_experiment(config)

    assert scaler.n_samples_seen_ == len(X_train)
    np.testing.assert_allclose(scaler.mean_, X_train.mean(axis=0))


def test_cli_saves_reproducible_report(tmp_path, capsys):
    output = tmp_path / "results" / "report.json"
    args = ["--model", "knn", "--metric", "f1_macro", "--output", str(output)]

    assert main(args) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out) == report
    assert report["status"] == "success"
    assert report["dataset"] == "iris"
    assert report["config"] == {
        "model": "knn",
        "metric": "f1_macro",
        "test_size": 0.2,
        "random_state": 42,
    }
    assert (report["train_samples"], report["test_samples"]) == (120, 30)
    assert 0.8 <= report["metric_value"] <= 1.0

    assert main(args) == 0
    assert json.loads(output.read_text(encoding="utf-8")) == report


def test_cli_reports_invalid_split(tmp_path, capsys):
    output = tmp_path / "result.json"

    assert main(["--test-size", "0.01", "--output", str(output)]) == 1
    assert json.loads(capsys.readouterr().err)["status"] == "error"
    assert not output.exists()
