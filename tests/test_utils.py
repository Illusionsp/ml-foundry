from __future__ import annotations

import math

import numpy as np
import pytest
import pandas as pd

from utils import (
    RANDOM_STATE,
    classification_metrics,
    clustering_metrics,
    format_benchmark_table,
    load_breast_cancer_data,
    load_digits_data,
    load_iris_data,
    load_market_basket,
    load_synthetic_anomaly,
    load_synthetic_clustering,
    load_synthetic_credit,
    load_synthetic_fraud,
    load_synthetic_gan_2d,
    load_synthetic_sequence_data,
    regression_metrics,
    to_jsonable,
)


def test_classification_metrics_known_values() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    prob = np.array([0.1, 0.4, 0.8, 0.9])
    metrics = classification_metrics(y_true, y_pred, prob)
    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 2 / 3
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 0.8
    assert metrics["specificity"] == 0.5
    assert metrics["roc_auc"] == 1.0
    assert 0.0 < metrics["brier_score"] < 1.0


def test_regression_metrics_known_values() -> None:
    metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 5.0])
    assert math.isclose(metrics["mae"], 2.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(metrics["rmse"], math.sqrt((0 + 0 + 4) / 3), rel_tol=1e-9)
    assert metrics["r2"] < 1.0


def test_clustering_metrics_perfect_two_blobs() -> None:
    X = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [5.0, 5.0], [5.1, 5.0], [5.0, 5.1]])
    labels = np.array([0, 0, 0, 1, 1, 1])
    metrics = clustering_metrics(X, labels, random_state=42)
    assert metrics["n_clusters"] == 2.0
    assert metrics["noise_fraction"] == 0.0
    assert metrics["silhouette"] > 0.9


def test_data_loaders_are_deterministic_shapes() -> None:
    credit_1 = load_synthetic_credit()
    credit_2 = load_synthetic_credit()
    pd.testing.assert_frame_equal(credit_1[0], credit_2[0])
    assert credit_1[0].shape[0] == 6000

    fraud = load_synthetic_fraud()
    assert fraud[0].shape[0] == 12000
    assert set(fraud[1].unique()) == {0, 1}

    basket = load_market_basket()
    assert len(basket) > 0

    anomaly = load_synthetic_anomaly()
    assert anomaly[0].shape[0] == 2000

    clustering = load_synthetic_clustering()
    assert clustering[0].shape == (1600, 2)

    cancer = load_breast_cancer_data()
    assert cancer[0].shape == (569, 30)

    iris = load_iris_data()
    assert iris[0].shape == (150, 4)
    assert iris[1].nunique() == 3

    digits = load_digits_data()
    assert digits[0].shape == (1797, 64)
    assert set(digits[1].unique()) == set(range(10))

    seq = load_synthetic_sequence_data()
    assert seq[0].shape == (750, 24, 1)
    assert set(np.unique(seq[1])) == {0, 1, 2}
    seq_2 = load_synthetic_sequence_data()
    np.testing.assert_array_equal(seq[0], seq_2[0])

    gan = load_synthetic_gan_2d()
    assert gan.shape == (2000, 2)


def test_classification_metrics_multiclass_probabilities() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])
    proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.7, 0.2],
            [0.1, 0.1, 0.8],
            [0.2, 0.1, 0.7],
        ]
    )
    metrics = classification_metrics(y_true, y_pred, proba)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert math.isnan(metrics["specificity"])
    assert 0.0 <= metrics["brier_score"] <= 2.0
    assert metrics["log_loss"] >= 0.0


def test_format_table_and_jsonable() -> None:
    df = pd.DataFrame({"algorithm": ["a"], "score": [float("nan")], "value": [1.25]})
    rendered = format_benchmark_table(df)
    assert "—" in rendered and "1.2500" in rendered
    payload = to_jsonable({"nan": float("nan"), "np": np.float32(2.5), "arr": np.array([1, 2])})
    assert payload["nan"] is None
    assert payload["np"] == 2.5
    assert payload["arr"] == [1, 2]
