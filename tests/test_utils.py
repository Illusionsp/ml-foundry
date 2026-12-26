from __future__ import annotations

import math

import numpy as np
import pandas as pd

from utils import (
    FuzzyCMeans,
    RANDOM_STATE,
    classification_metrics,
    clustering_metrics,
    format_benchmark_table,
    load_breast_cancer_data,
    load_market_basket,
    load_synthetic_anomaly,
    load_synthetic_clustering,
    load_synthetic_credit,
    load_synthetic_fraud,
    load_synthetic_insurance_claims,
    load_synthetic_time_series,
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


def test_fuzzy_cmeans_separates_blobs_and_returns_memberships() -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    X = np.vstack([rng.normal(0, 0.1, (30, 2)), rng.normal(4, 0.1, (30, 2))])
    model = FuzzyCMeans(n_clusters=2, max_iter=100, random_state=RANDOM_STATE).fit(X)
    assert set(model.labels_.tolist()) == {0, 1}
    memberships = model.predict_proba(X)
    assert memberships.shape == (60, 2)
    assert np.allclose(memberships.sum(axis=1), 1.0, atol=1e-8)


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

    ts = load_synthetic_time_series()
    assert len(ts) == 730
    assert pd.to_datetime(ts["date"]).is_monotonic_increasing

    insurance = load_synthetic_insurance_claims()
    assert len(insurance) == 3
    assert insurance[0].shape[0] == 5000

    cancer = load_breast_cancer_data()
    assert cancer[0].shape == (569, 30)


def test_format_table_and_jsonable() -> None:
    df = pd.DataFrame({"algorithm": ["a"], "score": [float("nan")], "value": [1.25]})
    rendered = format_benchmark_table(df)
    assert "—" in rendered and "1.2500" in rendered
    payload = to_jsonable({"nan": float("nan"), "np": np.float32(2.5), "arr": np.array([1, 2])})
    assert payload["nan"] is None
    assert payload["np"] == 2.5
    assert payload["arr"] == [1, 2]
