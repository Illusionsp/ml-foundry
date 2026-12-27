from __future__ import annotations

import math

import numpy as np
import pytest
import pandas as pd

from utils import (
    BetaCalibratedClassifier,
    FuzzyCMeans,
    PLSRegressionTransformer,
    RANDOM_STATE,
    SMQuantileRegressor,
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
    load_synthetic_insurance_claims,
    load_synthetic_intermittent_demand,
    load_synthetic_sequence_data,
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

    intermittent = load_synthetic_intermittent_demand()
    assert len(intermittent) == 730
    assert (intermittent["value"] >= 0).all()

    insurance = load_synthetic_insurance_claims()
    assert len(insurance) == 3
    assert insurance[0].shape[0] == 5000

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


def test_shared_estimator_wrappers() -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    X = rng.normal(size=(120, 4))
    y = 2.0 * X[:, 0] - X[:, 1] + 0.1 * rng.normal(size=120)
    quantile = SMQuantileRegressor(quantile=0.5).fit(X, y)
    pred = quantile.predict(X)
    assert pred.shape == (120,)
    assert np.corrcoef(pred, y)[0, 1] > 0.9
    with pytest.raises(ValueError):
        SMQuantileRegressor(quantile=1.5).fit(X, y)

    pls = PLSRegressionTransformer(n_components=2)
    Z = pls.fit_transform(X, y)
    assert Z.shape == (120, 2)
    reconstructed = pls.inverse_transform(Z)
    assert reconstructed.shape == (120, 4)

    cancer_X, cancer_y = load_breast_cancer_data()
    from sklearn.tree import DecisionTreeClassifier

    calibrated = BetaCalibratedClassifier(
        DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
        cv=3,
        random_state=RANDOM_STATE,
    ).fit(cancer_X.iloc[:300], cancer_y.iloc[:300])
    proba = calibrated.predict_proba(cancer_X.iloc[300:360])
    assert proba.shape == (60, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.all((proba >= 0.0) & (proba <= 1.0))
    labels = calibrated.predict(cancer_X.iloc[300:360])
    assert set(np.unique(labels)).issubset({0, 1})


def test_format_table_and_jsonable() -> None:
    df = pd.DataFrame({"algorithm": ["a"], "score": [float("nan")], "value": [1.25]})
    rendered = format_benchmark_table(df)
    assert "—" in rendered and "1.2500" in rendered
    payload = to_jsonable({"nan": float("nan"), "np": np.float32(2.5), "arr": np.array([1, 2])})
    assert payload["nan"] is None
    assert payload["np"] == 2.5
    assert payload["arr"] == [1, 2]
