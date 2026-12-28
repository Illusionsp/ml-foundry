from __future__ import annotations

import importlib.util
import json
import pathlib

import joblib
import pandas as pd
import pytest

from tests.conftest import load_pipeline


def _assert_artifact_bundle(out: pathlib.Path, module_name: str) -> dict:
    assert (out / "benchmark.csv").is_file()
    assert (out / "metadata.json").is_file()
    assert (out / "models.joblib").is_file()
    assert (out / "plots").is_dir()
    assert any((out / "plots").glob("*.png"))

    benchmark = pd.read_csv(out / "benchmark.csv")
    metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    models = joblib.load(out / "models.joblib")
    assert metadata["module"] == module_name
    assert len(benchmark) >= 2
    assert metadata["benchmark"]
    assert len(models) >= 2
    return metadata


def test_linear_pipeline_end_to_end(tmp_path: pathlib.Path) -> None:
    module = load_pipeline("01_linear_and_glm_models")
    out = tmp_path / "01"
    results = module.run_pipeline(out)
    metadata = _assert_artifact_bundle(out, "01_linear_and_glm_models")

    benchmark = results["benchmark"]
    expected = {
        "OLS",
        "Polynomial Regression",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "SGD Regressor",
        "Logistic Regression",
        "SGD Classifier",
        "Softmax Regression",
    }
    assert set(benchmark["algorithm"]) == expected
    assert "Huber Regression" not in results["models"]
    assert "Bayesian Ridge" not in results["models"]
    assert "Quantile Regression" not in results["models"]
    assert "SGD Classifier" in results["models"]
    assert "SGD Regressor" in results["models"]
    assert "Softmax Regression" in results["models"]
    assert metadata["default_model"] == "Logistic Regression"

    schema = metadata["input_schema"]
    inputs = {field["name"]: field["default"] for field in schema["fields"]}
    live = module.predict_live(results["models"], inputs)
    assert live["task"] == "classification"
    assert 0.0 <= live["probability"] <= 1.0
    assert live["prediction"] in (0, 1)


def test_clustering_pipeline_end_to_end(tmp_path: pathlib.Path) -> None:
    module = load_pipeline("06_clustering_and_segmentation")
    out = tmp_path / "06"
    results = module.run_pipeline(out)
    metadata = _assert_artifact_bundle(out, "06_clustering_and_segmentation")

    benchmark = results["benchmark"]
    assert set(benchmark["algorithm"]) == {
        "K-Means",
        "Gaussian Mixture",
        "DBSCAN",
        "Agglomerative (Hierarchical)",
    }
    assert benchmark["silhouette"].notna().all()
    assert (out / "cluster_labels.csv").is_file()

    schema = metadata["input_schema"]
    inputs = {field["name"]: field["default"] for field in schema["fields"]}
    live = module.predict_live(results["models"], inputs)
    assert live["task"] == "clustering"
    assert isinstance(live["prediction"], int)


def test_gradient_boosting_and_dimensionality_estimator_sets() -> None:
    gb = load_pipeline("05_gradient_boosting")
    names = [name for name, _, _ in gb._make_estimators(10.0)]
    assert names == ["AdaBoost", "GradientBoosting", "XGBoost"]

    clustering = load_pipeline("06_clustering_and_segmentation")
    cluster_names = [name for name, _, _ in clustering._make_estimators()]
    assert cluster_names == [
        "K-Means",
        "Gaussian Mixture",
        "DBSCAN",
        "Agglomerative (Hierarchical)",
    ]



def test_kept_algorithms_registered_in_tradeoffs() -> None:
    expected = {
        "01_linear_and_glm_models": {
            "OLS",
            "Polynomial Regression",
            "Ridge",
            "Lasso",
            "ElasticNet",
            "SGD Regressor",
            "Logistic Regression",
            "SGD Classifier",
            "Softmax Regression",
        },
        "02_probabilistic_and_margin": {
            "Linear Discriminant Analysis",
            "Linear SVM",
            "RBF SVM",
            "Polynomial SVM",
            "LinearSVR",
            "SVR (RBF)",
        },
        "03_instance_and_neighbor_models": {"KNN Classifier", "KNN Regressor"},
        "04_trees_and_bagging": {
            "Decision Tree (CART, Gini)",
            "Bagging Classifier",
            "Random Forest",
            "Extra Trees",
        },
        "05_gradient_boosting": {"AdaBoost", "GradientBoosting", "XGBoost"},
        "06_clustering_and_segmentation": {
            "K-Means",
            "Gaussian Mixture Model",
            "DBSCAN",
            "Agglomerative (Hierarchical)",
        },
        "07_dimensionality_and_manifolds": {
            "PCA",
            "Kernel PCA",
            "Isomap",
            "Locally Linear Embedding (LLE)",
            "Classical MDS",
            "t-SNE",
        },
        "08_anomaly_and_association": {
            "Isolation Forest",
            "Local Outlier Factor (novelty)",
            "One-Class SVM",
            "Elliptic Envelope",
            "Apriori",
        },
        "10_meta_ensembles": {"Stacking Classifier", "Soft Voting", "Hard Voting"},
        "11_deep_learning_and_rl": {
            "MLP Classifier",
            "MLP Regressor",
            "Convolutional Neural Network (CNN)",
            "Residual CNN (ResNet-style)",
            "SimpleRNN",
            "LSTM",
            "GRU",
            "Transformer Encoder",
            "Autoencoder",
            "Variational Autoencoder (VAE)",
            "Generative Adversarial Network (GAN)",
            "Tabular Q-Learning",
            "Deep Q-Network (DQN)",
        },
    }
    for module_name, names in expected.items():
        module = load_pipeline(module_name)
        tradeoff_names = {row["algorithm"] for row in module.TRADEOFFS}
        assert names == tradeoff_names, f"{module_name}: mismatch {names ^ tradeoff_names}"

    dt_tradeoffs = {
        row["algorithm"]
        for row in load_pipeline("04_trees_and_bagging").TRADEOFFS
    }
    assert "Decision Tree (CART, Gini)" in dt_tradeoffs
    assert "Decision Tree (CART, Entropy)" not in dt_tradeoffs


def test_deep_learning_pipeline_contract_without_tensorflow() -> None:
    """Module 11 imports cleanly even when the optional TF stack is absent."""
    module = load_pipeline("11_deep_learning_and_rl")
    assert module.MODULE_NAME == "11_deep_learning_and_rl"
    data = module.load_data()
    assert data["cancer"][0].shape == (569, 30)
    assert data["digits"][0].shape == (1797, 64)
    assert data["sequences"][0].shape == (750, 24, 1)
    assert data["gan_real"].shape == (2000, 2)
    assert len({row["algorithm"] for row in module.TRADEOFFS}) == 13


@pytest.mark.skipif(
    importlib.util.find_spec("tensorflow") is None,
    reason="TensorFlow is an optional dependency (pip install -r requirements-dl.txt)",
)
def test_deep_learning_pipeline_end_to_end(tmp_path: pathlib.Path) -> None:
    module = load_pipeline("11_deep_learning_and_rl")
    out = tmp_path / "11"
    results = module.run_pipeline(out)
    metadata = _assert_artifact_bundle(out, "11_deep_learning_and_rl")
    assert len(results["benchmark"]) == 13
    assert metadata["default_model"] == "MLP Classifier"
    expected = {
        "MLP Classifier",
        "MLP Regressor",
        "Convolutional Neural Network (CNN)",
        "Residual CNN (ResNet-style)",
        "SimpleRNN",
        "LSTM",
        "GRU",
        "Transformer Encoder",
        "Autoencoder",
        "Variational Autoencoder (VAE)",
        "Generative Adversarial Network (GAN)",
        "Tabular Q-Learning",
        "Deep Q-Network (DQN)",
    }
    assert set(results["benchmark"]["algorithm"]) == expected
    assert "MLP Classifier" in results["models"]
    schema = metadata["input_schema"]
    inputs = {field["name"]: field["default"] for field in schema["fields"]}
    live = module.predict_live(results["models"], inputs)
    assert live["task"] == "classification"
    assert 0.0 <= live["probability"] <= 1.0
    assert live["prediction"] in (0, 1)
    with pytest.raises(ValueError):
        module.predict_live(results["models"], inputs, model_name="LSTM")
