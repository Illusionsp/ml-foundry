from __future__ import annotations

import json
import pathlib

import joblib
import pandas as pd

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
    assert len(benchmark) >= 4
    assert metadata["benchmark"]
    assert len(models) >= 4
    return metadata


def test_linear_pipeline_end_to_end(tmp_path: pathlib.Path) -> None:
    module = load_pipeline("01_linear_and_glm_models")
    out = tmp_path / "01"
    results = module.run_pipeline(out)
    metadata = _assert_artifact_bundle(out, "01_linear_and_glm_models")

    benchmark = results["benchmark"]
    expected = {
        "OLS",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "Huber Regression",
        "Logistic Regression",
        "Poisson GLM",
        "Tweedie GLM",
    }
    assert set(benchmark["algorithm"]) == expected
    assert "Huber Regression" in results["models"]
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
    assert {"Spectral Clustering", "OPTICS"}.issubset(set(benchmark["algorithm"]))
    assert benchmark["silhouette"].notna().all()
    assert (out / "cluster_labels.csv").is_file()

    schema = metadata["input_schema"]
    inputs = {field["name"]: field["default"] for field in schema["fields"]}
    live = module.predict_live(results["models"], inputs)
    assert live["task"] == "clustering"
    assert isinstance(live["prediction"], int)


def test_gradient_boosting_and_dimensionality_estimator_sets() -> None:
    gb = load_pipeline("05_gradient_boosting_production")
    names = [name for name, _, _ in gb._make_estimators(10.0)]
    assert names[:3] == ["AdaBoost", "GradientBoosting", "HistGradientBoosting"]
    assert {"XGBoost", "LightGBM", "CatBoost"}.issubset(names)

    clustering = load_pipeline("06_clustering_and_segmentation")
    cluster_names = [name for name, _, _ in clustering._make_estimators()]
    assert {"Spectral Clustering", "OPTICS", "Fuzzy C-Means"}.issubset(cluster_names)


def test_new_algorithms_registered_in_tradeoffs() -> None:
    expected = {
        "01_linear_and_glm_models": {"Huber Regression"},
        "02_probabilistic_and_margin": {"Gaussian Process Classifier"},
        "05_gradient_boosting_production": {"GradientBoosting"},
        "06_clustering_and_segmentation": {"Spectral Clustering", "OPTICS"},
        "07_dimensionality_and_manifolds": {"FastICA", "Factor Analysis"},
        "09_time_series_forecasting": {"Theta Method"},
    }
    for module_name, names in expected.items():
        module = load_pipeline(module_name)
        tradeoff_names = {row["algorithm"] for row in module.TRADEOFFS}
        assert names.issubset(tradeoff_names), f"{module_name}: missing {names - tradeoff_names}"
