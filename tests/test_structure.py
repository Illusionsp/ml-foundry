from __future__ import annotations

import json
import math
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from tests.conftest import MODULES, load_pipeline


def test_all_module_folders_and_files_exist(repo_root: pathlib.Path) -> None:
    for module in MODULES:
        folder = repo_root / module
        assert folder.is_dir(), module
        for filename in ("pipeline.py", "notebook.ipynb", "README.md"):
            assert (folder / filename).is_file(), f"{module}/{filename}"


def test_pipeline_contract_and_constants() -> None:
    required = (
        "load_data",
        "train_and_benchmark",
        "save_artifacts",
        "predict_live",
        "run_pipeline",
        "main",
    )
    for module_name in MODULES:
        module = load_pipeline(module_name)
        assert module.MODULE_NAME == module_name
        assert module.RANDOM_STATE == 42
        for name in required:
            assert callable(getattr(module, name)), f"{module_name}.{name}"


def test_notebooks_are_valid_and_executed(repo_root: pathlib.Path) -> None:
    import nbformat

    for module_name in MODULES:
        path = repo_root / module_name / "notebook.ipynb"
        nb = nbformat.read(path, as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert len(code_cells) >= 6, module_name
        assert code_cells[0].get("execution_count") == 1, f"{module_name} setup cell unexecuted"

        image_count = 0
        for idx, cell in enumerate(code_cells):
            outputs = cell.get("outputs", [])
            assert not any(o.output_type == "error" for o in outputs), f"{module_name} cell {idx} error"
            if idx > 0:
                assert outputs, f"{module_name} cell {idx} has no output"
            for output in outputs:
                data = getattr(output, "data", {}) or {}
                if "image/png" in data:
                    image_count += 1
        assert image_count >= 5, f"{module_name} expected embedded plots, got {image_count}"


def test_root_readme_algorithm_matrix(repo_root: pathlib.Path) -> None:
    text = (repo_root / "README.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*(\d{2})\s*\|", text, flags=re.MULTILINE)
    assert len(rows) == 55
    numbers = [int(n) for n, _, _ in rows]
    assert numbers == list(range(1, 56))
    names = " ".join(name for _, name, _ in rows)
    for expected in (
        "OLS",
        "Polynomial Regression",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "SGD Regressor",
        "Logistic Regression",
        "SGD Classifier",
        "Softmax Regression",
        "Linear Discriminant Analysis",
        "Linear SVM",
        "RBF SVM",
        "Polynomial SVM",
        "LinearSVR",
        "SVR (RBF)",
        "KNN Classifier",
        "KNN Regressor",
        "Decision Tree (CART, Gini)",
        "Bagging Classifier",
        "Random Forest",
        "Extra Trees",
        "AdaBoost",
        "GradientBoosting",
        "XGBoost",
        "K-Means",
        "Gaussian Mixture",
        "DBSCAN",
        "Agglomerative",
        "PCA",
        "Kernel PCA",
        "Isomap",
        "Locally Linear Embedding",
        "Classical MDS",
        "t-SNE",
        "Isolation Forest",
        "Local Outlier Factor (LOF)",
        "One-Class SVM",
        "Elliptic Envelope",
        "Apriori",
        "Stacking",
        "Soft Voting",
        "Hard Voting",
        "MLP Classifier",
        "MLP Regressor",
        "Convolutional Neural Network",
        "Residual CNN",
        "SimpleRNN",
        "LSTM",
        "GRU",
        "Transformer Encoder",
        "Autoencoder",
        "Variational Autoencoder",
        "Generative Adversarial Network",
        "Tabular Q-Learning",
        "Deep Q-Network",
    ):
        assert expected in names, expected

    for removed in (
        "Huber",
        "Bayesian Ridge",
        "ARD",
        "Quantile",
        "Poisson",
        "Tweedie",
        "Naive Bayes",
        "Quadratic Discriminant Analysis",
        "Gaussian Process",
        "Radius Neighbors",
        "Kernel Density",
        "Pasting",
        "Random Patches",
        "Random Subspaces",
        "HistGradientBoosting",
        "LightGBM",
        "CatBoost",
        "SHAP",
        "MiniBatch",
        "Bayesian Gaussian Mixture",
        "MeanShift",
        "BIRCH",
        "Affinity Propagation",
        "HDBSCAN",
        "Spectral Clustering",
        "OPTICS",
        "Fuzzy",
        "Incremental PCA",
        "Truncated SVD",
        "FastICA",
        "Factor Analysis",
        "NMF",
        "PLS",
        "Gaussian Random Projection",
        "UMAP",
        "Mutual Information",
        "FP-Growth",
        "ARIMA",
        "SARIMAX",
        "Holt-Winters",
        "Theta",
        "Croston",
        "Prophet",
        "Platt",
        "Isotonic",
        "Beta Calibration",
        "Conformal",
        "CQR",
    ):
        assert removed not in names, removed
    assert "Decision Tree (CART, Entropy)" not in names


def test_requirements_and_ci_present(repo_root: pathlib.Path) -> None:
    assert (repo_root / "requirements.lock.txt").is_file()
    assert (repo_root / "requirements-dev.txt").is_file()
    assert (repo_root / ".github" / "workflows" / "ci.yml").is_file()
    assert (repo_root / "docs" / "screenshots" / "streamlit_workbench.png").is_file()
