"""Module 03 — Instance-Based and Neighbourhood Models.

Benchmarks KNN classification and regression.  Distance-based methods are
sensitive to feature scaling, so every estimator is wrapped in a Pipeline with
median imputation, scaling and one-hot encoding fitted on the training split
only.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (
    RANDOM_STATE,
    classification_metrics,
    format_benchmark_table,
    load_breast_cancer_data,
    load_california_housing,
    plot_confusion_matrix,
    plot_regression_diagnostics,
    plot_roc_pr_curves,
    regression_metrics,
    to_jsonable,
)

MODULE_NAME = "03_instance_and_neighbor_models"
TITLE = "Instance-Based & Neighbourhood Models"
DESCRIPTION = (
    "Lazy learners that reason from local similarity: KNN classification and "
    "KNN regression."
)
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / MODULE_NAME

TRADEOFFS = [
    {
        "algorithm": "KNN Classifier",
        "production_status": "[Foundational]",
        "training_speed": "Instant (stores training data)",
        "inference_latency": "Moderate–high; scales with n and d",
        "scalability": "Poor for large n unless approximate NN / KD-tree / ball-tree",
        "missing_values": "No — impute and scale first",
        "interpretability": "Moderate (nearest-neighbour explanations)",
        "key_hyperparameters": "n_neighbors, weights, metric, p",
    },
    {
        "algorithm": "KNN Regressor",
        "production_status": "[Foundational]",
        "training_speed": "Instant",
        "inference_latency": "Moderate–high",
        "scalability": "Poor for large n; use approximate NN or reduce dimensions",
        "missing_values": "No — impute and scale first",
        "interpretability": "Moderate",
        "key_hyperparameters": "n_neighbors, weights, metric, p",
    },
]

def _numeric_schema(X: pd.DataFrame) -> dict[str, Any]:
    fields = []
    for col in X.columns:
        vals = X[col].astype(float)
        mean = float(vals.mean())
        std = float(vals.std()) or 1.0
        fields.append(
            {
                "name": col,
                "label": col.replace("_", " ").title(),
                "type": "number",
                "default": round(mean, 3),
                "min": round(float(vals.min()) * 0.5, 3),
                "max": round(float(vals.max()) * 1.5, 3),
                "step": round(max(std / 100.0, 0.001), 4),
            }
        )
    return {"fields": fields}


def load_data() -> dict[str, Any]:
    """Load cancer (classification) and housing (regression)."""
    X_cancer, y_cancer = load_breast_cancer_data()
    X_housing, y_housing = load_california_housing()
    return {
        "cancer": (X_cancer, y_cancer),
        "housing": (X_housing, y_housing),
    }


def build_preprocessor(X: pd.DataFrame, scale: bool = True) -> ColumnTransformer:
    """Median-impute numeric features, scale them, and one-hot categoricals."""
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("num", Pipeline(num_steps), numeric))
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def preprocess(
    X_train: pd.DataFrame, X_test: pd.DataFrame, scale: bool = True
) -> tuple[ColumnTransformer, np.ndarray, np.ndarray]:
    """Fit the preprocessor on training data only."""
    pre = build_preprocessor(X_train, scale=scale)
    return pre, pre.fit_transform(X_train), pre.transform(X_test)


def train_and_benchmark(data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Benchmark all neighbourhood algorithms side-by-side."""
    data = data or load_data()
    rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}

    # ---- Breast-cancer classification -------------------------------------
    X_c, y_c = data["cancer"]
    X_c_tr, X_c_te, y_c_tr, y_c_te = train_test_split(
        X_c, y_c, test_size=0.2, stratify=y_c, random_state=RANDOM_STATE
    )
    clf_specs: list[tuple[str, Any, str]] = [
        (
            "KNN Classifier",
            KNeighborsClassifier(n_neighbors=15, weights="distance", metric="minkowski", p=2, n_jobs=-1),
            "[Foundational]",
        ),
    ]
    clf_probs: dict[str, np.ndarray] = {}
    clf_preds: dict[str, np.ndarray] = {}
    for name, estimator, status in clf_specs:
        pipe = Pipeline([("prep", build_preprocessor(X_c_tr, scale=True)), ("model", estimator)])
        t0 = time.perf_counter()
        pipe.fit(X_c_tr, y_c_tr)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        prob = pipe.predict_proba(X_c_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        predict_time = time.perf_counter() - t0
        metrics = classification_metrics(y_c_te, pred, prob)
        models[name] = pipe
        clf_probs[name] = prob
        clf_preds[name] = pred
        rows.append(
            {
                "algorithm": name,
                "task": "classification",
                "dataset": "Breast Cancer Wisconsin",
                "production_status": status,
                **metrics,
                "rmse": np.nan,
                "mae": np.nan,
                "mape": np.nan,
                "r2": np.nan,
                "mean_log_likelihood": np.nan,
                "fit_time_s": fit_time,
                "predict_time_s": predict_time,
            }
        )

    # ---- Housing regression ------------------------------------------------
    X_h, y_h = data["housing"]
    X_h_tr, X_h_te, y_h_tr, y_h_te = train_test_split(
        X_h, y_h, test_size=0.2, random_state=RANDOM_STATE
    )
    reg = Pipeline(
        [
            ("prep", build_preprocessor(X_h_tr, scale=True)),
            ("model", KNeighborsRegressor(n_neighbors=25, weights="distance", metric="minkowski", p=2, n_jobs=-1)),
        ]
    )
    t0 = time.perf_counter()
    reg.fit(X_h_tr, y_h_tr)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = reg.predict(X_h_te)
    predict_time = time.perf_counter() - t0
    reg_metrics = regression_metrics(y_h_te, y_pred)
    models["KNN Regressor"] = reg
    rows.append(
        {
            "algorithm": "KNN Regressor",
            "task": "regression",
            "dataset": "California Housing",
            "production_status": "[Foundational]",
            "accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
            "specificity": np.nan,
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "log_loss": np.nan,
            "brier_score": np.nan,
            **reg_metrics,
            "mean_log_likelihood": np.nan,
            "fit_time_s": fit_time,
            "predict_time_s": predict_time,
        }
    )

    benchmark = pd.DataFrame(rows)
    return {
        "benchmark": benchmark,
        "models": models,
        "predictions": {
            "classification": {"y_true": np.asarray(y_c_te), "probs": clf_probs, "preds": clf_preds},
            "housing": {"y_true": np.asarray(y_h_te), "y_pred": np.asarray(y_pred)},
        },
        "input_schema": _numeric_schema(X_c),
    }


def save_artifacts(results: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist benchmark, models, metadata and plots."""
    out = Path(output_dir) if output_dir is not None else ARTIFACT_DIR
    (out / "plots").mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"

    benchmark: pd.DataFrame = results["benchmark"]
    benchmark.to_csv(out / "benchmark.csv", index=False)
    joblib.dump(results["models"], out / "models.joblib")
    pd.DataFrame(
        {
            "y_true": results["predictions"]["classification"]["y_true"],
            "prob_knn": results["predictions"]["classification"]["probs"]["KNN Classifier"],
        }
    ).to_csv(out / "predictions.csv", index=False)

    try:
        preds = results["predictions"]
        plot_roc_pr_curves(
            preds["classification"]["y_true"],
            preds["classification"]["probs"],
            plots_dir / "roc_pr.png",
            title="Neighbourhood classifiers — ROC / PR",
        )
        plot_confusion_matrix(
            preds["classification"]["y_true"],
            preds["classification"]["preds"]["KNN Classifier"],
            output_path=plots_dir / "confusion_knn.png",
            title="KNN Classifier — confusion matrix",
        )
        plot_regression_diagnostics(
            preds["housing"]["y_true"],
            preds["housing"]["y_pred"],
            plots_dir / "knn_regression.png",
            title="KNN Regressor — California Housing",
            target_label="MedHouseVal",
        )
    except Exception as exc:  # pragma: no cover
        print(f"[warn] diagnostic plotting skipped: {exc}")

    metadata = {
        "module": MODULE_NAME,
        "title": TITLE,
        "description": DESCRIPTION,
        "task": "mixed",
        "primary_metric": "roc_auc",
        "higher_is_better": True,
        "default_model": "KNN Classifier",
        "datasets": ["Breast Cancer Wisconsin", "California Housing"],
        "input_schema": results["input_schema"],
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "artifacts": ["benchmark.csv", "models.joblib", "metadata.json", "predictions.csv", "plots/roc_pr.png", "plots/confusion_knn.png", "plots/knn_regression.png"],
        "notes": "KNN Classifier predicts breast-cancer diagnosis (positive class = benign); KNN Regressor predicts median California house value on scaled features.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(models: dict[str, Any], inputs: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """Run one live prediction with the selected neighbourhood model."""
    name = model_name or "KNN Classifier"
    model = models.get(name)
    if model is None:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(models)}")
    row = pd.DataFrame([inputs])
    if name == "KNN Regressor":
        pred = float(model.predict(row)[0])
        return {"task": "regression", "prediction": pred, "score": pred, "label": "Predicted median house value ($100k)", "details": {"model": name}}
    prob = float(model.predict_proba(row)[0, 1])
    pred = int(prob >= 0.5)
    return {
        "task": "classification",
        "prediction": pred,
        "probability": prob,
        "score": prob,
        "label": "Benign (model positive class)" if pred == 1 else "Malignant (model negative class)",
        "details": {"model": name, "threshold": 0.5, "probability_benign": prob, "probability_malignant": 1.0 - prob},
    }


def run_pipeline(output_dir: str | Path | None = None) -> dict[str, Any]:
    results = train_and_benchmark()
    save_artifacts(results, output_dir)
    return results


def main() -> None:
    results = run_pipeline()
    benchmark = results["benchmark"]
    print(f"\n{TITLE} — benchmark\n" + "=" * 100)
    print(format_benchmark_table(benchmark.drop(columns=["task", "dataset", "production_status"])))
    clf = benchmark.dropna(subset=["roc_auc"]).sort_values("roc_auc", ascending=False)
    reg = benchmark.dropna(subset=["rmse"]).sort_values("rmse")
    if len(clf):
        print(f"\nBest classification ROC-AUC: {clf.iloc[0]['algorithm']} ({clf.iloc[0]['roc_auc']:.4f})")
    if len(reg):
        print(f"Best regression RMSE: {reg.iloc[0]['algorithm']} ({reg.iloc[0]['rmse']:.4f})")
    print(f"Artifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
