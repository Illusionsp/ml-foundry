"""Module 03 — Instance-Based and Neighbourhood Models.

Benchmarks KNN classification and regression, Radius Neighbors and Kernel
Density Estimation.  Distance-based methods are sensitive to feature scaling,
so every estimator is wrapped in a Pipeline with median imputation, scaling and
(where needed) one-hot encoding fitted on the training split only.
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
from sklearn.neighbors import (
    KernelDensity,
    KNeighborsClassifier,
    KNeighborsRegressor,
    RadiusNeighborsClassifier,
)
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
    load_synthetic_credit,
    plot_cluster_embedding,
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
    "regression, radius-based neighbours and non-parametric kernel density estimation."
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
    {
        "algorithm": "Radius Neighbors",
        "production_status": "[Specialized]",
        "training_speed": "Instant",
        "inference_latency": "Moderate–high",
        "scalability": "Poor; radius sensitive to density and scaling",
        "missing_values": "No — impute and scale first",
        "interpretability": "Moderate; natural handling of sparse regions",
        "key_hyperparameters": "radius, weights, outlier_label",
    },
    {
        "algorithm": "Kernel Density Estimation",
        "production_status": "[Specialized]",
        "training_speed": "Fast to moderate (stores all points)",
        "inference_latency": "High; O(n) per query",
        "scalability": "Poor in high dimensions (curse of dimensionality)",
        "missing_values": "No — impute first",
        "interpretability": "Moderate–high (density surface, bandwidth)",
        "key_hyperparameters": "bandwidth, kernel, metric",
    },
]

CREDIT_SCHEMA: dict[str, Any] = {
    "fields": [
        {"name": "age", "label": "Age", "type": "int", "default": 35, "min": 18, "max": 80, "step": 1},
        {"name": "income", "label": "Annual income ($)", "type": "number", "default": 60000, "min": 15000, "max": 300000, "step": 1000},
        {"name": "employment_years", "label": "Employment years", "type": "number", "default": 5.0, "min": 0.0, "max": 45.0, "step": 0.5},
        {"name": "credit_score", "label": "Credit score", "type": "int", "default": 680, "min": 300, "max": 850, "step": 5},
        {"name": "loan_amount", "label": "Loan amount ($)", "type": "number", "default": 18000, "min": 1000, "max": 80000, "step": 500},
        {"name": "debt_to_income", "label": "Debt-to-income ratio", "type": "number", "default": 0.35, "min": 0.02, "max": 0.95, "step": 0.01},
        {"name": "utilization", "label": "Credit utilization", "type": "number", "default": 0.45, "min": 0.0, "max": 0.99, "step": 0.01},
        {"name": "num_open_accounts", "label": "Open accounts", "type": "int", "default": 5, "min": 1, "max": 20, "step": 1},
        {"name": "delinquency_count", "label": "Delinquencies", "type": "int", "default": 0, "min": 0, "max": 8, "step": 1},
        {"name": "late_payments_12m", "label": "Late payments (12m)", "type": "int", "default": 0, "min": 0, "max": 10, "step": 1},
        {"name": "home_ownership", "label": "Home ownership", "type": "select", "options": ["RENT", "MORTGAGE", "OWN"], "default": "RENT"},
        {"name": "purpose", "label": "Loan purpose", "type": "select", "options": ["debt_consolidation", "credit_card", "home_improvement", "small_business", "education"], "default": "debt_consolidation"},
    ]
}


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
    """Load cancer (classification), credit (density) and housing (regression)."""
    X_cancer, y_cancer = load_breast_cancer_data()
    X_credit, y_credit = load_synthetic_credit()
    X_housing, y_housing = load_california_housing()
    return {
        "cancer": (X_cancer, y_cancer),
        "credit": (X_credit, y_credit),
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


def _kde_features(X: pd.DataFrame) -> list[str]:
    return ["credit_score", "debt_to_income", "utilization"]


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
        (
            "Radius Neighbors",
            RadiusNeighborsClassifier(radius=4.0, weights="distance", outlier_label="most_frequent", n_jobs=-1),
            "[Specialized]",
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

    # ---- Kernel Density Estimation ----------------------------------------
    X_credit, y_credit = data["credit"]
    X_credit_tr, X_credit_te, _, _ = train_test_split(
        X_credit, y_credit, test_size=0.2, stratify=y_credit, random_state=RANDOM_STATE
    )
    kde_cols = _kde_features(X_credit)
    X_kde_tr, X_kde_te = X_credit_tr[kde_cols].copy(), X_credit_te[kde_cols].copy()
    scaler = ColumnTransformer(
        [("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), kde_cols)]
    )
    X_kde_tr_t = scaler.fit_transform(X_kde_tr)
    X_kde_te_t = scaler.transform(X_kde_te)
    kde = KernelDensity(kernel="gaussian", bandwidth=0.55, metric="euclidean")
    t0 = time.perf_counter()
    kde.fit(X_kde_tr_t)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    log_density = kde.score_samples(X_kde_te_t)
    predict_time = time.perf_counter() - t0
    models["KDE"] = {"preprocessor": scaler, "density": kde, "columns": kde_cols}
    rows.append(
        {
            "algorithm": "Kernel Density Estimation",
            "task": "density_estimation",
            "dataset": "Synthetic Credit Default (3 numeric features)",
            "production_status": "[Specialized]",
            "accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
            "specificity": np.nan,
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "log_loss": np.nan,
            "brier_score": np.nan,
            "rmse": np.nan,
            "mae": np.nan,
            "mape": np.nan,
            "r2": np.nan,
            "mean_log_likelihood": float(np.mean(log_density)),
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
            "kde": {"log_density": log_density, "X_test_2d": X_kde_te_t[:, :2]},
        },
        "kde_data": {"X_train_t": X_kde_tr_t, "X_test_t": X_kde_te_t},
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
            "prob_radius": results["predictions"]["classification"]["probs"]["Radius Neighbors"],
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
        # Density surface on a 2-D slice of the KDE feature space.
        kde = results["models"]["KDE"]["density"]
        train_t = results["kde_data"]["X_train_t"]
        grid_x, grid_y = np.meshgrid(
            np.linspace(train_t[:, 0].min(), train_t[:, 0].max(), 80),
            np.linspace(train_t[:, 1].min(), train_t[:, 1].max(), 80),
        )
        grid = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)])
        density = np.exp(kde.score_samples(grid)).reshape(grid_x.shape)
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.contourf(grid_x, grid_y, density, levels=20, cmap="viridis", alpha=0.85)
        ax.scatter(train_t[::10, 0], train_t[::10, 1], s=6, c="white", alpha=0.45, edgecolors="none")
        ax.set(xlabel="Standardised credit score", ylabel="Standardised debt-to-income", title="KDE density surface (utilization fixed at mean)")
        fig.tight_layout()
        fig.savefig(plots_dir / "kde_surface.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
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
        "datasets": ["Breast Cancer Wisconsin", "California Housing", "Synthetic Credit Default (KDE)"],
        "input_schema": results["input_schema"],
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "artifacts": ["benchmark.csv", "models.joblib", "metadata.json", "predictions.csv", "plots/roc_pr.png", "plots/confusion_knn.png", "plots/knn_regression.png", "plots/kde_surface.png"],
        "notes": "KNN and Radius Neighbors classify breast-cancer tumours (positive class = benign); KDE is unsupervised and scored with mean held-out log-likelihood on three standardised credit features.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(models: dict[str, Any], inputs: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """Run one live prediction with the selected neighbourhood model."""
    name = model_name or "KNN Classifier"
    model = models.get(name)
    if model is None:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(models)}")
    if name == "KDE":
        row = pd.DataFrame([inputs])[model["columns"]]
        log_density = float(model["density"].score_samples(model["preprocessor"].transform(row))[0])
        return {
            "task": "density_estimation",
            "prediction": log_density,
            "score": log_density,
            "label": "Log density (higher = more typical)",
            "details": {"model": name, "density": float(np.exp(log_density))},
        }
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
