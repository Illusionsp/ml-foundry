"""Module 02 — Probabilistic and Margin-Based Classifiers.

Side-by-side benchmark of Gaussian, Multinomial and Complement Naive Bayes
against Linear, RBF, Polynomial Support Vector Machines and a Gaussian Process
Classifier on the Wisconsin Diagnostic Breast Cancer dataset.  Each estimator gets its own preprocessing
pipeline so likelihood assumptions (non-negative features for Multinomial NB)
and margin geometry (standardised features for SVMs) are respected without
leakage.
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC, SVR, LinearSVR

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (
    RANDOM_STATE,
    classification_metrics,
    format_benchmark_table,
    load_breast_cancer_data,
    load_california_housing,
    plot_calibration_curves,
    plot_confusion_matrix,
    plot_regression_diagnostics,
    plot_roc_pr_curves,
    regression_metrics,
    to_jsonable,
)

MODULE_NAME = "02_probabilistic_and_margin"
TITLE = "Probabilistic & Margin-Based Classifiers"
DESCRIPTION = (
    "Generative Bayes classifiers and discriminative maximum-margin machines: "
    "fast probabilistic baselines, kernelised decision boundaries and SVM regression."
)
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / MODULE_NAME

TRADEOFFS = [
    {
        "algorithm": "Gaussian Naive Bayes",
        "production_status": "[Foundational]",
        "training_speed": "Extremely fast (single pass)",
        "inference_latency": "Microseconds",
        "scalability": "Excellent; streaming-friendly",
        "missing_values": "No — impute first",
        "interpretability": "High (class-conditional means/variances)",
        "key_hyperparameters": "var_smoothing",
    },
    {
        "algorithm": "Multinomial Naive Bayes",
        "production_status": "[Foundational]",
        "training_speed": "Extremely fast",
        "inference_latency": "Microseconds",
        "scalability": "Excellent for sparse counts",
        "missing_values": "No — impute first",
        "interpretability": "High (feature log-probabilities)",
        "key_hyperparameters": "alpha, fit_prior",
    },
    {
        "algorithm": "Complement Naive Bayes",
        "production_status": "[Specialized]",
        "training_speed": "Extremely fast",
        "inference_latency": "Microseconds",
        "scalability": "Excellent for imbalanced text/count data",
        "missing_values": "No — impute first",
        "interpretability": "High",
        "key_hyperparameters": "alpha, norm",
    },
    {
        "algorithm": "Linear Discriminant Analysis",
        "production_status": "[Foundational]",
        "training_speed": "Extremely fast (closed-form class means / pooled covariance)",
        "inference_latency": "Microseconds",
        "scalability": "Excellent; linear decision boundary",
        "missing_values": "No — impute first",
        "interpretability": "High (class means, shared covariance, linear projections)",
        "key_hyperparameters": "solver, shrinkage, priors",
    },
    {
        "algorithm": "Quadratic Discriminant Analysis",
        "production_status": "[Foundational]",
        "training_speed": "Very fast (per-class covariance estimates)",
        "inference_latency": "Low (quadratic discriminant)",
        "scalability": "Moderate; needs enough samples per class to estimate full covariance",
        "missing_values": "No — impute first",
        "interpretability": "Moderate–high (class means and covariances)",
        "key_hyperparameters": "reg_param, store_covariance",
    },
    {
        "algorithm": "Linear SVM",
        "production_status": "[Specialized]",
        "training_speed": "Fast to moderate (liblinear/libsvm)",
        "inference_latency": "Microseconds (sparse dot product)",
        "scalability": "Excellent for high-dimensional sparse data",
        "missing_values": "No — impute first",
        "interpretability": "Moderate–high (linear weights)",
        "key_hyperparameters": "C, loss, dual",
    },
    {
        "algorithm": "RBF SVM",
        "production_status": "[Production Workhorse]",
        "training_speed": "Moderate O(n²–n³) on small/medium n",
        "inference_latency": "Low–moderate (support-vector kernel sum)",
        "scalability": "Limited to ~10⁴–10⁵ rows; use Nyström/SGD for larger data",
        "missing_values": "No — impute first",
        "interpretability": "Low–moderate (support vectors, PDP/SHAP)",
        "key_hyperparameters": "C, gamma, kernel",
    },
    {
        "algorithm": "Polynomial SVM",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; slower for high degree",
        "inference_latency": "Moderate",
        "scalability": "Limited; kernel cache sensitive",
        "missing_values": "No — impute first",
        "interpretability": "Low–moderate",
        "key_hyperparameters": "degree, C, gamma, coef0",
    },
    {
        "algorithm": "Gaussian Process Classifier",
        "production_status": "[Specialized]",
        "training_speed": "Slow; kernel hyperparameter optimisation is O(n³)",
        "inference_latency": "Moderate (kernel against all training points)",
        "scalability": "Limited to small/medium n; sparse/variational GPs for larger data",
        "missing_values": "No — impute first",
        "interpretability": "Moderate (posterior uncertainty + learned kernel length-scales)",
        "key_hyperparameters": "kernel, optimizer, max_iter_predict",
    },
    {
        "algorithm": "LinearSVR",
        "production_status": "[Specialized]",
        "training_speed": "Fast; linear-time liblinear dual/coordinate descent",
        "inference_latency": "Microseconds (linear dot product)",
        "scalability": "Excellent for large n and sparse features",
        "missing_values": "No — impute first",
        "interpretability": "High (linear weights and epsilon-insensitive tube)",
        "key_hyperparameters": "epsilon, C, loss, dual, max_iter",
    },
    {
        "algorithm": "SVR (RBF)",
        "production_status": "[Specialized]",
        "training_speed": "Moderate–slow; O(n²–n³) kernel optimisation on medium n",
        "inference_latency": "Moderate (support-vector kernel sum)",
        "scalability": "Limited to ~10⁴ rows; subsample or use Nyström for larger data",
        "missing_values": "No — impute first",
        "interpretability": "Low–moderate (kernel support vectors; PDP/SHAP)",
        "key_hyperparameters": "kernel, C, epsilon, gamma",
    },
]


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the breast-cancer classification dataset."""
    return load_breast_cancer_data()


def load_regression_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load California Housing for the SVM-regression benchmark rows."""
    return load_california_housing()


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


def build_preprocessor(X: pd.DataFrame, scaler: str = "standard") -> ColumnTransformer:
    """ColumnTransformer with median imputation and the requested scaler."""
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    if scaler == "minmax":
        scale_step: Any = MinMaxScaler(clip=True)
    elif scaler == "standard":
        scale_step = StandardScaler()
    else:
        scale_step = "passthrough"
    return ColumnTransformer(
        [("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", scale_step)]), numeric)],
        remainder="drop",
    )


def preprocess(
    X_train: pd.DataFrame, X_test: pd.DataFrame, scaler: str = "standard"
) -> tuple[ColumnTransformer, np.ndarray, np.ndarray]:
    """Fit preprocessing on train only and transform both splits."""
    pre = build_preprocessor(X_train, scaler=scaler)
    return pre, pre.fit_transform(X_train), pre.transform(X_test)


def train_and_benchmark(
    data: tuple[pd.DataFrame, pd.Series] | None = None,
) -> dict[str, Any]:
    """Train and benchmark all probabilistic and margin classifiers."""
    X, y = data or load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    specs: list[tuple[str, Any, str, str]] = [
        ("Gaussian Naive Bayes", GaussianNB(), "standard", "[Foundational]"),
        ("Multinomial Naive Bayes", MultinomialNB(alpha=1.0), "minmax", "[Foundational]"),
        ("Complement Naive Bayes", ComplementNB(alpha=1.0), "minmax", "[Specialized]"),
        ("Linear Discriminant Analysis", LinearDiscriminantAnalysis(), "standard", "[Foundational]"),
        ("Quadratic Discriminant Analysis", QuadraticDiscriminantAnalysis(reg_param=0.1), "standard", "[Foundational]"),
        ("Linear SVM", SVC(kernel="linear", C=1.0, probability=True, random_state=RANDOM_STATE), "standard", "[Specialized]"),
        ("RBF SVM", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE), "standard", "[Production Workhorse]"),
        ("Polynomial SVM", SVC(kernel="poly", degree=3, C=1.0, gamma="scale", coef0=0.0, probability=True, random_state=RANDOM_STATE), "standard", "[Specialized]"),
        (
            "Gaussian Process Classifier",
            GaussianProcessClassifier(kernel=1.0 * RBF(1.0), random_state=RANDOM_STATE),
            "standard",
            "[Specialized]",
        ),
    ]

    rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}
    probs: dict[str, np.ndarray] = {}
    preds: dict[str, np.ndarray] = {}

    for name, estimator, scaler, status in specs:
        pipe = Pipeline([("prep", build_preprocessor(X_train, scaler=scaler)), ("model", estimator)])
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        predict_time = time.perf_counter() - t0
        metrics = classification_metrics(y_test, pred, prob)
        models[name] = pipe
        probs[name] = prob
        preds[name] = pred
        rows.append(
            {
                "algorithm": name,
                "task": "classification",
                "dataset": "Breast Cancer Wisconsin",
                "production_status": status,
                **metrics,
                "fit_time_s": fit_time,
                "predict_time_s": predict_time,
            }
        )

    # ---- SVM regression on a deterministic California Housing subsample ---
    X_h, y_h = load_regression_data()
    sampled_idx = X_h.sample(n=min(4000, len(X_h)), random_state=RANDOM_STATE).index
    X_h_sub = X_h.loc[sampled_idx].reset_index(drop=True)
    y_h_sub = y_h.loc[sampled_idx].reset_index(drop=True)
    X_h_tr, X_h_te, y_h_tr, y_h_te = train_test_split(
        X_h_sub, y_h_sub, test_size=0.2, random_state=RANDOM_STATE
    )
    regression_preds: dict[str, np.ndarray] = {}
    for name, estimator, status in [
        ("LinearSVR", LinearSVR(epsilon=0.2, C=1.0, max_iter=5000, random_state=RANDOM_STATE), "[Specialized]"),
        ("SVR (RBF)", SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale"), "[Specialized]"),
    ]:
        pipe = Pipeline([("prep", build_preprocessor(X_h_tr, scaler="standard")), ("model", estimator)])
        t0 = time.perf_counter()
        pipe.fit(X_h_tr, y_h_tr)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = pipe.predict(X_h_te)
        predict_time = time.perf_counter() - t0
        metrics = regression_metrics(y_h_te, pred)
        models[name] = pipe
        regression_preds[name] = np.asarray(pred)
        rows.append(
            {
                "algorithm": name,
                "task": "regression",
                "dataset": "California Housing (4,000-row subsample)",
                "production_status": status,
                **metrics,
                "fit_time_s": fit_time,
                "predict_time_s": predict_time,
            }
        )

    benchmark = pd.DataFrame(rows)
    return {
        "benchmark": benchmark,
        "models": models,
        "predictions": {"y_true": np.asarray(y_test), "probs": probs, "preds": preds},
        "regression_predictions": {"y_true": np.asarray(y_h_te), "preds": regression_preds},
        "X_test": X_test,
        "y_test": y_test,
        "input_schema": _numeric_schema(X),
    }


def save_artifacts(results: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist benchmark, fitted models, metadata and diagnostic plots."""
    out = Path(output_dir) if output_dir is not None else ARTIFACT_DIR
    (out / "plots").mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"

    benchmark: pd.DataFrame = results["benchmark"]
    benchmark.to_csv(out / "benchmark.csv", index=False)
    joblib.dump(results["models"], out / "models.joblib")

    preds = results["predictions"]
    pd.DataFrame({"y_true": preds["y_true"], **{f"prob_{k}": v for k, v in preds["probs"].items()}}).to_csv(
        out / "predictions.csv", index=False
    )
    reg_preds = results.get("regression_predictions", {})
    if reg_preds:
        pd.DataFrame(
            {
                "y_true": reg_preds["y_true"],
                **{f"pred_{k}": v for k, v in reg_preds["preds"].items()},
            }
        ).to_csv(out / "regression_predictions.csv", index=False)

    try:
        clf_bench = benchmark[benchmark["task"] == "classification"]
        top = clf_bench.sort_values("roc_auc", ascending=False)["algorithm"].tolist()
        plot_roc_pr_curves(
            preds["y_true"],
            {name: preds["probs"][name] for name in top[:3]},
            plots_dir / "roc_pr.png",
            title="Probabilistic & margin models — ROC / PR",
        )
        plot_calibration_curves(
            preds["y_true"],
            {name: preds["probs"][name] for name in ["Gaussian Naive Bayes", "RBF SVM"]},
            plots_dir / "calibration.png",
            title="Naive Bayes vs RBF SVM — calibration",
        )
        plot_confusion_matrix(
            preds["y_true"], preds["preds"]["RBF SVM"], output_path=plots_dir / "confusion_rbf_svm.png", title="RBF SVM — confusion matrix"
        )
        if reg_preds:
            plot_regression_diagnostics(
                reg_preds["y_true"],
                reg_preds["preds"]["SVR (RBF)"],
                plots_dir / "svr_diagnostics.png",
                title="SVR (RBF) — California Housing diagnostics",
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
        "default_model": "RBF SVM",
        "datasets": ["Breast Cancer Wisconsin (Diagnostic)", "California Housing (4,000-row subsample)"],
        "input_schema": results["input_schema"],
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "artifacts": ["benchmark.csv", "models.joblib", "metadata.json", "predictions.csv", "regression_predictions.csv", "plots/roc_pr.png", "plots/calibration.png", "plots/confusion_rbf_svm.png", "plots/svr_diagnostics.png"],
        "notes": (
            "Target follows sklearn load_breast_cancer: 1 = benign, 0 = malignant. "
            "Positive class in ROC/PR/F1 is benign; inspect the confusion matrix for clinical framing. "
            "LinearSVR and SVR (RBF) are benchmarked on a deterministic 4,000-row California Housing subsample because kernel SVM training scales super-linearly with n."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(models: dict[str, Any], inputs: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """Run one live prediction with the selected model."""
    name = model_name or "RBF SVM"
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(models)}")
    if name in {"LinearSVR", "SVR (RBF)"}:
        raise ValueError(
            "SVM regressors are benchmark-only on the 8-feature California Housing schema; "
            "the live form serves the 30-feature breast-cancer classifiers."
        )
    row = pd.DataFrame([inputs])
    prob_benign = float(models[name].predict_proba(row)[0, 1])
    pred = int(prob_benign >= 0.5)
    return {
        "task": "classification",
        "prediction": pred,
        "probability": prob_benign,
        "score": prob_benign,
        "label": "Benign (model positive class)" if pred == 1 else "Malignant (model negative class)",
        "details": {
            "model": name,
            "probability_benign": prob_benign,
            "probability_malignant": 1.0 - prob_benign,
            "threshold": 0.5,
        },
    }


def run_pipeline(output_dir: str | Path | None = None) -> dict[str, Any]:
    results = train_and_benchmark()
    save_artifacts(results, output_dir)
    return results


def main() -> None:
    results = run_pipeline()
    benchmark = results["benchmark"]
    print(f"\n{TITLE} — benchmark\n" + "=" * 100)
    print(format_benchmark_table(benchmark.drop(columns=["task", "dataset"])))
    best = benchmark.loc[benchmark["roc_auc"].idxmax()]
    print(f"\nBest ROC-AUC: {best['algorithm']} ({best['roc_auc']:.4f})")
    print(f"Artifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
