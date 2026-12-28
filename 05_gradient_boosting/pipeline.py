"""Module 05 — Gradient Boosting and AdaBoost.

Benchmarks AdaBoost, classic GradientBoosting and XGBoost on an imbalanced
card-fraud dataset and reports built-in feature importance for the strongest
model.  All models share the same leakage-safe ColumnTransformer and the same
train/test split; class imbalance is handled with balanced class weights /
``scale_pos_weight``.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (
    RANDOM_STATE,
    classification_metrics,
    format_benchmark_table,
    load_synthetic_fraud,
    plot_calibration_curves,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_pr_curves,
    to_jsonable,
)

warnings.filterwarnings("ignore", category=UserWarning)

MODULE_NAME = "05_gradient_boosting"
TITLE = "Gradient Boosting & AdaBoost"
DESCRIPTION = (
    "The core boosting family: AdaBoost, classic GradientBoosting and XGBoost "
    "on imbalanced card-fraud data."
)
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / MODULE_NAME

TRADEOFFS = [
    {
        "algorithm": "AdaBoost",
        "production_status": "[Foundational]",
        "training_speed": "Fast for shallow stumps; sequential",
        "inference_latency": "Low–moderate (sum of weak learners)",
        "scalability": "Moderate; sensitive to label noise/outliers",
        "missing_values": "No (sklearn) — impute first",
        "interpretability": "Moderate (stump ensemble, feature importance)",
        "key_hyperparameters": "n_estimators, learning_rate, estimator depth",
    },
    {
        "algorithm": "GradientBoosting",
        "production_status": "[Foundational]",
        "training_speed": "Moderate; exact splits, sequential stagewise fitting",
        "inference_latency": "Low",
        "scalability": "Moderate; fine for small/medium datasets, prefer HistGBM for large n",
        "missing_values": "No (sklearn) — impute first",
        "interpretability": "Moderate–high (staged feature importance, partial dependence)",
        "key_hyperparameters": "n_estimators, learning_rate, max_depth, subsample, max_features",
    },
    {
        "algorithm": "XGBoost",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast (hist tree method, multi-threaded)",
        "inference_latency": "Very low",
        "scalability": "Excellent; GPU, distributed and out-of-core options",
        "missing_values": "Native support (default direction)",
        "interpretability": "Moderate–high (feature importance, tree inspection)",
        "key_hyperparameters": "n_estimators, max_depth, learning_rate, subsample, colsample_bytree, scale_pos_weight",
    },
]

FRAUD_SCHEMA: dict[str, Any] = {
    "fields": [
        {"name": "transaction_amount", "label": "Transaction amount ($)", "type": "number", "default": 85.0, "min": 1.0, "max": 15000.0, "step": 5.0},
        {"name": "hour", "label": "Hour of day (0–23)", "type": "int", "default": 14, "min": 0, "max": 23, "step": 1},
        {"name": "day_of_week", "label": "Day of week (0=Mon)", "type": "int", "default": 2, "min": 0, "max": 6, "step": 1},
        {"name": "merchant_category", "label": "Merchant category", "type": "select", "options": ["grocery", "online", "travel", "electronics", "restaurant", "fuel", "crypto", "gambling"], "default": "online"},
        {"name": "foreign_transaction", "label": "Foreign transaction", "type": "select", "options": [0, 1], "default": 0},
        {"name": "distance_from_home", "label": "Distance from home (km)", "type": "number", "default": 20.0, "min": 0.0, "max": 500.0, "step": 1.0},
        {"name": "velocity_24h", "label": "Transactions in last 24h", "type": "int", "default": 3, "min": 1, "max": 30, "step": 1},
        {"name": "card_present", "label": "Card present", "type": "select", "options": [0, 1], "default": 1},
        {"name": "cvv_retry", "label": "CVV retries", "type": "int", "default": 0, "min": 0, "max": 10, "step": 1},
        {"name": "account_age_days", "label": "Account age (days)", "type": "number", "default": 600, "min": 1, "max": 5000, "step": 10},
        {"name": "ratio_to_median", "label": "Amount / customer median", "type": "number", "default": 1.0, "min": 0.05, "max": 30.0, "step": 0.1},
        {"name": "device_risk_score", "label": "Device risk score (0–1)", "type": "number", "default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01},
    ]
}


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the imbalanced synthetic card-fraud dataset."""
    return load_synthetic_fraud()


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Median-impute numeric features and one-hot-encode categoricals."""
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


def preprocess(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[ColumnTransformer, np.ndarray, np.ndarray]:
    """Fit preprocessing on the training split only."""
    pre = build_preprocessor(X_train)
    return pre, pre.fit_transform(X_train), pre.transform(X_test)


def _make_estimators(scale_pos_weight: float) -> list[tuple[str, Any, str]]:
    """Build the boosting estimators with imbalance-aware settings where available."""
    from xgboost import XGBClassifier

    return [
        (
            "AdaBoost",
            AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=RANDOM_STATE),
                n_estimators=200,
                learning_rate=0.5,
                random_state=RANDOM_STATE,
            ),
            "[Foundational]",
        ),
        (
            "GradientBoosting",
            GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                random_state=RANDOM_STATE,
            ),
            "[Foundational]",
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=2.0,
                reg_lambda=1.0,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "[Production Workhorse]",
        ),
    ]


def train_and_benchmark(
    data: tuple[pd.DataFrame, pd.Series] | None = None,
) -> dict[str, Any]:
    """Train, benchmark and explain the production boosting stack."""
    X, y = data or load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    scale_pos_weight = neg / max(pos, 1)

    rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}
    probs: dict[str, np.ndarray] = {}
    preds: dict[str, np.ndarray] = {}

    for name, estimator, status in _make_estimators(scale_pos_weight):
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", estimator)])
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
                "dataset": "Synthetic Card Fraud (imbalanced)",
                "production_status": status,
                **metrics,
                "fit_time_s": fit_time,
                "predict_time_s": predict_time,
            }
        )

    benchmark = pd.DataFrame(rows)
    default_model = str(benchmark.sort_values(["pr_auc", "roc_auc"], ascending=False).iloc[0]["algorithm"])

    best_pipe = models[default_model]
    feature_names = best_pipe.named_steps["prep"].get_feature_names_out()
    feature_importance = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": best_pipe.named_steps["model"].feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "benchmark": benchmark,
        "models": models,
        "predictions": {"y_true": np.asarray(y_test), "probs": probs, "preds": preds},
        "default_model": default_model,
        "feature_importance": feature_importance,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "fraud_rate": float(y.mean()),
    }


def save_artifacts(results: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist benchmark, models, metadata and diagnostic plots."""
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

    results["feature_importance"].to_csv(out / "feature_importance.csv", index=False)

    try:
        plot_roc_pr_curves(
            preds["y_true"], preds["probs"], plots_dir / "roc_pr.png", title="Gradient boosting — ROC / PR"
        )
        plot_calibration_curves(
            preds["y_true"],
            {name: preds["probs"][name] for name in ["AdaBoost", "GradientBoosting", "XGBoost"] if name in preds["probs"]},
            output_path=plots_dir / "calibration.png",
            title="Boosted ensembles — calibration",
        )
        plot_confusion_matrix(
            preds["y_true"],
            preds["preds"][results["default_model"]],
            output_path=plots_dir / "confusion_default.png",
            title=f"{results['default_model']} — confusion matrix",
        )
        plot_feature_importance(
            results["feature_importance"].assign(
                feature=lambda d: d["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
            ).head(15),
            plots_dir / "feature_importance.png",
            title=f"Feature importance — {results['default_model']}",
        )
    except Exception as exc:  # pragma: no cover
        print(f"[warn] diagnostic plotting skipped: {exc}")

    metadata = {
        "module": MODULE_NAME,
        "title": TITLE,
        "description": DESCRIPTION,
        "task": "classification",
        "primary_metric": "pr_auc",
        "higher_is_better": True,
        "default_model": results["default_model"],
        "datasets": ["Synthetic Card Fraud (imbalanced, ~2.4% positives)"],
        "input_schema": FRAUD_SCHEMA,
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "top_features": to_jsonable(results["feature_importance"].head(15).to_dict(orient="records")),
        "artifacts": ["benchmark.csv", "models.joblib", "metadata.json", "predictions.csv", "feature_importance.csv", "plots/roc_pr.png", "plots/calibration.png", "plots/confusion_default.png", "plots/feature_importance.png"],
        "notes": (
            "PR-AUC is the primary model-selection metric because fraud is rare. "
            "Feature importance is the strongest model's built-in impurity/gain importance on the preprocessed (imputed + one-hot) feature matrix. "
            "Missing values are imputed inside the shared ColumnTransformer so every estimator — including AdaBoost — receives the same representation."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(models: dict[str, Any], inputs: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """Run one live fraud score with a saved boosting pipeline."""
    name = model_name or "XGBoost"
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(models)}")
    row = pd.DataFrame([inputs])[list(inputs.keys())]
    # Coerce select-encoded numeric fields and keep column order aligned with training.
    for col in ["foreign_transaction", "card_present", "hour", "day_of_week", "velocity_24h", "cvv_retry"]:
        if col in row:
            row[col] = pd.to_numeric(row[col], errors="coerce")
    prob = float(models[name].predict_proba(row)[0, 1])
    pred = int(prob >= 0.5)
    return {
        "task": "classification",
        "prediction": pred,
        "probability": prob,
        "score": prob,
        "label": "Flag for fraud review" if pred == 1 else "Approve / no fraud signal",
        "details": {"model": name, "threshold": 0.5, "risk_band": "High" if prob >= 0.5 else "Medium" if prob >= 0.2 else "Low"},
    }


def run_pipeline(output_dir: str | Path | None = None) -> dict[str, Any]:
    results = train_and_benchmark()
    save_artifacts(results, output_dir)
    return results


def main() -> None:
    results = run_pipeline()
    benchmark = results["benchmark"]
    print(f"\n{TITLE} — benchmark\n" + "=" * 110)
    print(format_benchmark_table(benchmark.drop(columns=["task", "dataset"])))
    best = benchmark.sort_values(["pr_auc", "roc_auc"], ascending=False).iloc[0]
    print(f"\nBest PR-AUC: {best['algorithm']} (PR-AUC={best['pr_auc']:.4f}, ROC-AUC={best['roc_auc']:.4f})")
    print(f"\nTop features ({results['default_model']}):")
    print(results["feature_importance"].head(12).to_string(index=False))
    print(f"Artifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
