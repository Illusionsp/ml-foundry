"""Module 04 — Decision Trees and Bagging Ensembles.

Compares a CART decision tree (Gini splitting), Bagging, Pasting, Random
Patches, Random Subspaces, Random Forests and Extremely Randomized Trees on
the imbalanced synthetic credit-default dataset.  Tree-specific preprocessing
is limited to median/mode imputation and one-hot encoding — no scaling is
required — and is fitted inside each Pipeline.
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
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier, RandomForestClassifier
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
    load_synthetic_credit,
    plot_calibration_curves,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_pr_curves,
    to_jsonable,
)

MODULE_NAME = "04_trees_and_bagging"
TITLE = "Decision Trees & Bagging Ensembles"
DESCRIPTION = (
    "Axis-aligned recursive partitioning and variance-reducing bootstrap "
    "aggregation: single CART trees, bagging/pasting and their random-patch/subspace "
    "variants versus Random Forests and Extra Trees."
)
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / MODULE_NAME

TRADEOFFS = [
    {
        "algorithm": "Decision Tree (CART, Gini)",
        "production_status": "[Foundational]",
        "training_speed": "Fast; O(n_features · n log n)",
        "inference_latency": "Microseconds (depth-bounded traversal)",
        "scalability": "Good; depth and leaf size control memory",
        "missing_values": "No (sklearn CART) — impute first",
        "interpretability": "Very high (human-readable rules)",
        "key_hyperparameters": "max_depth, min_samples_leaf, ccp_alpha, class_weight",
    },
    {
        "algorithm": "Bagging Classifier",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast; parallelisable across bootstrap trees",
        "inference_latency": "Low–moderate; averages n_estimators trees",
        "scalability": "High; embarrassing parallelism with out-of-bag evaluation",
        "missing_values": "No — impute first",
        "interpretability": "Moderate (ensemble of base trees; OOB and feature importance)",
        "key_hyperparameters": "estimator, n_estimators, max_samples, max_features, bootstrap, oob_score",
    },
    {
        "algorithm": "Pasting Classifier",
        "production_status": "[Specialized]",
        "training_speed": "Fast; parallelisable across base learners",
        "inference_latency": "Low–moderate; averages n_estimators trees",
        "scalability": "High; no duplicate rows per learner (no OOB estimate)",
        "missing_values": "No — impute first",
        "interpretability": "Moderate",
        "key_hyperparameters": "estimator, n_estimators, max_samples, max_features, bootstrap=False",
    },
    {
        "algorithm": "Random Patches (Bagging)",
        "production_status": "[Specialized]",
        "training_speed": "Fast; smaller samples and feature subsets per learner",
        "inference_latency": "Low–moderate; averages n_estimators trees",
        "scalability": "High; extra decorrelation helps wide/noisy tabular data",
        "missing_values": "No — impute first",
        "interpretability": "Moderate",
        "key_hyperparameters": "max_samples, max_features, bootstrap, bootstrap_features, n_estimators",
    },
    {
        "algorithm": "Random Subspaces (Bagging)",
        "production_status": "[Specialized]",
        "training_speed": "Fast; each learner uses a random feature subset",
        "inference_latency": "Low–moderate; averages n_estimators trees",
        "scalability": "High; useful when features are many and correlated",
        "missing_values": "No — impute first",
        "interpretability": "Moderate",
        "key_hyperparameters": "max_features, bootstrap_features, bootstrap=False, n_estimators",
    },
    {
        "algorithm": "Random Forest",
        "production_status": "[Production Workhorse]",
        "training_speed": "Moderate (parallelisable across trees)",
        "inference_latency": "Low–moderate; averages n_estimators trees",
        "scalability": "High; embarrasingly parallel, memory O(n_estimators · nodes)",
        "missing_values": "No — impute first",
        "interpretability": "Moderate (impurity / permutation importance, SHAP)",
        "key_hyperparameters": "n_estimators, max_depth, max_features, min_samples_leaf, class_weight",
    },
    {
        "algorithm": "Extra Trees",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast (random split thresholds, no sorting)",
        "inference_latency": "Low–moderate",
        "scalability": "High; lower variance than a single tree",
        "missing_values": "No — impute first",
        "interpretability": "Moderate",
        "key_hyperparameters": "n_estimators, max_features, min_samples_leaf, class_weight",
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


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the synthetic credit-default dataset."""
    return load_synthetic_credit()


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


def train_and_benchmark(
    data: tuple[pd.DataFrame, pd.Series] | None = None,
) -> dict[str, Any]:
    """Train and evaluate CART, bagging/pasting variants and forests."""
    X, y = data or load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    base_tree = DecisionTreeClassifier(
        criterion="gini", max_depth=8, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE
    )
    specs: list[tuple[str, Any, str]] = [
        (
            "Decision Tree (CART, Gini)",
            DecisionTreeClassifier(
                criterion="gini", max_depth=6, min_samples_leaf=25, class_weight="balanced", random_state=RANDOM_STATE
            ),
            "[Foundational]",
        ),
        (
            "Bagging Classifier",
            BaggingClassifier(
                estimator=base_tree,
                n_estimators=150,
                max_samples=1.0,
                max_features=1.0,
                bootstrap=True,
                bootstrap_features=False,
                oob_score=True,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "[Production Workhorse]",
        ),
        (
            "Pasting Classifier",
            BaggingClassifier(
                estimator=base_tree,
                n_estimators=150,
                max_samples=0.8,
                max_features=1.0,
                bootstrap=False,
                bootstrap_features=False,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "[Specialized]",
        ),
        (
            "Random Patches (Bagging)",
            BaggingClassifier(
                estimator=base_tree,
                n_estimators=150,
                max_samples=0.6,
                max_features=0.6,
                bootstrap=True,
                bootstrap_features=True,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "[Specialized]",
        ),
        (
            "Random Subspaces (Bagging)",
            BaggingClassifier(
                estimator=base_tree,
                n_estimators=150,
                max_samples=1.0,
                max_features=0.6,
                bootstrap=False,
                bootstrap_features=False,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "[Specialized]",
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=5,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "[Production Workhorse]",
        ),
        (
            "Extra Trees",
            ExtraTreesClassifier(
                n_estimators=300,
                min_samples_leaf=5,
                max_features="sqrt",
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "[Production Workhorse]",
        ),
    ]

    rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}
    probs: dict[str, np.ndarray] = {}
    preds: dict[str, np.ndarray] = {}

    for name, estimator, status in specs:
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
                "dataset": "Synthetic Credit Default",
                "production_status": status,
                **metrics,
                "fit_time_s": fit_time,
                "predict_time_s": predict_time,
            }
        )

    # Impurity-based feature importance from the fitted Random Forest.
    rf_pipe = models["Random Forest"]
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    benchmark = pd.DataFrame(rows)
    return {
        "benchmark": benchmark,
        "models": models,
        "predictions": {"y_true": np.asarray(y_test), "probs": probs, "preds": preds},
        "feature_importance": importance_df,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


def save_artifacts(results: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist benchmark, models, metadata and diagnostic plots."""
    out = Path(output_dir) if output_dir is not None else ARTIFACT_DIR
    (out / "plots").mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"

    benchmark: pd.DataFrame = results["benchmark"]
    benchmark.to_csv(out / "benchmark.csv", index=False)
    joblib.dump(results["models"], out / "models.joblib")
    results["feature_importance"].to_csv(out / "feature_importance.csv", index=False)

    preds = results["predictions"]
    pd.DataFrame({"y_true": preds["y_true"], **{f"prob_{k}": v for k, v in preds["probs"].items()}}).to_csv(
        out / "predictions.csv", index=False
    )

    try:
        plot_roc_pr_curves(
            preds["y_true"],
            preds["probs"],
            plots_dir / "roc_pr.png",
            title="Trees & bagging — ROC / PR",
        )
        plot_calibration_curves(
            preds["y_true"],
            {k: preds["probs"][k] for k in ["Random Forest", "Extra Trees"]},
            plots_dir / "calibration.png",
            title="Bagging ensembles — calibration",
        )
        plot_confusion_matrix(
            preds["y_true"],
            preds["preds"]["Random Forest"],
            output_path=plots_dir / "confusion_random_forest.png",
            title="Random Forest — confusion matrix",
        )
        plot_feature_importance(
            results["feature_importance"]
            .assign(feature=lambda d: d["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False))
            .head(15),
            plots_dir / "feature_importance.png",
            title="Random Forest — impurity feature importance",
        )
    except Exception as exc:  # pragma: no cover
        print(f"[warn] diagnostic plotting skipped: {exc}")

    metadata = {
        "module": MODULE_NAME,
        "title": TITLE,
        "description": DESCRIPTION,
        "task": "classification",
        "primary_metric": "roc_auc",
        "higher_is_better": True,
        "default_model": "Random Forest",
        "datasets": ["Synthetic Credit Default"],
        "input_schema": CREDIT_SCHEMA,
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "top_features": to_jsonable(results["feature_importance"].head(15).to_dict(orient="records")),
        "artifacts": ["benchmark.csv", "models.joblib", "metadata.json", "predictions.csv", "feature_importance.csv", "plots/roc_pr.png", "plots/calibration.png", "plots/confusion_random_forest.png", "plots/feature_importance.png"],
        "notes": (
            "Class weights are balanced to counter the ~8% default rate. "
            "Bagging resamples rows with replacement; Pasting samples without replacement; Random Patches bootstraps both rows and features; Random Subspaces keeps all rows and draws feature subsets without replacement. "
            "Impurity importance is biased toward high-cardinality features; use permutation or SHAP importance for production decisions."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(models: dict[str, Any], inputs: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """Run one live prediction with the selected tree or forest."""
    name = model_name or "Random Forest"
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(models)}")
    row = pd.DataFrame([inputs])
    prob = float(models[name].predict_proba(row)[0, 1])
    pred = int(prob >= 0.5)
    return {
        "task": "classification",
        "prediction": pred,
        "probability": prob,
        "score": prob,
        "label": "Likely default" if pred == 1 else "Low default risk",
        "details": {"model": name, "threshold": 0.5},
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
