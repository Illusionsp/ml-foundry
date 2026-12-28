"""Module 10 — Meta-Ensembles: Stacking and Voting.

Demonstrates the two main ways to combine heterogeneous classifiers on an
imbalanced credit-default task:

* Stacking with out-of-fold meta-features and a Logistic Regression meta-learner
* Soft Voting (averaged predicted probabilities)
* Hard Voting (majority vote over predicted labels)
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
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (
    RANDOM_STATE,
    classification_metrics,
    format_benchmark_table,
    load_synthetic_credit,
    plot_confusion_matrix,
    plot_roc_pr_curves,
    to_jsonable,
)

warnings.filterwarnings("ignore")

MODULE_NAME = "10_meta_ensembles"
TITLE = "Meta-Ensembles: Stacking & Voting"
DESCRIPTION = (
    "Combine heterogeneous base learners with out-of-fold Stacking, probability "
    "Soft Voting and majority-vote Hard Voting."
)
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / MODULE_NAME

TRADEOFFS = [
    {
        "algorithm": "Stacking Classifier",
        "production_status": "[Production Workhorse]",
        "training_speed": "Slow; K-fold out-of-fold predictions × base learners",
        "inference_latency": "Moderate; all base learners + meta-learner",
        "scalability": "Good with parallel base learners; memory K × n",
        "missing_values": "Inherits base pipelines (imputed here)",
        "interpretability": "Moderate (meta weights + base explanations)",
        "key_hyperparameters": "estimators, final_estimator, cv, stack_method, passthrough",
    },
    {
        "algorithm": "Soft Voting",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast; base learners fit independently",
        "inference_latency": "Moderate; all base learners",
        "scalability": "High; embarrassingly parallel",
        "missing_values": "Inherits base pipelines (imputed here)",
        "interpretability": "Moderate",
        "key_hyperparameters": "estimators, weights",
    },
    {
        "algorithm": "Hard Voting",
        "production_status": "[Specialized]",
        "training_speed": "Fast; base learners fit independently",
        "inference_latency": "Moderate; all base learners",
        "scalability": "High; embarrassingly parallel",
        "missing_values": "Inherits base pipelines (imputed here)",
        "interpretability": "Moderate",
        "key_hyperparameters": "estimators, weights",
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
    """Median-impute + standardise numeric features; mode-impute + one-hot categoricals."""
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def preprocess(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[ColumnTransformer, np.ndarray, np.ndarray]:
    """Fit preprocessing on training data only."""
    pre = build_preprocessor(X_train)
    return pre, pre.fit_transform(X_train), pre.transform(X_test)


def _base_estimators() -> list[tuple[str, Any]]:
    return [
        ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        ("rf", RandomForestClassifier(n_estimators=250, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE)),
        ("gb", GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=RANDOM_STATE)),
    ]


def _classification_row(
    name: str, status: str, y_true: np.ndarray, prob: np.ndarray, fit_time: float, predict_time: float
) -> dict[str, Any]:
    pred = (prob >= 0.5).astype(int)
    metrics = classification_metrics(y_true, pred, prob)
    return {
        "algorithm": name,
        "task": "classification",
        "dataset": "Synthetic Credit Default",
        "production_status": status,
        **metrics,
        "fit_time_s": fit_time,
        "predict_time_s": predict_time,
    }


def train_and_benchmark(
    data: tuple[pd.DataFrame, pd.Series] | None = None,
) -> dict[str, Any]:
    """Train and benchmark Stacking and soft/hard Voting meta-ensembles."""
    X, y = data or load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    y_test_arr = np.asarray(y_test)
    rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}
    probs: dict[str, np.ndarray] = {}
    preds: dict[str, np.ndarray] = {}

    # ---- Stacking ----------------------------------------------------------
    stack = Pipeline(
        [
            ("prep", build_preprocessor(X_train)),
            (
                "model",
                StackingClassifier(
                    estimators=_base_estimators(),
                    final_estimator=LogisticRegression(max_iter=1000, class_weight="balanced"),
                    cv=5,
                    stack_method="predict_proba",
                    passthrough=False,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    t0 = time.perf_counter()
    stack.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    prob_stack = stack.predict_proba(X_test)[:, 1]
    predict_time = time.perf_counter() - t0
    probs["Stacking"] = prob_stack
    preds["Stacking"] = (prob_stack >= 0.5).astype(int)
    models["Stacking"] = stack
    rows.append(_classification_row("Stacking", "[Production Workhorse]", y_test_arr, prob_stack, fit_time, predict_time))

    # ---- Soft Voting -------------------------------------------------------
    vote = Pipeline(
        [
            ("prep", build_preprocessor(X_train)),
            ("model", VotingClassifier(estimators=_base_estimators(), voting="soft", n_jobs=-1)),
        ]
    )
    t0 = time.perf_counter()
    vote.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    prob_vote = vote.predict_proba(X_test)[:, 1]
    predict_time = time.perf_counter() - t0
    probs["Soft Voting"] = prob_vote
    preds["Soft Voting"] = (prob_vote >= 0.5).astype(int)
    models["Soft Voting"] = vote
    rows.append(_classification_row("Soft Voting", "[Production Workhorse]", y_test_arr, prob_vote, fit_time, predict_time))

    # ---- Hard Voting -------------------------------------------------------
    hard_vote = Pipeline(
        [
            ("prep", build_preprocessor(X_train)),
            ("model", VotingClassifier(estimators=_base_estimators(), voting="hard", n_jobs=-1)),
        ]
    )
    t0 = time.perf_counter()
    hard_vote.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred_hard = hard_vote.predict(X_test).astype(int)
    predict_time = time.perf_counter() - t0
    prob_hard = pred_hard.astype(float)
    probs["Hard Voting"] = prob_hard
    preds["Hard Voting"] = pred_hard
    models["Hard Voting"] = hard_vote
    rows.append(_classification_row("Hard Voting", "[Specialized]", y_test_arr, prob_hard, fit_time, predict_time))

    benchmark = pd.DataFrame(rows)
    return {
        "benchmark": benchmark,
        "models": models,
        "probs": probs,
        "preds": preds,
        "y_test": y_test_arr,
        "input_schema": CREDIT_SCHEMA,
        "default_model": "Stacking",
    }


def save_artifacts(results: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist benchmark, models, metadata and diagnostic plots."""
    out = Path(output_dir) if output_dir is not None else ARTIFACT_DIR
    (out / "plots").mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"

    benchmark: pd.DataFrame = results["benchmark"]
    benchmark.to_csv(out / "benchmark.csv", index=False)
    joblib.dump(results["models"], out / "models.joblib")

    probs = results["probs"]
    pd.DataFrame(
        {"y_true": results["y_test"], **{f"prob_{k.lower().replace(' ', '_')}": v for k, v in probs.items()}}
    ).to_csv(out / "predictions.csv", index=False)

    try:
        plot_roc_pr_curves(
            results["y_test"], probs, plots_dir / "roc_pr.png", title="Meta-ensembles — ROC / PR"
        )
        for name in ["Stacking", "Soft Voting", "Hard Voting"]:
            plot_confusion_matrix(
                results["y_test"],
                results["preds"][name],
                output_path=plots_dir / f"confusion_{name.lower().replace(' ', '_')}.png",
                title=f"{name} — confusion matrix",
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
        "default_model": results["default_model"],
        "datasets": ["Synthetic Credit Default"],
        "input_schema": results["input_schema"],
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "artifacts": sorted(
            ["benchmark.csv", "models.joblib", "metadata.json", "predictions.csv"]
            + [f"plots/{path.name}" for path in plots_dir.glob("*.png")]
        ),
        "notes": (
            "Stacking fits a Logistic Regression meta-learner on 5-fold out-of-fold probabilities from Logistic Regression, Random Forest and GradientBoosting base learners. "
            "Soft Voting averages base predicted probabilities; Hard Voting takes the majority vote of base predicted labels. "
            "Hard Voting exposes hard labels only, so its probability-derived Brier/log-loss columns reflect 0/1 decisions rather than calibrated probabilities. "
            "Base learners are wrapped in the same leakage-safe preprocessor fitted on the training split."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(models: dict[str, Any], inputs: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """Predict default probability or label for one applicant."""
    name = model_name or "Stacking"
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(models)}")
    row = pd.DataFrame([inputs])
    point_model = models[name]
    if hasattr(point_model, "predict_proba"):
        prob = float(point_model.predict_proba(row)[0, 1])
        pred = int(prob >= 0.5)
    else:
        pred = int(point_model.predict(row)[0])
        prob = float(pred)

    return {
        "task": "classification",
        "prediction": pred,
        "probability": prob,
        "score": prob,
        "label": "Likely default" if pred == 1 else "Low default risk",
        "details": {
            "model": name,
            "threshold": 0.5,
            "probability_default": prob,
        },
    }


def run_pipeline(output_dir: str | Path | None = None) -> dict[str, Any]:
    results = train_and_benchmark()
    save_artifacts(results, output_dir)
    return results


def main() -> None:
    results = run_pipeline()
    benchmark = results["benchmark"]
    print(f"\n{TITLE} — benchmark\n" + "=" * 120)
    print(format_benchmark_table(benchmark.drop(columns=["task", "dataset"])))
    print(f"\nArtifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
