"""Module 10 — Probability Calibration, Meta-Ensembles & Conformal Prediction. [MODERN CORE]

Demonstrates four production-critical ideas on an imbalanced credit-default
task and a regression conformal check:

* Stacking and soft/hard Voting meta-ensembles
* Platt (sigmoid), Isotonic and Beta probability calibration, judged by Brier score
* Split-conformal prediction sets for classification (with finite-sample
  coverage guarantee), split-conformal intervals and CQR for regression
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (
    RANDOM_STATE,
    BetaCalibratedClassifier,
    classification_metrics,
    format_benchmark_table,
    load_california_housing,
    load_synthetic_credit,
    plot_calibration_curves,
    plot_confusion_matrix,
    plot_roc_pr_curves,
    regression_metrics,
    to_jsonable,
)

warnings.filterwarnings("ignore")

MODULE_NAME = "10_calibration_and_meta_ensembles"
TITLE = "Calibration, Meta-Ensembles & Conformal Prediction"
DESCRIPTION = (
    "[MODERN CORE] Stacking, soft/hard voting, Platt vs Isotonic vs Beta calibration, "
    "and distribution-free conformal prediction sets, intervals and CQR."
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
    {
        "algorithm": "Platt Scaling (sigmoid)",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast; 1-D logistic fit on scores",
        "inference_latency": "Negligible",
        "scalability": "Excellent",
        "missing_values": "Inherits base model",
        "interpretability": "High (monotone two-parameter map)",
        "key_hyperparameters": "base estimator, cv, method='sigmoid'",
    },
    {
        "algorithm": "Isotonic Calibration",
        "production_status": "[Specialized]",
        "training_speed": "Fast (PAVA), but needs enough calibration data",
        "inference_latency": "Negligible (piecewise-constant lookup)",
        "scalability": "High",
        "missing_values": "Inherits base model",
        "interpretability": "Moderate–high (monotone step function)",
        "key_hyperparameters": "base estimator, cv, method='isotonic', out_of_bounds",
    },
    {
        "algorithm": "Beta Calibration",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; out-of-fold base predictions + 2-feature logistic fit",
        "inference_latency": "Negligible",
        "scalability": "High",
        "missing_values": "Inherits base model",
        "interpretability": "High (log-probability and log-complement calibration map)",
        "key_hyperparameters": "base estimator, cv, calibrator regularization",
    },
    {
        "algorithm": "Conformal Prediction",
        "production_status": "[Specialized]",
        "training_speed": "Fast; one extra calibration pass",
        "inference_latency": "Negligible on top of point predictor",
        "scalability": "Excellent; wraps any point model",
        "missing_values": "Inherits base model",
        "interpretability": "High (explicit coverage guarantee and set/interval size)",
        "key_hyperparameters": "alpha, calibration size, nonconformity score, base model",
    },
    {
        "algorithm": "CQR (Conformalized Quantile Regression)",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; fits lower and upper quantile regressors",
        "inference_latency": "Low; two quantile predictions + calibration offset",
        "scalability": "Excellent; adaptive-width intervals, wraps any quantile model",
        "missing_values": "Inherits base quantile model (native HGB handling)",
        "interpretability": "High (explicit coverage with feature-dependent interval width)",
        "key_hyperparameters": "alpha, quantile levels, base quantile model",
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

ALPHA = 0.10


def load_data() -> dict[str, Any]:
    """Load credit (classification / conformal sets) and housing (conformal intervals)."""
    X_credit, y_credit = load_synthetic_credit()
    X_housing, y_housing = load_california_housing()
    return {"credit": (X_credit, y_credit), "housing": (X_housing, y_housing)}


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
        ("hgb", HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, class_weight="balanced", early_stopping=False, random_state=RANDOM_STATE)),
    ]


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile at level 1 - alpha."""
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration scores are empty")
    level = math.ceil((n + 1) * (1.0 - alpha)) / n
    if level >= 1.0:
        return float(np.max(scores))
    return float(np.quantile(scores, level, method="higher"))


def _classification_row(
    name: str, task: str, dataset: str, status: str, y_true: np.ndarray, prob: np.ndarray, fit_time: float, predict_time: float, **extra: float
) -> dict[str, Any]:
    pred = (prob >= 0.5).astype(int)
    metrics = classification_metrics(y_true, pred, prob)
    row: dict[str, Any] = {
        "algorithm": name,
        "task": task,
        "dataset": dataset,
        "production_status": status,
        **metrics,
        "rmse": np.nan,
        "mae": np.nan,
        "mape": np.nan,
        "r2": np.nan,
        "coverage": np.nan,
        "avg_set_size": np.nan,
        "avg_interval_width": np.nan,
        "fit_time_s": fit_time,
        "predict_time_s": predict_time,
    }
    row.update(extra)
    return row


def train_and_benchmark(data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train meta-ensembles, calibrators and conformal wrappers."""
    data = data or load_data()
    rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}

    # ======================= Classification ================================
    X, y = data["credit"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    y_test_arr = np.asarray(y_test)
    probs: dict[str, np.ndarray] = {}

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
    models["Stacking"] = stack
    rows.append(_classification_row("Stacking", "classification", "Synthetic Credit Default", "[Production Workhorse]", y_test_arr, prob_stack, fit_time, predict_time))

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
    models["Soft Voting"] = vote
    rows.append(_classification_row("Soft Voting", "classification", "Synthetic Credit Default", "[Production Workhorse]", y_test_arr, prob_vote, fit_time, predict_time))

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
    models["Hard Voting"] = hard_vote
    rows.append(_classification_row("Hard Voting", "classification", "Synthetic Credit Default", "[Specialized]", y_test_arr, prob_hard, fit_time, predict_time))

    # ---- Platt (sigmoid) and Isotonic calibration -------------------------
    for method, name, status in [
        ("sigmoid", "Platt Calibration", "[Production Workhorse]"),
        ("isotonic", "Isotonic Calibration", "[Specialized]"),
    ]:
        base = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=31, class_weight="balanced", early_stopping=False, random_state=RANDOM_STATE
        )
        pipe = Pipeline(
            [
                ("prep", build_preprocessor(X_train)),
                ("model", CalibratedClassifierCV(estimator=base, method=method, cv=5, n_jobs=-1)),
            ]
        )
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        prob = pipe.predict_proba(X_test)[:, 1]
        predict_time = time.perf_counter() - t0
        probs[name] = prob
        models[name] = pipe
        rows.append(_classification_row(name, "classification", "Synthetic Credit Default", status, y_test_arr, prob, fit_time, predict_time))

    # ---- Beta calibration --------------------------------------------------
    beta_base = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=31, class_weight="balanced", early_stopping=False, random_state=RANDOM_STATE
    )
    beta_pipe = Pipeline(
        [
            ("prep", build_preprocessor(X_train)),
            ("model", BetaCalibratedClassifier(estimator=beta_base, cv=5, random_state=RANDOM_STATE)),
        ]
    )
    t0 = time.perf_counter()
    beta_pipe.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    prob_beta = beta_pipe.predict_proba(X_test)[:, 1]
    predict_time = time.perf_counter() - t0
    probs["Beta Calibration"] = prob_beta
    models["Beta Calibration"] = beta_pipe
    rows.append(_classification_row("Beta Calibration", "classification", "Synthetic Credit Default", "[Specialized]", y_test_arr, prob_beta, fit_time, predict_time))

    # ---- Split-conformal classification sets ------------------------------
    X_proper, X_cal, y_proper, y_cal = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE
    )
    conf_pre = build_preprocessor(X_proper)
    conf_base = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=31, class_weight="balanced", early_stopping=False, random_state=RANDOM_STATE
    )
    t0 = time.perf_counter()
    X_proper_t = conf_pre.fit_transform(X_proper)
    X_cal_t = conf_pre.transform(X_cal)
    X_test_t = conf_pre.transform(X_test)
    conf_base.fit(X_proper_t, y_proper)
    p_cal = conf_base.predict_proba(X_cal_t)[:, 1]
    true_cal_prob = np.where(np.asarray(y_cal) == 1, p_cal, 1.0 - p_cal)
    cal_scores = 1.0 - true_cal_prob
    q_hat = _conformal_quantile(cal_scores, ALPHA)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_test_conf = conf_base.predict_proba(X_test_t)[:, 1]
    include_1 = p_test_conf >= (1.0 - q_hat - 1e-12)
    include_0 = (1.0 - p_test_conf) >= (1.0 - q_hat - 1e-12)
    set_sizes = np.asarray(include_0, dtype=int) + np.asarray(include_1, dtype=int)
    covered = ((y_test_arr == 1) & include_1) | ((y_test_arr == 0) & include_0)
    coverage = float(np.mean(covered))
    avg_set_size = float(np.mean(set_sizes))
    predict_time = time.perf_counter() - t0
    models["Conformal Classification"] = {
        "preprocessor": conf_pre,
        "model": conf_base,
        "q_hat": q_hat,
        "alpha": ALPHA,
        "target_coverage": 1.0 - ALPHA,
        "calibration_size": len(y_cal),
    }
    conf_row = _classification_row(
        "Conformal Classification",
        "conformal_classification",
        "Synthetic Credit Default",
        "[Specialized]",
        y_test_arr,
        p_test_conf,
        fit_time,
        predict_time,
        coverage=coverage,
        avg_set_size=avg_set_size,
    )
    rows.append(conf_row)

    # ======================= Regression conformal intervals =================
    X_h, y_h = data["housing"]
    X_h_train, X_h_test, y_h_train, y_h_test = train_test_split(
        X_h, y_h, test_size=0.2, random_state=RANDOM_STATE
    )
    X_h_proper, X_h_cal, y_h_proper, y_h_cal = train_test_split(
        X_h_train, y_h_train, test_size=0.2, random_state=RANDOM_STATE
    )
    reg_pre = build_preprocessor(X_h_proper)
    reg_model = HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, early_stopping=False, random_state=RANDOM_STATE
    )
    t0 = time.perf_counter()
    reg_model.fit(reg_pre.fit_transform(X_h_proper), y_h_proper)
    cal_residuals = np.abs(np.asarray(y_h_cal) - reg_model.predict(reg_pre.transform(X_h_cal)))
    q_hat_reg = _conformal_quantile(cal_residuals, ALPHA)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_h_pred = reg_model.predict(reg_pre.transform(X_h_test))
    y_h_arr = np.asarray(y_h_test)
    lower = y_h_pred - q_hat_reg
    upper = y_h_pred + q_hat_reg
    reg_coverage = float(np.mean((y_h_arr >= lower) & (y_h_arr <= upper)))
    avg_width = float(np.mean(upper - lower))
    predict_time = time.perf_counter() - t0
    reg_metrics = regression_metrics(y_h_arr, y_h_pred)
    models["Conformal Regression"] = {
        "preprocessor": reg_pre,
        "model": reg_model,
        "q_hat": q_hat_reg,
        "alpha": ALPHA,
        "target_coverage": 1.0 - ALPHA,
    }
    rows.append(
        {
            "algorithm": "Conformal Regression",
            "task": "conformal_regression",
            "dataset": "California Housing",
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
            **reg_metrics,
            "coverage": reg_coverage,
            "avg_set_size": np.nan,
            "avg_interval_width": avg_width,
            "fit_time_s": fit_time,
            "predict_time_s": predict_time,
        }
    )

    # ---- CQR (Conformalized Quantile Regression) -------------------------
    cqr_lower = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.05, max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=False, random_state=RANDOM_STATE,
    )
    cqr_upper = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.95, max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=False, random_state=RANDOM_STATE,
    )
    t0 = time.perf_counter()
    X_hp_t = reg_pre.transform(X_h_proper)
    X_hc_t = reg_pre.transform(X_h_cal)
    X_ht_t = reg_pre.transform(X_h_test)
    cqr_lower.fit(X_hp_t, y_h_proper)
    cqr_upper.fit(X_hp_t, y_h_proper)
    cqr_cal_lower = cqr_lower.predict(X_hc_t)
    cqr_cal_upper = cqr_upper.predict(X_hc_t)
    cqr_scores = np.maximum(cqr_cal_lower - np.asarray(y_h_cal), np.asarray(y_h_cal) - cqr_cal_upper)
    q_hat_cqr = _conformal_quantile(cqr_scores, ALPHA)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    cqr_test_lower = cqr_lower.predict(X_ht_t) - q_hat_cqr
    cqr_test_upper = cqr_upper.predict(X_ht_t) + q_hat_cqr
    cqr_test_mid = 0.5 * (cqr_test_lower + cqr_test_upper)
    cqr_coverage = float(np.mean((y_h_arr >= cqr_test_lower) & (y_h_arr <= cqr_test_upper)))
    cqr_width = float(np.mean(cqr_test_upper - cqr_test_lower))
    predict_time = time.perf_counter() - t0
    cqr_metrics = regression_metrics(y_h_arr, cqr_test_mid)
    models["CQR (Conformalized Quantile Regression)"] = {
        "preprocessor": reg_pre,
        "lower_model": cqr_lower,
        "upper_model": cqr_upper,
        "q_hat": q_hat_cqr,
        "alpha": ALPHA,
        "target_coverage": 1.0 - ALPHA,
    }
    rows.append(
        {
            "algorithm": "CQR (Conformalized Quantile Regression)",
            "task": "conformal_regression",
            "dataset": "California Housing",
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
            **cqr_metrics,
            "coverage": cqr_coverage,
            "avg_set_size": np.nan,
            "avg_interval_width": cqr_width,
            "fit_time_s": fit_time,
            "predict_time_s": predict_time,
        }
    )

    benchmark = pd.DataFrame(rows)
    return {
        "benchmark": benchmark,
        "models": models,
        "probs": probs,
        "y_test": y_test_arr,
        "conformal": {
            "alpha": ALPHA,
            "q_hat_classification": q_hat,
            "q_hat_regression": q_hat_reg,
            "q_hat_cqr": q_hat_cqr,
            "cqr_coverage": cqr_coverage,
            "cqr_avg_width": cqr_width,
            "classification_coverage": coverage,
            "classification_avg_set_size": avg_set_size,
            "regression_coverage": reg_coverage,
            "regression_avg_width": avg_width,
            "set_sizes": set_sizes,
            "conformal_test_prob": p_test_conf,
        },
        "regression_interval_sample": {
            "y_true": y_h_arr[:200],
            "y_pred": y_h_pred[:200],
            "lower": lower[:200],
            "upper": upper[:200],
        },
        "cqr_interval_sample": {
            "y_true": y_h_arr[:200],
            "y_pred": cqr_test_mid[:200],
            "lower": cqr_test_lower[:200],
            "upper": cqr_test_upper[:200],
        },
        "input_schema": CREDIT_SCHEMA,
        "default_model": "Stacking",
    }


def save_artifacts(results: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist benchmark, models, calibration/conformal outputs and plots."""
    out = Path(output_dir) if output_dir is not None else ARTIFACT_DIR
    (out / "plots").mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"

    benchmark: pd.DataFrame = results["benchmark"]
    benchmark.to_csv(out / "benchmark.csv", index=False)
    joblib.dump(results["models"], out / "models.joblib")

    probs = results["probs"]
    pd.DataFrame({"y_true": results["y_test"], **{f"prob_{k.lower().replace(' ', '_')}": v for k, v in probs.items()}, "prob_conformal": results["conformal"]["conformal_test_prob"]}).to_csv(
        out / "predictions.csv", index=False
    )
    pd.DataFrame(
        {
            "conformal_set_size": results["conformal"]["set_sizes"],
            "y_true": results["y_test"],
            "p_default": results["conformal"]["conformal_test_prob"],
        }
    ).to_csv(out / "conformal_results.csv", index=False)

    try:
        plot_roc_pr_curves(
            results["y_test"], probs, plots_dir / "roc_pr.png", title="Meta-ensembles & calibrated models — ROC / PR"
        )
        calibration_probs = {k: probs[k] for k in ["Stacking", "Platt Calibration", "Isotonic Calibration", "Beta Calibration"]}
        plot_calibration_curves(
            results["y_test"], calibration_probs, plots_dir / "calibration.png", title="Reliability diagram — Platt vs Isotonic vs Stacking"
        )
        plot_confusion_matrix(
            results["y_test"], (probs["Stacking"] >= 0.5).astype(int), output_path=plots_dir / "confusion_stacking.png", title="Stacking — confusion matrix"
        )
        import matplotlib.pyplot as plt

        set_sizes = results["conformal"]["set_sizes"]
        vals, counts = np.unique(set_sizes, return_counts=True)
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.bar([str(int(v)) for v in vals], counts, color="#2563eb", alpha=0.9)
        ax.set(xlabel="Prediction-set size", ylabel="Test samples", title=f"Conformal set sizes (coverage={results['conformal']['classification_coverage']:.1%}, target={1 - results['conformal']['alpha']:.0%})")
        fig.tight_layout()
        fig.savefig(plots_dir / "conformal_sets.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        sample = results["regression_interval_sample"]
        x = np.arange(len(sample["y_true"]))
        fig, ax = plt.subplots(figsize=(12, 4.2))
        ax.fill_between(x, sample["lower"], sample["upper"], color="#93c5fd", alpha=0.45, label=f"{1 - results['conformal']['alpha']:.0%} conformal interval")
        ax.plot(x, sample["y_true"], color="#0f172a", lw=1.6, label="Actual")
        ax.plot(x, sample["y_pred"], color="#dc2626", lw=1.2, label="Predicted")
        ax.set(xlabel="Test sample", ylabel="MedHouseVal ($100k)", title="Conformal regression intervals — California Housing (first 200 test rows)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(plots_dir / "conformal_regression.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        cqr_sample = results["cqr_interval_sample"]
        x = np.arange(len(cqr_sample["y_true"]))
        fig, ax = plt.subplots(figsize=(12, 4.2))
        ax.fill_between(x, cqr_sample["lower"], cqr_sample["upper"], color="#bbf7d0", alpha=0.5, label=f"{1 - results['conformal']['alpha']:.0%} CQR interval")
        ax.plot(x, cqr_sample["y_true"], color="#0f172a", lw=1.6, label="Actual")
        ax.plot(x, cqr_sample["y_pred"], color="#dc2626", lw=1.2, label="Quantile midpoint")
        ax.set(xlabel="Test sample", ylabel="MedHouseVal ($100k)", title="CQR intervals — California Housing (first 200 test rows)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(plots_dir / "cqr_regression.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print(f"[warn] diagnostic plotting skipped: {exc}")

    calib = benchmark[benchmark["algorithm"].isin(["Platt Calibration", "Isotonic Calibration", "Beta Calibration", "Stacking", "Soft Voting", "Hard Voting"])][["algorithm", "brier_score", "log_loss", "roc_auc", "pr_auc", "f1"]]
    metadata = {
        "module": MODULE_NAME,
        "title": TITLE,
        "description": DESCRIPTION,
        "task": "mixed",
        "primary_metric": "roc_auc",
        "higher_is_better": True,
        "default_model": results["default_model"],
        "datasets": ["Synthetic Credit Default", "California Housing (conformal regression)"],
        "input_schema": results["input_schema"],
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "calibration_comparison": to_jsonable(calib.to_dict(orient="records")),
        "conformal": to_jsonable(
            {
                "alpha": results["conformal"]["alpha"],
                "target_coverage": 1.0 - results["conformal"]["alpha"],
                "q_hat_classification": results["conformal"]["q_hat_classification"],
                "q_hat_regression": results["conformal"]["q_hat_regression"],
                "q_hat_cqr": results["conformal"]["q_hat_cqr"],
                "cqr_coverage": results["conformal"]["cqr_coverage"],
                "cqr_avg_width": results["conformal"]["cqr_avg_width"],
                "classification_coverage": results["conformal"]["classification_coverage"],
                "classification_avg_set_size": results["conformal"]["classification_avg_set_size"],
                "regression_coverage": results["conformal"]["regression_coverage"],
                "regression_avg_width": results["conformal"]["regression_avg_width"],
            }
        ),
        "artifacts": ["benchmark.csv", "models.joblib", "metadata.json", "predictions.csv", "conformal_results.csv", "plots/roc_pr.png", "plots/calibration.png", "plots/confusion_stacking.png", "plots/conformal_sets.png", "plots/conformal_regression.png", "plots/cqr_regression.png"],
        "notes": (
            "Platt (sigmoid), Isotonic and Beta calibrators use 5-fold out-of-fold predictions on the training split; Brier score and log-loss are the calibration metrics. "
            "Hard Voting exposes hard labels only, so its probability column is 0/1 decisions and its Brier/log-loss are misclassification-oriented rather than calibrated. "
            "Split-conformal sets use a 20% calibration split of training and the finite-sample quantile ceil((n+1)(1-alpha))/n at alpha=0.10. "
            "Conformal classification emits sets of size 0, 1 or 2; coverage is empirically checked on the untouched test set. "
            "CQR fits 5%/95% HistGradientBoosting quantile models and conformalizes them on the calibration split, producing feature-adaptive interval widths."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(models: dict[str, Any], inputs: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """Predict default probability and a conformal prediction set for one applicant."""
    name = model_name or "Stacking"
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(models)}")
    row = pd.DataFrame([inputs])
    point_model = models[name]
    if hasattr(point_model, "predict_proba"):
        prob = float(point_model.predict_proba(row)[0, 1])
    else:
        prob = float(int(point_model.predict(row)[0]))

    # Conformal set from the dedicated split-conformal classifier.
    conf = models["Conformal Classification"]
    X_conf = conf["preprocessor"].transform(row)
    p_conf = float(conf["model"].predict_proba(X_conf)[0, 1])
    q_hat = float(conf["q_hat"])
    conformal_set = []
    if (1.0 - p_conf) >= (1.0 - q_hat - 1e-12):
        conformal_set.append(0)
    if p_conf >= (1.0 - q_hat - 1e-12):
        conformal_set.append(1)

    return {
        "task": "classification",
        "prediction": int(prob >= 0.5),
        "probability": prob,
        "score": prob,
        "label": "Likely default" if prob >= 0.5 else ("Low default risk" if name != "Hard Voting" or prob == 0 else "Likely default"),
        "details": {
            "model": name,
            "threshold": 0.5,
            "probability_default": prob,
            "conformal_probability_default": p_conf,
            "conformal_set": conformal_set,
            "conformal_set_labels": ["No default" if c == 0 else "Default" for c in conformal_set],
            "conformal_set_size": len(conformal_set),
            "conformal_alpha": conf.get("alpha", ALPHA),
            "conformal_q_hat": q_hat,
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
    print("\nCalibration comparison (lower Brier is better):")
    print(benchmark[benchmark["algorithm"].isin(["Platt Calibration", "Isotonic Calibration"])][["algorithm", "brier_score", "log_loss", "roc_auc"]].to_string(index=False))
    print("\nConformal summary:")
    for key, value in results["conformal"].items():
        if isinstance(value, (int, float, np.floating)):
            print(f"  {key}: {value:.4f}")
    print(f"\nArtifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
