"""Module 01 — Linear and Generalized Linear Models.

Benchmarks OLS, Polynomial, Ridge, Lasso, ElasticNet, Huber, SGD, Bayesian
Ridge, ARD and Quantile regression (California Housing), Logistic Regression and
SGD classification (synthetic credit default), Softmax Regression (Iris), and
Poisson/Tweedie GLMs (synthetic insurance claims).  All preprocessing lives
inside sklearn Pipelines / ColumnTransformers so that imputers, scalers and
encoders are fit on training folds only.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ARDRegression,
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    LogisticRegression,
    PoissonRegressor,
    Ridge,
    SGDClassifier,
    SGDRegressor,
    TweedieRegressor,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (
    RANDOM_STATE,
    classification_metrics,
    format_benchmark_table,
    load_california_housing,
    load_iris_data,
    load_synthetic_credit,
    load_synthetic_insurance_claims,
    plot_calibration_curves,
    plot_regression_diagnostics,
    plot_roc_pr_curves,
    SMQuantileRegressor,
    regression_metrics,
    to_jsonable,
)

warnings.filterwarnings("ignore", message=".*'C' was deprecated.*")

MODULE_NAME = "01_linear_and_glm_models"
TITLE = "Linear & Generalized Linear Models"
DESCRIPTION = (
    "The transparent workhorses of applied statistics: ordinary, polynomial, "
    "penalized and stochastic-gradient linear models, logistic/softmax classification, "
    "and count/severity GLMs."
)
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / MODULE_NAME

TRADEOFFS = [
    {
        "algorithm": "OLS",
        "production_status": "[Foundational]",
        "training_speed": "Very fast (closed form / SVD)",
        "inference_latency": "Microseconds",
        "scalability": "High for n >> p; O(p^2 n) memory",
        "missing_values": "No — impute first",
        "interpretability": "High (coefficients, inference)",
        "key_hyperparameters": "fit_intercept",
    },
    {
        "algorithm": "Polynomial Regression",
        "production_status": "[Foundational]",
        "training_speed": "Fast; closed-form least squares on engineered interaction features",
        "inference_latency": "Microseconds (degree-2 feature expansion + dot product)",
        "scalability": "Moderate; feature count grows combinatorially with degree",
        "missing_values": "No — impute before expanding features",
        "interpretability": "Moderate (curved/interaction effects, less direct than linear coefficients)",
        "key_hyperparameters": "degree, interaction_only, include_bias",
    },
    {
        "algorithm": "SGD Regressor",
        "production_status": "[Specialized]",
        "training_speed": "Fast; O(n · p) online stochastic updates",
        "inference_latency": "Microseconds",
        "scalability": "Excellent; supports online / out-of-core learning with partial_fit",
        "missing_values": "No — impute first",
        "interpretability": "High (linear coefficients, learning rate diagnostics)",
        "key_hyperparameters": "loss, penalty, alpha, learning_rate, eta0, early_stopping",
    },
    {
        "algorithm": "Ridge",
        "production_status": "[Production Workhorse]",
        "training_speed": "Very fast",
        "inference_latency": "Microseconds",
        "scalability": "High; stable with correlated features",
        "missing_values": "No — impute first",
        "interpretability": "High (L2-shrunk coefficients)",
        "key_hyperparameters": "alpha",
    },
    {
        "algorithm": "Lasso",
        "production_status": "[Specialized]",
        "training_speed": "Fast (coordinate descent)",
        "inference_latency": "Microseconds, sparse dot product",
        "scalability": "High; great when p is large",
        "missing_values": "No — impute first",
        "interpretability": "Very high (sparse feature selection)",
        "key_hyperparameters": "alpha, max_iter, selection",
    },
    {
        "algorithm": "ElasticNet",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast (coordinate descent)",
        "inference_latency": "Microseconds",
        "scalability": "High; handles grouped correlated features",
        "missing_values": "No — impute first",
        "interpretability": "High (sparse, grouped selection)",
        "key_hyperparameters": "alpha, l1_ratio",
    },
    {
        "algorithm": "Huber Regression",
        "production_status": "[Specialized]",
        "training_speed": "Fast (iteratively reweighted least squares / L-BFGS)",
        "inference_latency": "Microseconds",
        "scalability": "High; robust when outliers or heavy tails contaminate targets",
        "missing_values": "No — impute first",
        "interpretability": "High (linear coefficients with outlier down-weighting)",
        "key_hyperparameters": "epsilon, alpha, max_iter",
    },
    {
        "algorithm": "Bayesian Ridge",
        "production_status": "[Specialized]",
        "training_speed": "Fast (evidence maximisation over precision hyperparameters)",
        "inference_latency": "Microseconds, plus predictive variance",
        "scalability": "High; scales like Ridge",
        "missing_values": "No — impute first",
        "interpretability": "High (posterior mean + uncertainty)",
        "key_hyperparameters": "alpha_1, alpha_2, lambda_1, lambda_2, max_iter",
    },
    {
        "algorithm": "ARD Regression",
        "production_status": "[Specialized]",
        "training_speed": "Moderate (iterative evidence maximisation per feature)",
        "inference_latency": "Microseconds, sparse coefficient vector",
        "scalability": "Good; one precision parameter per feature",
        "missing_values": "No — impute first",
        "interpretability": "High (automatic relevance / sparse linear model)",
        "key_hyperparameters": "alpha_1, alpha_2, lambda_1, lambda_2, max_iter, threshold_lambda",
    },
    {
        "algorithm": "Quantile Regression",
        "production_status": "[Specialized]",
        "training_speed": "Moderate (linear programming / IRLS on pinball loss)",
        "inference_latency": "Microseconds (linear prediction)",
        "scalability": "Moderate; heavier than least squares for very large n or p",
        "missing_values": "No — impute first",
        "interpretability": "High (conditional quantiles and prediction intervals)",
        "key_hyperparameters": "quantile, max_iter",
    },
    {
        "algorithm": "Logistic Regression",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast (lbfgs / saga)",
        "inference_latency": "Microseconds",
        "scalability": "High; millions of rows with SGD/saga",
        "missing_values": "No — impute first",
        "interpretability": "High (log-odds coefficients)",
        "key_hyperparameters": "C, penalty, class_weight, solver",
    },
    {
        "algorithm": "SGD Classifier",
        "production_status": "[Specialized]",
        "training_speed": "Fast; stochastic gradient updates with early stopping",
        "inference_latency": "Microseconds",
        "scalability": "Excellent; streaming and large-scale linear classification",
        "missing_values": "No — impute first",
        "interpretability": "High (linear log-odds weights; loss selectable)",
        "key_hyperparameters": "loss, penalty, alpha, learning_rate, eta0, early_stopping",
    },
    {
        "algorithm": "Softmax Regression",
        "production_status": "[Foundational]",
        "training_speed": "Fast (L-BFGS / multinomial logistic regression)",
        "inference_latency": "Microseconds",
        "scalability": "High; probabilistic multiclass linear baseline",
        "missing_values": "No — impute first",
        "interpretability": "High (per-class coefficients on log-odds scale)",
        "key_hyperparameters": "C, solver, max_iter, class_weight",
    },
    {
        "algorithm": "Poisson GLM",
        "production_status": "[Specialized]",
        "training_speed": "Fast (IRLS / lbfgs)",
        "inference_latency": "Microseconds",
        "scalability": "High",
        "missing_values": "No — impute first",
        "interpretability": "High (log-link rate ratios)",
        "key_hyperparameters": "alpha, max_iter",
    },
    {
        "algorithm": "Tweedie GLM",
        "production_status": "[Specialized]",
        "training_speed": "Moderate (IRLS / lbfgs)",
        "inference_latency": "Microseconds",
        "scalability": "High",
        "missing_values": "No — impute first",
        "interpretability": "High (log-link expected loss)",
        "key_hyperparameters": "power, alpha, link",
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


def load_data() -> dict[str, Any]:
    """Load the three datasets used by this module."""
    X_housing, y_housing = load_california_housing()
    X_credit, y_credit = load_synthetic_credit()
    X_insurance, y_count, y_amount = load_synthetic_insurance_claims()
    X_iris, y_iris = load_iris_data()
    return {
        "housing": (X_housing, y_housing),
        "credit": (X_credit, y_credit),
        "insurance": (X_insurance, y_count, y_amount),
        "iris": (X_iris, y_iris),
    }


def _split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def build_preprocessor(X: pd.DataFrame, scale: bool = True) -> ColumnTransformer:
    """Build a leakage-safe ColumnTransformer for a tabular feature frame."""
    numeric, categorical = _split_columns(X)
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
    """Fit the ColumnTransformer on training data and transform both splits."""
    preprocessor = build_preprocessor(X_train, scale=scale)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    return preprocessor, X_train_t, X_test_t


def _row(
    algorithm: str,
    task: str,
    dataset: str,
    production_status: str,
    fit_time: float,
    predict_time: float,
    **metrics: float,
) -> dict[str, Any]:
    return {
        "algorithm": algorithm,
        "task": task,
        "dataset": dataset,
        "production_status": production_status,
        "accuracy": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "f1": np.nan,
        "roc_auc": np.nan,
        "pr_auc": np.nan,
        "log_loss": np.nan,
        "brier_score": np.nan,
        "rmse": np.nan,
        "mae": np.nan,
        "mape": np.nan,
        "r2": np.nan,
        "fit_time_s": fit_time,
        "predict_time_s": predict_time,
        **metrics,
    }


def train_and_benchmark(data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train, time, and evaluate every algorithm in this folder."""
    data = data or load_data()
    models: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    predictions: dict[str, Any] = {}

    # ---- Regression: OLS, Ridge, Lasso, ElasticNet, Huber ----------------
    X_h, y_h = data["housing"]
    X_h_tr, X_h_te, y_h_tr, y_h_te = train_test_split(
        X_h, y_h, test_size=0.2, random_state=RANDOM_STATE
    )
    housing_estimators: list[tuple[str, Any, str]] = [
        ("OLS", LinearRegression(), "[Foundational]"),
        ("Polynomial Regression", None, "[Foundational]"),
        ("Ridge", Ridge(alpha=1.0, random_state=RANDOM_STATE), "[Production Workhorse]"),
        ("Lasso", Lasso(alpha=0.01, max_iter=10_000, random_state=RANDOM_STATE), "[Specialized]"),
        (
            "ElasticNet",
            ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10_000, random_state=RANDOM_STATE),
            "[Production Workhorse]",
        ),
        ("Huber Regression", HuberRegressor(epsilon=1.35, alpha=0.0001, max_iter=1000), "[Specialized]"),
        ("SGD Regressor", SGDRegressor(
            loss="squared_error",
            penalty="l2",
            alpha=1e-4,
            max_iter=3000,
            tol=1e-4,
            learning_rate="invscaling",
            eta0=0.01,
            power_t=0.25,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=5,
            random_state=RANDOM_STATE,
        ), "[Specialized]"),
        ("Bayesian Ridge", BayesianRidge(), "[Specialized]"),
        ("ARD Regression", ARDRegression(max_iter=300), "[Specialized]"),
        ("Quantile Regression", SMQuantileRegressor(quantile=0.5, max_iter=2000), "[Specialized]"),
    ]
    housing_preds: dict[str, np.ndarray] = {}
    for name, estimator, status in housing_estimators:
        if name == "Polynomial Regression":
            pipe = Pipeline(
                [
                    ("prep", build_preprocessor(X_h_tr, scale=True)),
                    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                    ("poly_scale", StandardScaler()),
                    ("model", LinearRegression()),
                ]
            )
        else:
            pipe = Pipeline([("prep", build_preprocessor(X_h_tr, scale=True)), ("model", estimator)])
        t0 = time.perf_counter()
        pipe.fit(X_h_tr, y_h_tr)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = pipe.predict(X_h_te)
        predict_time = time.perf_counter() - t0
        metrics = regression_metrics(y_h_te, pred)
        models[name] = pipe
        housing_preds[name] = pred
        rows.append(
            _row(name, "regression", "California Housing", status, fit_time, predict_time, **metrics)
        )
    predictions["housing"] = {"y_true": np.asarray(y_h_te), "preds": housing_preds}

    # ---- Classification: Logistic Regression & SGD Classifier -------------
    X_c, y_c = data["credit"]
    X_c_tr, X_c_te, y_c_tr, y_c_te = train_test_split(
        X_c, y_c, test_size=0.2, stratify=y_c, random_state=RANDOM_STATE
    )
    credit_specs: list[tuple[str, Any, str]] = [
        (
            "Logistic Regression",
            LogisticRegression(
                C=1.0, max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            "[Production Workhorse]",
        ),
        (
            "SGD Classifier",
            SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=1e-4,
                max_iter=3000,
                tol=1e-4,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            "[Specialized]",
        ),
    ]
    for name, estimator, status in credit_specs:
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
        if name == "Logistic Regression":
            predictions["credit"] = {
                "y_true": np.asarray(y_c_te),
                "y_prob": prob,
                "y_pred": pred,
            }
        rows.append(
            _row(
                name,
                "classification",
                "Synthetic Credit Default",
                status,
                fit_time,
                predict_time,
                **metrics,
            )
        )

    # ---- Multiclass: Softmax (multinomial logistic) Regression ------------
    X_ir, y_ir = data["iris"]
    X_ir_tr, X_ir_te, y_ir_tr, y_ir_te = train_test_split(
        X_ir, y_ir, test_size=0.2, stratify=y_ir, random_state=RANDOM_STATE
    )
    softmax_pipe = Pipeline(
        [
            ("prep", build_preprocessor(X_ir_tr, scale=True)),
            (
                "model",
                LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE),
            ),
        ]
    )
    t0 = time.perf_counter()
    softmax_pipe.fit(X_ir_tr, y_ir_tr)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    iris_proba = softmax_pipe.predict_proba(X_ir_te)
    iris_pred = softmax_pipe.predict(X_ir_te)
    predict_time = time.perf_counter() - t0
    iris_metrics = classification_metrics(y_ir_te, iris_pred, iris_proba)
    models["Softmax Regression"] = softmax_pipe
    predictions["iris"] = {
        "y_true": np.asarray(y_ir_te),
        "y_prob": np.asarray(iris_proba),
        "y_pred": np.asarray(iris_pred),
    }
    rows.append(
        _row(
            "Softmax Regression",
            "multiclass_classification",
            "Iris",
            "[Foundational]",
            fit_time,
            predict_time,
            **iris_metrics,
        )
    )

    # ---- Count / severity GLMs --------------------------------------------
    X_i, y_count, y_amount = data["insurance"]
    idx = np.arange(len(X_i))
    idx_tr, idx_te = train_test_split(idx, test_size=0.2, random_state=RANDOM_STATE)
    X_i_tr, X_i_te = X_i.iloc[idx_tr], X_i.iloc[idx_te]
    count_tr, count_te = y_count.iloc[idx_tr], y_count.iloc[idx_te]
    amount_tr, amount_te = y_amount.iloc[idx_tr], y_amount.iloc[idx_te]

    for name, estimator, target_tr, target_te, status in [
        (
            "Poisson GLM",
            PoissonRegressor(alpha=0.1, max_iter=1000),
            count_tr,
            count_te,
            "[Specialized]",
        ),
        (
            "Tweedie GLM",
            TweedieRegressor(power=1.5, alpha=0.1, link="log", max_iter=1000),
            amount_tr,
            amount_te,
            "[Specialized]",
        ),
    ]:
        pipe = Pipeline([("prep", build_preprocessor(X_i_tr, scale=True)), ("model", estimator)])
        t0 = time.perf_counter()
        pipe.fit(X_i_tr, target_tr)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = pipe.predict(X_i_te)
        predict_time = time.perf_counter() - t0
        metrics = regression_metrics(target_te, pred)
        models[name] = pipe
        predictions[name] = {"y_true": np.asarray(target_te), "y_pred": pred}
        rows.append(
            _row(
                name,
                "regression",
                "Synthetic Insurance Claims (count)" if name == "Poisson GLM" else "Synthetic Insurance Claims (amount)",
                status,
                fit_time,
                predict_time,
                **metrics,
            )
        )

    benchmark = pd.DataFrame(rows)
    return {
        "benchmark": benchmark,
        "models": models,
        "predictions": predictions,
        "data": data,
    }


def save_artifacts(results: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist benchmark metrics, fitted pipelines, metadata and diagnostic plots."""
    out = Path(output_dir) if output_dir is not None else ARTIFACT_DIR
    out.mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"
    plots_dir.mkdir(exist_ok=True)

    benchmark: pd.DataFrame = results["benchmark"]
    benchmark.to_csv(out / "benchmark.csv", index=False)
    joblib.dump(results["models"], out / "models.joblib")

    preds = results["predictions"]
    pd.DataFrame(
        {
            "y_true": preds["credit"]["y_true"],
            "y_prob": preds["credit"]["y_prob"],
            "y_pred": preds["credit"]["y_pred"],
        }
    ).to_csv(out / "predictions.csv", index=False)

    # Diagnostic plots
    try:
        plot_roc_pr_curves(
            preds["credit"]["y_true"],
            {"Logistic Regression": preds["credit"]["y_prob"]},
            plots_dir / "roc_pr.png",
            title="Logistic Regression — credit default",
        )
        plot_calibration_curves(
            preds["credit"]["y_true"],
            {"Logistic Regression": preds["credit"]["y_prob"]},
            plots_dir / "calibration.png",
            title="Logistic Regression — calibration",
        )
        plot_regression_diagnostics(
            preds["housing"]["y_true"],
            preds["housing"]["preds"]["Ridge"],
            plots_dir / "ridge_diagnostics.png",
            title="Ridge — California Housing diagnostics",
            target_label="MedHouseVal",
        )
    except Exception as exc:  # pragma: no cover - plotting must not break training
        print(f"[warn] diagnostic plotting skipped: {exc}")

    metadata = {
        "module": MODULE_NAME,
        "title": TITLE,
        "description": DESCRIPTION,
        "task": "mixed",
        "primary_metric": "roc_auc",
        "higher_is_better": True,
        "default_model": "Logistic Regression",
        "datasets": ["California Housing", "Synthetic Credit Default", "Iris", "Synthetic Insurance Claims"],
        "input_schema": CREDIT_SCHEMA,
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "artifacts": ["benchmark.csv", "models.joblib", "metadata.json", "predictions.csv", "plots/roc_pr.png", "plots/calibration.png", "plots/ridge_diagnostics.png"],
        "notes": (
            "Poisson GLM is evaluated on claim counts; Tweedie GLM (power=1.5) is evaluated on aggregate claim amount. "
            "Polynomial Regression is a degree-2 expansion on California Housing, SGD Regressor/Classifier are online linear baselines, "
            "and Softmax Regression is evaluated on the three-class Iris dataset (macro-averaged precision/recall/F1 and OVR ROC-AUC)."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(models: dict[str, Any], inputs: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """Run one live prediction against a saved pipeline."""
    name = model_name or "Logistic Regression"
    model = models.get(name)
    if model is None:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(models)}")
    row = pd.DataFrame([inputs])
    if name in {"Logistic Regression", "SGD Classifier"}:
        prob = float(model.predict_proba(row)[0, 1])
        label = "Likely default" if prob >= 0.5 else "Low default risk"
        return {
            "task": "classification",
            "prediction": int(prob >= 0.5),
            "probability": prob,
            "score": prob,
            "label": label,
            "details": {"model": name, "threshold": 0.5},
        }
    if name == "Softmax Regression":
        proba = model.predict_proba(row)[0]
        class_idx = int(np.argmax(proba))
        species = ["setosa", "versicolor", "virginica"]
        return {
            "task": "multiclass_classification",
            "prediction": class_idx,
            "probability": float(proba[class_idx]),
            "score": float(proba[class_idx]),
            "label": f"Iris species: {species[class_idx]}",
            "details": {
                "model": name,
                "class_probabilities": {species[i]: float(p) for i, p in enumerate(proba)},
            },
        }
    pred = float(model.predict(row)[0])
    label = "Predicted claim count" if name == "Poisson GLM" else "Predicted claim amount ($)" if name == "Tweedie GLM" else "Predicted median house value ($100k)"
    return {
        "task": "regression",
        "prediction": pred,
        "score": pred,
        "label": label,
        "details": {"model": name},
    }


def run_pipeline(output_dir: str | Path | None = None) -> dict[str, Any]:
    """Execute the complete benchmark and save artifacts."""
    results = train_and_benchmark()
    save_artifacts(results, output_dir)
    return results


def main() -> None:
    results = run_pipeline()
    benchmark = results["benchmark"]
    print(f"\n{TITLE} — benchmark\n" + "=" * 100)
    print(format_benchmark_table(benchmark))
    best = benchmark.loc[benchmark["roc_auc"].idxmax()] if benchmark["roc_auc"].notna().any() else None
    if best is not None:
        print(f"\nBest ROC-AUC: {best['algorithm']} ({best['roc_auc']:.4f})")
    print(f"Artifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
