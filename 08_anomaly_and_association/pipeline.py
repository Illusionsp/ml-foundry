"""Module 08 — Anomaly Detection and Association Rule Mining.

Two unsupervised families in one benchmark:

* Anomaly detection — Isolation Forest, One-Class SVM, Local Outlier Factor
  (novelty mode) and Elliptic Envelope, evaluated against planted anomalies.
* Association rules — Apriori and FP-Growth over a synthetic grocery basket,
  compared by frequent-itemset count, rule count, confidence and lift.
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
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (
    RANDOM_STATE,
    classification_metrics,
    format_benchmark_table,
    load_market_basket,
    load_synthetic_anomaly,
    plot_anomaly_scores,
    plot_roc_pr_curves,
    to_jsonable,
)

warnings.filterwarnings("ignore")

MODULE_NAME = "08_anomaly_and_association"
TITLE = "Anomaly Detection & Association Rules"
DESCRIPTION = (
    "Unsupervised outlier detection with tree, margin, density and covariance "
    "methods, plus frequent-itemset mining and association-rule ranking."
)
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / MODULE_NAME

TRADEOFFS = [
    {
        "algorithm": "Isolation Forest",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast; O(n_estimators · n log n)",
        "inference_latency": "Very low (tree ensemble path length)",
        "scalability": "Excellent; subsampling and parallel trees",
        "missing_values": "No (sklearn) — impute first",
        "interpretability": "Moderate (path length, SHAP/feature contribution)",
        "key_hyperparameters": "n_estimators, max_samples, contamination, max_features",
    },
    {
        "algorithm": "One-Class SVM",
        "production_status": "[Specialized]",
        "training_speed": "Moderate–high; O(n²–n³)",
        "inference_latency": "Moderate (kernel sum over support vectors)",
        "scalability": "Small/medium n; not for very large datasets",
        "missing_values": "No — impute first",
        "interpretability": "Low–moderate",
        "key_hyperparameters": "kernel, nu, gamma",
    },
    {
        "algorithm": "Local Outlier Factor (novelty)",
        "production_status": "[Specialized]",
        "training_speed": "Fast; KD-tree / ball-tree neighbour search",
        "inference_latency": "Moderate; k-NN query per point",
        "scalability": "Medium n; high-dimensional distances degrade",
        "missing_values": "No — impute first",
        "interpretability": "Moderate (local density ratio)",
        "key_hyperparameters": "n_neighbors, contamination, metric, novelty",
    },
    {
        "algorithm": "Elliptic Envelope",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; robust covariance (MCD)",
        "inference_latency": "Very low (Mahalanobis distance)",
        "scalability": "Low–medium; assumes elliptical unimodal inliers",
        "missing_values": "No — impute first",
        "interpretability": "High (covariance + Mahalanobis distance)",
        "key_hyperparameters": "contamination, support_fraction, random_state",
    },
    {
        "algorithm": "Apriori",
        "production_status": "[Foundational]",
        "training_speed": "Slow on dense/long baskets; repeated candidate generation",
        "inference_latency": "Not applicable (offline mining)",
        "scalability": "Limited; candidate explosion",
        "missing_values": "Not applicable",
        "interpretability": "Very high (support, confidence, lift)",
        "key_hyperparameters": "min_support, min_confidence, max_len",
    },
    {
        "algorithm": "FP-Growth",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast; compressed FP-tree, no candidate generation",
        "inference_latency": "Not applicable (offline mining)",
        "scalability": "Good for sparse transaction data",
        "missing_values": "Not applicable",
        "interpretability": "Very high (support, confidence, lift)",
        "key_hyperparameters": "min_support, min_confidence, max_len",
    },
]

ANOMALY_SCHEMA: dict[str, Any] = {
    "fields": [
        {"name": "amount_zscore", "label": "Amount z-score", "type": "number", "default": 0.0, "min": -10.0, "max": 10.0, "step": 0.1},
        {"name": "velocity_24h", "label": "Transactions / 24h", "type": "number", "default": 4.0, "min": 0.0, "max": 30.0, "step": 0.5},
        {"name": "distance_from_home", "label": "Distance from home (km)", "type": "number", "default": 4.0, "min": 0.0, "max": 100.0, "step": 0.5},
        {"name": "device_risk_score", "label": "Device risk score (0–10)", "type": "number", "default": 2.8, "min": 0.0, "max": 10.0, "step": 0.1},
        {"name": "failed_logins", "label": "Failed logins", "type": "int", "default": 0, "min": 0, "max": 15, "step": 1},
    ]
}


def load_data() -> dict[str, Any]:
    """Load anomaly data and market-basket transactions."""
    X_anomaly, y_anomaly = load_synthetic_anomaly()
    transactions = load_market_basket()
    return {"anomaly": (X_anomaly, y_anomaly), "basket": transactions}


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Median-impute and standardise numeric anomaly features."""
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    return ColumnTransformer(
        [("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric)],
        remainder="drop",
    )


def preprocess(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[ColumnTransformer, np.ndarray, np.ndarray]:
    """Fit imputation + scaling on training data only."""
    pre = build_preprocessor(X_train)
    return pre, pre.fit_transform(X_train), pre.transform(X_test)


def _make_anomaly_estimators() -> list[tuple[str, Any, str]]:
    return [
        ("Isolation Forest", IsolationForest(n_estimators=200, contamination=0.05, max_samples="auto", random_state=RANDOM_STATE, n_jobs=-1), "[Production Workhorse]"),
        ("One-Class SVM", OneClassSVM(kernel="rbf", nu=0.05, gamma="scale"), "[Specialized]"),
        ("Local Outlier Factor", LocalOutlierFactor(n_neighbors=35, contamination=0.05, novelty=True, n_jobs=-1), "[Specialized]"),
        ("Elliptic Envelope", EllipticEnvelope(contamination=0.05, random_state=RANDOM_STATE), "[Specialized]"),
    ]


def _association_rules(
    transactions: list[list[str]], min_support: float = 0.03, min_confidence: float = 0.5, max_len: int = 3
) -> dict[str, Any]:
    """Mine frequent itemsets and rules with both Apriori and FP-Growth."""
    from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
    from mlxtend.preprocessing import TransactionEncoder

    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    basket = pd.DataFrame(te_ary, columns=te.columns_)

    results: dict[str, Any] = {"n_transactions": len(transactions), "n_items": int(basket.shape[1]), "rules": {}}
    rows: list[dict[str, Any]] = []
    for name, miner, status in [
        ("Apriori", apriori, "[Foundational]"),
        ("FP-Growth", fpgrowth, "[Production Workhorse]"),
    ]:
        t0 = time.perf_counter()
        frequent = miner(basket, min_support=min_support, use_colnames=True, max_len=max_len)
        fit_time = time.perf_counter() - t0
        try:
            rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence, num_itemsets=len(frequent))
        except TypeError:
            rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
        rules = rules[rules["lift"] > 1.0].copy()
        rules["antecedent"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
        rules["consequent"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
        rules = rules.sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)
        results["rules"][name] = rules
        rows.append(
            {
                "algorithm": name,
                "task": "association_rules",
                "dataset": "Synthetic Market Basket",
                "production_status": status,
                "accuracy": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "f1": np.nan,
                "roc_auc": np.nan,
                "pr_auc": np.nan,
                "n_itemsets": int(len(frequent)),
                "n_rules": int(len(rules)),
                "avg_confidence": float(rules["confidence"].mean()) if len(rules) else np.nan,
                "avg_lift": float(rules["lift"].mean()) if len(rules) else np.nan,
                "fit_time_s": fit_time,
                "predict_time_s": 0.0,
            }
        )
    results["rows"] = rows
    return results


def train_and_benchmark(data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Benchmark anomaly detectors and association-rule miners."""
    data = data or load_data()
    X, y = data["anomaly"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}
    scores: dict[str, np.ndarray] = {}
    preds: dict[str, np.ndarray] = {}

    for name, estimator, status in _make_anomaly_estimators():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", estimator)])
        t0 = time.perf_counter()
        pipe.fit(X_train)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        # Higher score = more anomalous. sklearn's decision_function is higher for inliers.
        score = -pipe.decision_function(X_test)
        pred = (score >= 0.0).astype(int)
        predict_time = time.perf_counter() - t0
        metrics = classification_metrics(y_test, pred, score)
        models[name] = pipe
        scores[name] = score
        preds[name] = pred
        rows.append(
            {
                "algorithm": name,
                "task": "anomaly_detection",
                "dataset": "Synthetic Transaction Anomalies",
                "production_status": status,
                **metrics,
                "n_itemsets": np.nan,
                "n_rules": np.nan,
                "avg_confidence": np.nan,
                "avg_lift": np.nan,
                "fit_time_s": fit_time,
                "predict_time_s": predict_time,
            }
        )

    association = _association_rules(data["basket"])
    rows.extend(association["rows"])
    benchmark = pd.DataFrame(rows)

    anomaly_bench = benchmark[benchmark["task"] == "anomaly_detection"].sort_values("roc_auc", ascending=False)
    default_model = str(anomaly_bench.iloc[0]["algorithm"]) if len(anomaly_bench) else "Isolation Forest"

    return {
        "benchmark": benchmark,
        "models": models,
        "predictions": {"y_true": np.asarray(y_test), "scores": scores, "preds": preds},
        "association": association,
        "default_model": default_model,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


def save_artifacts(results: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist benchmark, models, metadata, association rules and plots."""
    out = Path(output_dir) if output_dir is not None else ARTIFACT_DIR
    (out / "plots").mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"

    benchmark: pd.DataFrame = results["benchmark"]
    benchmark.to_csv(out / "benchmark.csv", index=False)
    joblib.dump(results["models"], out / "models.joblib")

    preds = results["predictions"]
    pd.DataFrame({"y_true": preds["y_true"], **{f"score_{k}": v for k, v in preds["scores"].items()}}).to_csv(
        out / "predictions.csv", index=False
    )

    top_rules: dict[str, list[dict[str, Any]]] = {}
    for name, rules in results["association"]["rules"].items():
        fname = f"rules_{name.lower().replace('-', '').replace(' ', '_')}.csv"
        cols = ["antecedent", "consequent", "support", "confidence", "lift"]
        rules[cols].to_csv(out / fname, index=False)
        top_rules[name] = to_jsonable(rules[cols].head(10).to_dict(orient="records"))

    try:
        plot_roc_pr_curves(
            preds["y_true"], preds["scores"], plots_dir / "roc_pr.png", title="Anomaly detectors — ROC / PR"
        )
        plot_anomaly_scores(
            preds["scores"], preds["y_true"], plots_dir / "anomaly_scores.png", title="Anomaly score separation (test set)"
        )
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for ax, (name, rules) in zip(axes, results["association"]["rules"].items()):
            top = rules.head(8).iloc[::-1]
            labels = [f"{a} → {c}" for a, c in zip(top["antecedent"], top["consequent"])]
            ax.barh(labels, top["lift"], color="#2563eb", alpha=0.88)
            ax.axvline(1.0, color="#dc2626", linestyle="--", lw=1)
            ax.set(title=f"{name} — top rules by lift", xlabel="Lift")
        fig.tight_layout()
        fig.savefig(plots_dir / "association_rules.png", dpi=150, bbox_inches="tight")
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
        "default_model": results["default_model"],
        "datasets": ["Synthetic Transaction Anomalies (5% outliers)", "Synthetic Market Basket (600 transactions, 18 items)"],
        "input_schema": ANOMALY_SCHEMA,
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "top_rules": top_rules,
        "artifacts": ["benchmark.csv", "models.joblib", "metadata.json", "predictions.csv", "rules_apriori.csv", "rules_fpgrowth.csv", "plots/roc_pr.png", "plots/anomaly_scores.png", "plots/association_rules.png"],
        "notes": (
            "Anomaly detectors are fit unsupervised on the training split (contamination/nu = 0.05) and evaluated against planted labels. "
            "Scores are negated sklearn decision_function values so that higher always means more anomalous. "
            "Association-rule metrics are not comparable to classification metrics; they are reported in separate columns."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(models: dict[str, Any], inputs: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """Score a live transaction for anomaly risk."""
    name = model_name or "Isolation Forest"
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(models)}")
    row = pd.DataFrame([inputs])
    pipe = models[name]
    score = float(-pipe.decision_function(row)[0])
    pred = int(score >= 0.0)
    return {
        "task": "anomaly_detection",
        "prediction": pred,
        "probability": float(1.0 / (1.0 + np.exp(-score))) if score < 50 else 1.0,
        "score": score,
        "label": "Anomaly — investigate" if pred == 1 else "Normal — no anomaly signal",
        "details": {"model": name, "anomaly_score": score, "threshold": 0.0},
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
    anomaly = benchmark[benchmark["task"] == "anomaly_detection"].sort_values("roc_auc", ascending=False)
    assoc = benchmark[benchmark["task"] == "association_rules"].sort_values("n_rules", ascending=False)
    if len(anomaly):
        print(f"\nBest anomaly ROC-AUC: {anomaly.iloc[0]['algorithm']} ({anomaly.iloc[0]['roc_auc']:.4f})")
    if len(assoc):
        print(f"Most association rules: {assoc.iloc[0]['algorithm']} ({int(assoc.iloc[0]['n_rules'])} rules)")
    print(f"Artifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
