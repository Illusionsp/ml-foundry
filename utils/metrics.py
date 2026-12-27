"""Metric helpers shared by every ml-foundry pipeline and the Streamlit app."""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)


def _safe_float(value: Any) -> float:
    try:
        val = float(value)
        return val if math.isfinite(val) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series | None = None,
) -> dict[str, float]:
    """Compute threshold and probability metrics for binary or multiclass tasks.

    For binary tasks ``y_score`` is a 1-D probability vector for class 1.  For
    multiclass tasks it may be a 2-D ``(n_samples, n_classes)`` probability
    matrix, in which case macro-averaged precision/recall/F1 and one-vs-rest
    ROC-AUC/PR-AUC are reported.
    """
    y_true_arr = np.asarray(y_true).astype(int).ravel()
    y_pred_arr = np.asarray(y_pred).astype(int).ravel()
    classes = np.unique(y_true_arr)
    multiclass = len(classes) > 2
    out: dict[str, float] = {
        "accuracy": _safe_float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": _safe_float(
            precision_score(
                y_true_arr,
                y_pred_arr,
                average="macro" if multiclass else "binary",
                zero_division=0,
            )
        ),
        "recall": _safe_float(
            recall_score(
                y_true_arr,
                y_pred_arr,
                average="macro" if multiclass else "binary",
                zero_division=0,
            )
        ),
        "f1": _safe_float(
            f1_score(
                y_true_arr,
                y_pred_arr,
                average="macro" if multiclass else "binary",
                zero_division=0,
            )
        ),
        "specificity": float("nan"),
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "log_loss": float("nan"),
        "brier_score": float("nan"),
    }
    if not multiclass:
        tn = int(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))
        fp = int(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
        out["specificity"] = _safe_float(tn / (tn + fp)) if (tn + fp) else float("nan")

    if y_score is None:
        return out
    scores = np.asarray(y_score, dtype=float)
    if multiclass:
        if scores.ndim == 2 and scores.shape[1] == len(classes):
            proba = np.clip(scores, 1e-6, 1.0)
            proba = proba / proba.sum(axis=1, keepdims=True)
            one_hot = (y_true_arr[:, None] == classes[None, :]).astype(float)
            out["brier_score"] = _safe_float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))
            try:
                out["log_loss"] = _safe_float(log_loss(y_true_arr, proba, labels=classes))
            except Exception:
                pass
            try:
                out["roc_auc"] = _safe_float(
                    roc_auc_score(
                        y_true_arr,
                        proba,
                        multi_class="ovr",
                        average="macro",
                        labels=classes,
                    )
                )
            except Exception:
                pass
            aps = []
            for idx, cls in enumerate(classes):
                try:
                    aps.append(average_precision_score((y_true_arr == cls).astype(int), proba[:, idx]))
                except Exception:
                    pass
            if aps:
                out["pr_auc"] = _safe_float(np.mean(aps))
        return out
    if len(classes) == 2:
        flat = scores.ravel()
        out["roc_auc"] = _safe_float(roc_auc_score(y_true_arr, flat))
        out["pr_auc"] = _safe_float(average_precision_score(y_true_arr, flat))
        clipped = np.clip(flat, 1e-6, 1.0 - 1e-6)
        out["log_loss"] = _safe_float(log_loss(y_true_arr, clipped, labels=[0, 1]))
        out["brier_score"] = _safe_float(brier_score_loss(y_true_arr, clipped))
    return out


def regression_metrics(
    y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series
) -> dict[str, float]:
    """Compute standard regression metrics (RMSE, MAE, MAPE, R2, SMAPE)."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    denom = np.where(np.abs(yt) < 1e-8, np.nan, np.abs(yt))
    mape = np.nanmean(np.abs((yt - yp) / denom)) if np.any(~np.isnan(denom)) else float("nan")
    smape_denom = np.abs(yt) + np.abs(yp)
    smape = np.mean(
        np.where(smape_denom < 1e-8, 0.0, 2.0 * np.abs(yp - yt) / np.where(smape_denom < 1e-8, 1.0, smape_denom))
    )
    return {
        "rmse": _safe_float(math.sqrt(mean_squared_error(yt, yp))),
        "mae": _safe_float(mean_absolute_error(yt, yp)),
        "mape": _safe_float(mape),
        "r2": _safe_float(r2_score(yt, yp)),
        "smape": _safe_float(smape),
    }


def clustering_metrics(
    X: np.ndarray | pd.DataFrame,
    labels: np.ndarray | pd.Series,
    sample_size: int = 2000,
    random_state: int = 42,
) -> dict[str, float]:
    """Compute internal clustering validity metrics, ignoring DBSCAN noise (-1)."""
    X_arr = np.asarray(X)
    lbl = np.asarray(labels).ravel()
    unique = np.unique(lbl)
    clusters = unique[unique != -1]
    out: dict[str, float] = {
        "n_clusters": float(len(clusters)),
        "noise_fraction": _safe_float(np.mean(lbl == -1)),
        "silhouette": float("nan"),
        "davies_bouldin": float("nan"),
        "calinski_harabasz": float("nan"),
    }
    mask = lbl != -1
    if len(clusters) >= 2 and mask.sum() > len(clusters):
        X_valid = X_arr[mask]
        y_valid = lbl[mask]
        n = len(X_valid)
        try:
            out["silhouette"] = _safe_float(
                silhouette_score(
                    X_valid,
                    y_valid,
                    sample_size=min(sample_size, n) if n > sample_size else None,
                    random_state=random_state,
                )
            )
        except Exception:
            pass
        try:
            out["davies_bouldin"] = _safe_float(davies_bouldin_score(X_valid, y_valid))
        except Exception:
            pass
        try:
            out["calinski_harabasz"] = _safe_float(calinski_harabasz_score(X_valid, y_valid))
        except Exception:
            pass
    return out


def format_benchmark_table(
    benchmark: pd.DataFrame,
    float_format: str = "%.4f",
    max_cols: int | None = None,
) -> str:
    """Render a benchmark DataFrame as a readable fixed-width text table."""
    frame = benchmark.copy()
    if max_cols is not None:
        frame = frame.iloc[:, :max_cols]
    for col in frame.columns:
        if pd.api.types.is_float_dtype(frame[col]):
            frame[col] = frame[col].map(lambda v: "—" if pd.isna(v) else format(v, ".4f"))
    return frame.to_string(index=False, na_rep="—")


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy/pandas values and NaN into strict JSON values."""
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


__all__ = [
    "classification_metrics",
    "regression_metrics",
    "clustering_metrics",
    "format_benchmark_table",
    "to_jsonable",
]
