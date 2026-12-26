"""Reusable, headless-friendly matplotlib visualisations for ml-foundry."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#be185d", "#4d7c0f"]
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def _save(fig: plt.Figure, output_path: str | Path | None) -> plt.Figure:
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_roc_pr_curves(
    y_true: np.ndarray | pd.Series,
    probabilities: Mapping[str, np.ndarray | pd.Series],
    output_path: str | Path | None = None,
    title: str = "ROC and Precision-Recall curves",
) -> plt.Figure:
    """Plot ROC and PR curves for one or more binary score vectors."""
    y = np.asarray(y_true).astype(int).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for idx, (name, scores) in enumerate(probabilities.items()):
        s = np.asarray(scores, dtype=float).ravel()
        color = PALETTE[idx % len(PALETTE)]
        fpr, tpr, _ = roc_curve(y, s)
        roc_auc = roc_auc_score(y, s)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})", color=color, lw=1.8)
        precision, recall, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        axes[1].plot(recall, precision, label=f"{name} (AP={ap:.3f})", color=color, lw=1.8)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#64748b", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="lower right", fontsize=8)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves")
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(loc="best", fontsize=8)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    return _save(fig, output_path)


def plot_calibration_curves(
    y_true: np.ndarray | pd.Series,
    probabilities: Mapping[str, np.ndarray | pd.Series],
    n_bins: int = 10,
    output_path: str | Path | None = None,
    title: str = "Probability calibration (reliability diagram)",
) -> plt.Figure:
    """Plot reliability diagrams plus a histogram of predicted probabilities."""
    y = np.asarray(y_true).astype(int).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#64748b", lw=1, label="Perfect calibration")
    for idx, (name, probs) in enumerate(probabilities.items()):
        p = np.clip(np.asarray(probs, dtype=float).ravel(), 1e-6, 1 - 1e-6)
        try:
            prob_true, prob_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        except Exception:
            continue
        color = PALETTE[idx % len(PALETTE)]
        axes[0].plot(prob_pred, prob_true, marker="o", ms=4, lw=1.7, color=color, label=name)
        axes[1].hist(p, bins=20, alpha=0.35, color=color, label=name)
    axes[0].set(xlabel="Mean predicted probability", ylabel="Observed frequency", title="Reliability diagram")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Predicted probability", ylabel="Count", title="Prediction distribution")
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(fontsize=8)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    return _save(fig, output_path)


def plot_shap_summary(
    shap_values: object,
    features: pd.DataFrame | np.ndarray,
    output_path: str | Path | None = None,
    max_display: int = 15,
    title: str = "SHAP summary plot",
) -> plt.Figure:
    """Render a SHAP beeswarm summary plot using shap's own plotting backend."""
    import shap  # imported lazily so lightweight modules do not require it

    fig = plt.figure(figsize=(11, 6.5))
    shap.summary_plot(
        shap_values,
        features,
        max_display=max_display,
        show=False,
        plot_size=None,
    )
    plt.title(title, fontsize=13, fontweight="bold")
    return _save(fig, output_path)


def plot_feature_importance(
    importance: pd.DataFrame,
    output_path: str | Path | None = None,
    top_n: int = 15,
    title: str = "Feature importance",
) -> plt.Figure:
    """Plot a horizontal bar chart from a DataFrame with ``feature`` and ``importance``."""
    frame = importance.head(top_n).iloc[::-1].copy()
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.38 * len(frame) + 1.2)))
    ax.barh(frame["feature"], frame["importance"], color="#2563eb", alpha=0.9)
    ax.set(xlabel="Importance", ylabel="", title=title)
    return _save(fig, output_path)


def plot_cluster_embedding(
    embedding: np.ndarray,
    labels: np.ndarray | pd.Series,
    output_path: str | Path | None = None,
    title: str = "Cluster projection (PCA 2D)",
    xlabel: str = "Component 1",
    ylabel: str = "Component 2",
) -> plt.Figure:
    """Scatter a 2-D embedding coloured by cluster label, with noise marked x."""
    emb = np.asarray(embedding, dtype=float)
    lbl = np.asarray(labels).ravel()
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    clusters = sorted([c for c in np.unique(lbl) if c != -1])
    for idx, cluster in enumerate(clusters):
        mask = lbl == cluster
        ax.scatter(
            emb[mask, 0],
            emb[mask, 1],
            s=18,
            alpha=0.75,
            color=PALETTE[idx % len(PALETTE)],
            label=f"Cluster {cluster}",
            edgecolors="none",
        )
    noise = lbl == -1
    if np.any(noise):
        ax.scatter(emb[noise, 0], emb[noise, 1], s=22, c="#64748b", marker="x", label="Noise", alpha=0.8)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.legend(fontsize=8, loc="best", ncol=2)
    return _save(fig, output_path)


def plot_confusion_matrix(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    labels: Sequence[int] = (0, 1),
    output_path: str | Path | None = None,
    title: str = "Confusion matrix",
) -> plt.Figure:
    """Plot a labelled confusion matrix."""
    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred), labels=list(labels))
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=[str(l) for l in labels],
        yticklabels=[str(l) for l in labels],
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    threshold = cm.max() / 2 if cm.size and cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > threshold else "black", fontsize=12)
    return _save(fig, output_path)


def plot_regression_diagnostics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    output_path: str | Path | None = None,
    title: str = "Regression diagnostics",
    target_label: str = "Target",
) -> plt.Figure:
    """Plot predicted-vs-actual and residual diagnostics."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].scatter(yt, yp, s=14, alpha=0.45, color="#2563eb")
    lo = float(min(yt.min(), yp.min()))
    hi = float(max(yt.max(), yp.max()))
    axes[0].plot([lo, hi], [lo, hi], linestyle="--", color="#dc2626", lw=1.2)
    axes[0].set(xlabel=f"Actual {target_label}", ylabel=f"Predicted {target_label}", title="Predicted vs actual")
    residuals = yt - yp
    axes[1].scatter(yp, residuals, s=14, alpha=0.45, color="#059669")
    axes[1].axhline(0, linestyle="--", color="#dc2626", lw=1.2)
    axes[1].set(xlabel=f"Predicted {target_label}", ylabel="Residual (actual - predicted)", title="Residual plot")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    return _save(fig, output_path)


def plot_forecast(
    dates: Sequence[object],
    actual: np.ndarray | pd.Series,
    forecasts: Mapping[str, np.ndarray | pd.Series],
    output_path: str | Path | None = None,
    title: str = "Forecast comparison",
    ylabel: str = "Value",
) -> plt.Figure:
    """Plot actual hold-out values against one or more forecast series."""
    x = pd.to_datetime(pd.Series(list(dates)))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(x, np.asarray(actual), label="Actual", color="#0f172a", lw=2.0)
    for idx, (name, pred) in enumerate(forecasts.items()):
        ax.plot(x, np.asarray(pred), label=name, lw=1.5, color=PALETTE[idx % len(PALETTE)])
    ax.set(xlabel="Date", ylabel=ylabel, title=title)
    ax.legend(fontsize=8, ncol=2)
    return _save(fig, output_path)


def plot_anomaly_scores(
    scores: Mapping[str, np.ndarray | pd.Series],
    y_true: np.ndarray | pd.Series,
    output_path: str | Path | None = None,
    title: str = "Anomaly score separation",
) -> plt.Figure:
    """Histogram of anomaly scores for normal vs anomalous observations."""
    y = np.asarray(y_true).astype(int).ravel()
    n = len(scores)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 4.2), squeeze=False)
    for ax, (name, raw) in zip(axes[0], scores.items()):
        s = np.asarray(raw, dtype=float).ravel()
        ax.hist(s[y == 0], bins=35, alpha=0.55, color="#2563eb", label="Normal", density=True)
        ax.hist(s[y == 1], bins=35, alpha=0.55, color="#dc2626", label="Anomaly", density=True)
        ax.set(title=name, xlabel="Anomaly score", ylabel="Density")
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    return _save(fig, output_path)


def plot_benchmark_bar(
    benchmark: pd.DataFrame,
    metric: str,
    output_path: str | Path | None = None,
    title: str | None = None,
    higher_is_better: bool = True,
) -> plt.Figure:
    """Bar chart of a benchmark metric across algorithms."""
    frame = benchmark.dropna(subset=[metric]).copy()
    if not higher_is_better:
        frame = frame.sort_values(metric, ascending=True)
    else:
        frame = frame.sort_values(metric, ascending=False)
    fig, ax = plt.subplots(figsize=(10, max(3.6, 0.42 * len(frame) + 1.3)))
    colors = ["#2563eb" if i == 0 else "#94a3b8" for i in range(len(frame))]
    ax.barh(frame["algorithm"].iloc[::-1], frame[metric].iloc[::-1], color=colors[::-1], alpha=0.92)
    ax.set(xlabel=metric, ylabel="", title=title or f"{metric} by algorithm")
    return _save(fig, output_path)


__all__ = [
    "plot_roc_pr_curves",
    "plot_calibration_curves",
    "plot_shap_summary",
    "plot_feature_importance",
    "plot_cluster_embedding",
    "plot_confusion_matrix",
    "plot_regression_diagnostics",
    "plot_forecast",
    "plot_anomaly_scores",
    "plot_benchmark_bar",
]
