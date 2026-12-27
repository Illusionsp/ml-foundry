"""Module 06 — Clustering and Customer Segmentation.

Benchmarks centroid, distribution, density, hierarchical, graph, ordering and
fuzzy clustering on a synthetic customer-segmentation dataset with five uneven clusters plus
background noise.  All numeric features are median-imputed and standardised
inside a Pipeline fitted on the full clustering sample (there is no target, so
there is no supervised leakage; the same fitted preprocessor is reused for live
cluster assignment).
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
from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS, AffinityPropagation, AgglomerativeClustering, Birch, KMeans, MeanShift, MiniBatchKMeans, SpectralClustering
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (
    RANDOM_STATE,
    FuzzyCMeans,
    clustering_metrics,
    format_benchmark_table,
    load_synthetic_clustering,
    plot_cluster_embedding,
    to_jsonable,
)

MODULE_NAME = "06_clustering_and_segmentation"
TITLE = "Clustering & Customer Segmentation"
DESCRIPTION = (
    "Unsupervised structure discovery: centroid, mixture, density, hierarchical, "
    "graph and fuzzy partitions compared with internal validity metrics."
)
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / MODULE_NAME

TRADEOFFS = [
    {
        "algorithm": "K-Means",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast; O(n · k · d · iterations)",
        "inference_latency": "Very low (nearest centroid)",
        "scalability": "High; MiniBatch variant for large n",
        "missing_values": "No — impute first",
        "interpretability": "High (centroids + distances)",
        "key_hyperparameters": "n_clusters, n_init, max_iter, init",
    },
    {
        "algorithm": "MiniBatch K-Means",
        "production_status": "[Production Workhorse]",
        "training_speed": "Very fast; constant-memory mini-batches",
        "inference_latency": "Very low",
        "scalability": "Excellent for streaming / millions of rows",
        "missing_values": "No — impute first",
        "interpretability": "High",
        "key_hyperparameters": "n_clusters, batch_size, n_init, max_iter",
    },
    {
        "algorithm": "Gaussian Mixture Model",
        "production_status": "[Production Workhorse]",
        "training_speed": "Moderate (EM iterations)",
        "inference_latency": "Low (Gaussian likelihoods)",
        "scalability": "Moderate; full covariance scales O(k · d²)",
        "missing_values": "No — impute first",
        "interpretability": "Moderate–high (soft responsibilities, covariances)",
        "key_hyperparameters": "n_components, covariance_type, reg_covar, n_init",
    },
    {
        "algorithm": "Bayesian Gaussian Mixture",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; variational EM with Dirichlet-process prior",
        "inference_latency": "Low (posterior responsibilities)",
        "scalability": "Moderate; automatic component pruning, full covariance O(k·d²)",
        "missing_values": "No — impute first",
        "interpretability": "Moderate–high (soft memberships + effective component count)",
        "key_hyperparameters": "n_components, weight_concentration_prior_type, covariance_type, n_init",
    },
    {
        "algorithm": "MeanShift",
        "production_status": "[Specialized]",
        "training_speed": "Slow; iterative mode seeking over all points",
        "inference_latency": "Moderate (find nearest mode)",
        "scalability": "Limited to small/medium n; bandwidth controls neighbourhood",
        "missing_values": "No — impute first",
        "interpretability": "High (discovered modes, no fixed k required)",
        "key_hyperparameters": "bandwidth, bin_seeding, min_bin_freq, cluster_all",
    },
    {
        "algorithm": "BIRCH",
        "production_status": "[Specialized]",
        "training_speed": "Very fast; single-pass CF-tree construction",
        "inference_latency": "Low (tree update / nearest subcluster)",
        "scalability": "Excellent for large/streaming n; bounded memory CF-tree",
        "missing_values": "No — impute first",
        "interpretability": "Moderate (subcluster statistics + hierarchical refinement)",
        "key_hyperparameters": "threshold, branching_factor, n_clusters",
    },
    {
        "algorithm": "Affinity Propagation",
        "production_status": "[Specialized]",
        "training_speed": "Slow; O(n²) message passing over all point pairs",
        "inference_latency": "Low–moderate (nearest exemplar assignment)",
        "scalability": "Limited to small/medium n; no fixed cluster count required",
        "missing_values": "No — impute first",
        "interpretability": "High (exemplar representatives + responsibility/availability messages)",
        "key_hyperparameters": "damping, preference, max_iter, affinity, random_state",
    },
    {
        "algorithm": "DBSCAN",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; O(n log n) with spatial index",
        "inference_latency": "No native predict; approximate with nearest core point",
        "scalability": "Moderate; eps sensitive in high dimensions",
        "missing_values": "No — impute first",
        "interpretability": "High (arbitrary shapes, explicit noise label)",
        "key_hyperparameters": "eps, min_samples, metric",
    },
    {
        "algorithm": "HDBSCAN",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; hierarchical density hierarchy",
        "inference_latency": "No native predict on new points in sklearn",
        "scalability": "Moderate–high; handles varying density",
        "missing_values": "No — impute first",
        "interpretability": "Moderate–high (cluster persistence, noise)",
        "key_hyperparameters": "min_cluster_size, min_samples, cluster_selection_epsilon",
    },
    {
        "algorithm": "Agglomerative (Hierarchical)",
        "production_status": "[Foundational]",
        "training_speed": "Moderate; O(n²) memory for full tree",
        "inference_latency": "No native predict; cut tree or nearest centroid",
        "scalability": "Limited to small/medium n without connectivity tricks",
        "missing_values": "No — impute first",
        "interpretability": "Very high (dendrogram, linkage)",
        "key_hyperparameters": "n_clusters, linkage, distance_threshold, metric",
    },
    {
        "algorithm": "Spectral Clustering",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; sparse graph + eigendecomposition",
        "inference_latency": "No native predict; assign new points to nearest cluster or use Nyström",
        "scalability": "Limited to small/medium n; memory grows with neighbourhood graph",
        "missing_values": "No — impute first",
        "interpretability": "Moderate (graph-cut clusters; affinity construction matters)",
        "key_hyperparameters": "n_clusters, affinity, n_neighbors, assign_labels, gamma",
    },
    {
        "algorithm": "OPTICS",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; ordering + reachability plot",
        "inference_latency": "No native predict; use cluster_dbscan-style assignment via a fitted model",
        "scalability": "Moderate; variable-density clusters, neighbourhood search",
        "missing_values": "No — impute first",
        "interpretability": "Moderate–high (reachability plot exposes density structure)",
        "key_hyperparameters": "min_samples, xi, min_cluster_size, max_eps",
    },
    {
        "algorithm": "Fuzzy C-Means",
        "production_status": "[Specialized]",
        "training_speed": "Fast (fuzzy membership updates)",
        "inference_latency": "Low (membership computation)",
        "scalability": "High; O(n · k · d) per iteration",
        "missing_values": "No — impute first",
        "interpretability": "High (soft memberships, overlap)",
        "key_hyperparameters": "n_clusters, m (fuzzifier), max_iter, tol",
    },
]

CLUSTER_SCHEMA: dict[str, Any] = {
    "fields": [
        {"name": "annual_income_k", "label": "Annual income (k$)", "type": "number", "default": 62.0, "min": 8.0, "max": 220.0, "step": 1.0},
        {"name": "spending_score", "label": "Spending score (1–100)", "type": "number", "default": 55.0, "min": 1.0, "max": 100.0, "step": 1.0},
    ]
}


def load_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Load synthetic customer-segmentation data and latent ground-truth labels."""
    return load_synthetic_clustering()


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Median-impute and standardise numeric segmentation features."""
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    return ColumnTransformer(
        [("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric)],
        remainder="drop",
    )


def preprocess(X: pd.DataFrame) -> tuple[ColumnTransformer, np.ndarray]:
    """Fit the clustering preprocessor and return the scaled matrix."""
    pre = build_preprocessor(X)
    return pre, pre.fit_transform(X)


def _make_estimators() -> list[tuple[str, Any, str]]:
    return [
        ("K-Means", KMeans(n_clusters=5, n_init=10, max_iter=300, random_state=RANDOM_STATE), "[Production Workhorse]"),
        ("MiniBatch K-Means", MiniBatchKMeans(n_clusters=5, n_init=10, batch_size=256, max_iter=300, random_state=RANDOM_STATE), "[Production Workhorse]"),
        ("Gaussian Mixture", GaussianMixture(n_components=5, covariance_type="full", reg_covar=1e-4, n_init=3, random_state=RANDOM_STATE), "[Production Workhorse]"),
        ("Bayesian Gaussian Mixture", BayesianGaussianMixture(n_components=5, covariance_type="full", weight_concentration_prior_type="dirichlet_process", n_init=2, max_iter=300, random_state=RANDOM_STATE), "[Specialized]"),
        ("MeanShift", MeanShift(bandwidth=0.4, bin_seeding=True, min_bin_freq=20, cluster_all=True, n_jobs=-1), "[Specialized]"),
        ("BIRCH", Birch(n_clusters=5, threshold=0.5, branching_factor=50), "[Specialized]"),
        ("Affinity Propagation", AffinityPropagation(damping=0.9, preference=-20.0, max_iter=300, random_state=RANDOM_STATE), "[Specialized]"),
        ("DBSCAN", DBSCAN(eps=0.15, min_samples=10, n_jobs=-1), "[Specialized]"),
        ("HDBSCAN", HDBSCAN(min_cluster_size=30, min_samples=10, cluster_selection_method="eom", copy=True), "[Specialized]"),
        ("Spectral Clustering", SpectralClustering(n_clusters=5, affinity="nearest_neighbors", n_neighbors=15, assign_labels="kmeans", random_state=RANDOM_STATE), "[Specialized]"),
        ("OPTICS", OPTICS(min_samples=10, xi=0.05, min_cluster_size=0.05, n_jobs=1), "[Specialized]"),
        ("Agglomerative (Hierarchical)", AgglomerativeClustering(n_clusters=5, linkage="ward"), "[Foundational]"),
        ("Fuzzy C-Means", FuzzyCMeans(n_clusters=5, m=2.0, max_iter=150, random_state=RANDOM_STATE), "[Specialized]"),
    ]


def train_and_benchmark(
    data: tuple[pd.DataFrame, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Fit and compare every clustering algorithm."""
    X, y_true = data or load_data()
    pre, X_t = preprocess(X)

    rows: list[dict[str, Any]] = []
    models: dict[str, Pipeline] = {}
    labels_by_model: dict[str, np.ndarray] = {}

    for name, estimator, status in _make_estimators():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("model", estimator)])
        t0 = time.perf_counter()
        pipe.fit(X)
        fit_time = time.perf_counter() - t0
        fitted = pipe.named_steps["model"]
        if hasattr(fitted, "labels_") and fitted.labels_ is not None:
            labels = np.asarray(fitted.labels_)
        else:
            labels = np.asarray(pipe.predict(X))
        t0 = time.perf_counter()
        if hasattr(fitted, "predict"):
            _ = pipe.predict(X)
            predict_time = time.perf_counter() - t0
        else:
            predict_time = 0.0
        metrics = clustering_metrics(X_t, labels, random_state=RANDOM_STATE)
        models[name] = pipe
        labels_by_model[name] = labels
        rows.append(
            {
                "algorithm": name,
                "task": "clustering",
                "dataset": "Synthetic Customer Segmentation",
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
        "labels": labels_by_model,
        "X": X,
        "X_t": X_t,
        "y_true": y_true,
        "input_schema": CLUSTER_SCHEMA,
    }


def save_artifacts(results: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist benchmark, models, metadata, cluster labels and a PCA projection."""
    out = Path(output_dir) if output_dir is not None else ARTIFACT_DIR
    (out / "plots").mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"

    benchmark: pd.DataFrame = results["benchmark"]
    benchmark.to_csv(out / "benchmark.csv", index=False)
    joblib.dump(results["models"], out / "models.joblib")

    # Cluster labels for every model (default K-Means first).
    label_frame = results["X"].copy()
    for name, labels in results["labels"].items():
        label_frame[f"cluster_{name.replace(' ', '_').replace('(', '').replace(')', '').lower()}"] = labels
    label_frame.to_csv(out / "cluster_labels.csv", index=False)

    try:
        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        embedding = pca.fit_transform(results["X_t"])
        plot_cluster_embedding(
            embedding,
            results["labels"]["K-Means"],
            plots_dir / "cluster_projection.png",
            title="K-Means segments — PCA projection",
            xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)",
            ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)",
        )
        plot_cluster_embedding(
            embedding,
            results["labels"]["DBSCAN"],
            plots_dir / "cluster_projection_dbscan.png",
            title="DBSCAN — PCA projection (noise = ×)",
            xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)",
            ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)",
        )
    except Exception as exc:  # pragma: no cover
        print(f"[warn] diagnostic plotting skipped: {exc}")

    metadata = {
        "module": MODULE_NAME,
        "title": TITLE,
        "description": DESCRIPTION,
        "task": "clustering",
        "primary_metric": "silhouette",
        "higher_is_better": True,
        "default_model": "K-Means",
        "datasets": ["Synthetic Customer Segmentation (5 uneven clusters + noise)"],
        "input_schema": results["input_schema"],
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "artifacts": ["benchmark.csv", "models.joblib", "metadata.json", "cluster_labels.csv", "plots/cluster_projection.png", "plots/cluster_projection_dbscan.png"],
        "notes": (
            "Silhouette and Davies-Bouldin are computed on standardised features with DBSCAN/HDBSCAN noise (-1) excluded. "
            "Ground-truth labels exist only for notebook diagnostics and are never used for fitting. "
            "Affinity Propagation uses preference=-20 to choose a reasonable exemplar count on this sample; its O(n²) message passing limits scalability."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(models: dict[str, Any], inputs: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """Assign a live customer record to a cluster."""
    name = model_name or "K-Means"
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(models)}")
    pipe = models[name]
    row = pd.DataFrame([inputs])
    if not hasattr(pipe.named_steps["model"], "predict"):
        raise ValueError(f"Model '{name}' has no out-of-sample predict method; choose K-Means, MiniBatch K-Means, GMM, Bayesian GMM, MeanShift, BIRCH, Affinity Propagation, Spectral or Fuzzy C-Means.")
    cluster = int(pipe.predict(row)[0])
    details: dict[str, Any] = {"model": name, "cluster": cluster}
    if hasattr(pipe.named_steps["model"], "predict_proba") and name in {"Gaussian Mixture", "Bayesian Gaussian Mixture", "Fuzzy C-Means"}:
        proba = pipe.predict_proba(row)[0]
        details["membership"] = {f"cluster_{i}": float(p) for i, p in enumerate(proba)}
    if name == "K-Means":
        centroids = pipe.named_steps["model"].cluster_centers_
        dist = np.linalg.norm(centroids - pipe.named_steps["prep"].transform(row)[0], axis=1)
        details["distance_to_centroid"] = float(dist[cluster])
    return {
        "task": "clustering",
        "prediction": cluster,
        "score": float(cluster),
        "label": f"Segment {cluster}",
        "details": details,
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
    valid = benchmark.dropna(subset=["silhouette"]).sort_values("silhouette", ascending=False)
    if len(valid):
        print(f"\nBest silhouette: {valid.iloc[0]['algorithm']} ({valid.iloc[0]['silhouette']:.4f})")
    print(f"Artifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
