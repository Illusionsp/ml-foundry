"""Module 07 — Dimensionality Reduction and Manifold Learning.

Compares PCA, Incremental PCA, Kernel PCA, Truncated SVD, FastICA, Factor
Analysis, NMF, PLS, Isomap, LLE, Classical MDS, Gaussian Random Projection,
t-SNE, UMAP and Mutual-Information feature selection on the 30-feature
breast-cancer dataset.
Supervised downstream accuracy uses a leakage-safe Logistic Regression trained
on training embeddings; trustworthiness measures local-neighbourhood fidelity.
t-SNE and Classical MDS are transductive, so their downstream scores are
cross-validated on the training embedding and the limitation is reported.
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
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF, PCA, FactorAnalysis, FastICA, IncrementalPCA, KernelPCA, TruncatedSVD
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import MDS, TSNE, Isomap, LocallyLinearEmbedding, trustworthiness
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.random_projection import GaussianRandomProjection

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (
    RANDOM_STATE,
    PLSRegressionTransformer,
    classification_metrics,
    format_benchmark_table,
    load_breast_cancer_data,
    plot_feature_importance,
    plot_roc_pr_curves,
    to_jsonable,
)

warnings.filterwarnings("ignore")

MODULE_NAME = "07_dimensionality_and_manifolds"
TITLE = "Dimensionality Reduction & Manifold Learning"
DESCRIPTION = (
    "Linear, random-projection, latent-factor, kernel, sparse SVD, neighbourhood "
    "embeddings and information-theoretic feature selection for high-dimensional tabular data."
)
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / MODULE_NAME

TRADEOFFS = [
    {
        "algorithm": "PCA",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast (randomized SVD / full SVD)",
        "inference_latency": "Microseconds (matrix multiply)",
        "scalability": "High; randomized solver for large n/p",
        "missing_values": "No — impute first",
        "interpretability": "High (variance explained, loadings)",
        "key_hyperparameters": "n_components, svd_solver, whiten",
    },
    {
        "algorithm": "Incremental PCA",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast; streaming mini-batches",
        "inference_latency": "Microseconds",
        "scalability": "Excellent for out-of-core / large n",
        "missing_values": "No — impute first",
        "interpretability": "High",
        "key_hyperparameters": "n_components, batch_size",
    },
    {
        "algorithm": "Kernel PCA",
        "production_status": "[Specialized]",
        "training_speed": "Moderate–high; O(n²) kernel matrix",
        "inference_latency": "Moderate (kernel evaluation against training points)",
        "scalability": "Limited to medium n; Nyström for larger data",
        "missing_values": "No — impute first",
        "interpretability": "Low–moderate",
        "key_hyperparameters": "n_components, kernel, gamma, degree",
    },
    {
        "algorithm": "Truncated SVD",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast; randomized SVD",
        "inference_latency": "Microseconds",
        "scalability": "Excellent for sparse / very high-dimensional matrices",
        "missing_values": "No — impute first",
        "interpretability": "High (latent factors, loadings)",
        "key_hyperparameters": "n_components, algorithm, n_iter",
    },
    {
        "algorithm": "FastICA",
        "production_status": "[Specialized]",
        "training_speed": "Fast; iterative fixed-point independent component estimation",
        "inference_latency": "Microseconds (linear unmixing matrix)",
        "scalability": "High; converges best after standardisation and whitening",
        "missing_values": "No — impute first",
        "interpretability": "Moderate (independent latent components; sign/order ambiguous)",
        "key_hyperparameters": "n_components, whiten, max_iter, tol, fun",
    },
    {
        "algorithm": "Factor Analysis",
        "production_status": "[Specialized]",
        "training_speed": "Fast; iterative EM / SVD factor extraction",
        "inference_latency": "Microseconds",
        "scalability": "High; scales with p² and latent dimension",
        "missing_values": "No — impute first",
        "interpretability": "High (Gaussian latent factors + noise variance)",
        "key_hyperparameters": "n_components, svd_method, max_iter, rotation",
    },
    {
        "algorithm": "NMF",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; multiplicative updates / coordinate descent",
        "inference_latency": "Microseconds (linear projection)",
        "scalability": "Good on non-negative features; sparse-friendly",
        "missing_values": "No — impute first",
        "interpretability": "High (parts-based additive basis, non-negative loadings)",
        "key_hyperparameters": "n_components, init, beta_loss, max_iter, alpha_W, alpha_H",
    },
    {
        "algorithm": "PLS Regression",
        "production_status": "[Specialized]",
        "training_speed": "Fast; NIPALS / SVD on cross-covariance",
        "inference_latency": "Microseconds",
        "scalability": "High; especially p >> n or strongly correlated features",
        "missing_values": "No — impute first",
        "interpretability": "High for chemometrics/spectroscopy (latent variables correlate with y)",
        "key_hyperparameters": "n_components, scale, max_iter, algo",
    },
    {
        "algorithm": "Isomap",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; k-NN graph + shortest paths + eigendecomposition",
        "inference_latency": "Low–moderate (out-of-sample kernel / Nyström extension)",
        "scalability": "Small/medium n; graph shortest paths grow with n",
        "missing_values": "No — impute first",
        "interpretability": "Moderate (geodesic distances unfold global manifold)",
        "key_hyperparameters": "n_neighbors, n_components, path_method, metric",
    },
    {
        "algorithm": "Locally Linear Embedding (LLE)",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; local reconstruction weights + sparse eigenproblem",
        "inference_latency": "Low–moderate (out-of-sample transform via local weights)",
        "scalability": "Small/medium n; neighbour graph memory",
        "missing_values": "No — impute first",
        "interpretability": "Moderate (local neighbourhood geometry preserved)",
        "key_hyperparameters": "n_neighbors, n_components, method, reg, eigen_solver",
    },
    {
        "algorithm": "Classical MDS",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; pairwise distance matrix + eigendecomposition",
        "inference_latency": "No native transform on new points (transductive)",
        "scalability": "Small/medium n; O(n²) distance matrix",
        "missing_values": "No — impute first",
        "interpretability": "Moderate (preserves global pairwise distances, not local neighbourhoods)",
        "key_hyperparameters": "n_components, metric, dissimilarity, n_init, max_iter",
    },
    {
        "algorithm": "Gaussian Random Projection",
        "production_status": "[Specialized]",
        "training_speed": "Very fast; random matrix multiply (no fitting objective)",
        "inference_latency": "Microseconds (matrix multiply)",
        "scalability": "Excellent for very high-dimensional data; Johnson–Lindenstrauss bound",
        "missing_values": "No — impute first",
        "interpretability": "Low (random axes; distances approximately preserved)",
        "key_hyperparameters": "n_components, eps, random_state",
    },
    {
        "algorithm": "t-SNE",
        "production_status": "[Specialized]",
        "training_speed": "Slow; O(n²) or Barnes-Hut O(n log n)",
        "inference_latency": "No native transform on new points (transductive)",
        "scalability": "Small/medium n for visualization, not a production feature transform",
        "missing_values": "No — impute first",
        "interpretability": "Low–moderate (visual only; distances not global)",
        "key_hyperparameters": "perplexity, learning_rate, max_iter, early_exaggeration",
    },
    {
        "algorithm": "UMAP",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; nearest-neighbour graph + SGD",
        "inference_latency": "Low–moderate (transform via learned graph)",
        "scalability": "Good for medium/large n; supports transform",
        "missing_values": "No — impute first",
        "interpretability": "Low–moderate (visual + downstream features)",
        "key_hyperparameters": "n_neighbors, min_dist, n_components, metric",
    },
    {
        "algorithm": "Mutual Information Selection",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast; univariate nonparametric estimates",
        "inference_latency": "Zero at inference (column subset)",
        "scalability": "High; univariate and parallel-friendly",
        "missing_values": "No — impute first",
        "interpretability": "High (per-feature relevance scores)",
        "key_hyperparameters": "k, score_func, random_state via resampling",
    },
]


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


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the 30-feature breast-cancer dataset."""
    return load_breast_cancer_data()


def build_preprocessor(X: pd.DataFrame, non_negative: bool = False) -> ColumnTransformer:
    """Median-impute numeric features and scale for distance/variance methods.

    ``non_negative=True`` uses MinMaxScaler to preserve the non-negativity
    required by NMF.
    """
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    scaler: Any = MinMaxScaler(clip=True) if non_negative else StandardScaler()
    return ColumnTransformer(
        [("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", scaler)]), numeric)],
        remainder="drop",
    )


def preprocess(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[ColumnTransformer, np.ndarray, np.ndarray]:
    """Fit imputation + scaling on training data only."""
    pre = build_preprocessor(X_train)
    return pre, pre.fit_transform(X_train), pre.transform(X_test)


def _logreg() -> LogisticRegression:
    return LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE)


def _embedding_2d(
    reducer: Any,
    X_train_t: np.ndarray,
    X_test_t: np.ndarray,
    name: str,
    y_train: np.ndarray | None = None,
) -> np.ndarray:
    """Fit a 2-D copy of a reducer for visualization only."""
    if name == "t-SNE":
        return TSNE(n_components=2, perplexity=30, max_iter=1000, learning_rate="auto", init="pca", random_state=RANDOM_STATE).fit_transform(X_train_t)
    if name == "NMF":
        return NMF(n_components=2, init="nndsvda", max_iter=500, random_state=RANDOM_STATE).fit_transform(X_train_t)
    if name == "PLS Regression":
        reducer2 = clone(reducer)
        reducer2.set_params(n_components=2)
        if y_train is None:
            raise ValueError("PLS embeddings require y_train")
        reducer2.fit(X_train_t, y_train)
        return reducer2.transform(X_train_t)
    reducer2 = clone(reducer)
    reducer2.set_params(n_components=2)
    return reducer2.fit_transform(X_train_t)


def train_and_benchmark(
    data: tuple[pd.DataFrame, pd.Series] | None = None,
) -> dict[str, Any]:
    """Benchmark every dimensionality-reduction / manifold method."""
    X, y = data or load_data()
    X_train, X_test, y_train, y_test = train_test_split_stratified(X, y)
    pre, X_tr, X_te = preprocess(X_train, X_test)

    rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}
    embeddings_2d: dict[str, np.ndarray] = {}
    tsne_embedding: np.ndarray | None = None
    umap_embedding: np.ndarray | None = None

    nonneg_prep = build_preprocessor(X_train, non_negative=True)
    X_tr_nn = nonneg_prep.fit_transform(X_train)
    X_te_nn = nonneg_prep.transform(X_test)

    # ---- Linear, latent-factor, matrix-factorisation, supervised and manifold --
    reducer_specs = [
        ("PCA", PCA(n_components=10, random_state=RANDOM_STATE), "[Production Workhorse]", False, False),
        ("Incremental PCA", IncrementalPCA(n_components=10, batch_size=64), "[Production Workhorse]", False, False),
        ("Kernel PCA", KernelPCA(n_components=10, kernel="rbf", gamma=0.02, random_state=RANDOM_STATE), "[Specialized]", False, False),
        ("Truncated SVD", TruncatedSVD(n_components=10, random_state=RANDOM_STATE), "[Production Workhorse]", False, False),
        ("FastICA", FastICA(n_components=10, whiten="unit-variance", max_iter=500, random_state=RANDOM_STATE), "[Specialized]", False, False),
        ("Factor Analysis", FactorAnalysis(n_components=10, random_state=RANDOM_STATE), "[Specialized]", False, False),
        ("NMF", NMF(n_components=10, init="nndsvda", max_iter=1000, random_state=RANDOM_STATE), "[Specialized]", False, True),
        ("PLS Regression", PLSRegressionTransformer(n_components=10, scale=False), "[Specialized]", True, False),
        ("Isomap", Isomap(n_components=10, n_neighbors=15), "[Specialized]", False, False),
        ("Locally Linear Embedding (LLE)", LocallyLinearEmbedding(n_components=10, n_neighbors=15, method="standard", random_state=RANDOM_STATE), "[Specialized]", False, False),
        ("Gaussian Random Projection", GaussianRandomProjection(n_components=10, random_state=RANDOM_STATE), "[Specialized]", False, False),
    ]
    for name, reducer, status, supervised, non_negative in reducer_specs:
        fit_X = X_tr_nn if non_negative else X_tr
        eval_X = X_te_nn if non_negative else X_te
        t0 = time.perf_counter()
        if supervised:
            reducer.fit(fit_X, y_train)
        else:
            reducer.fit(fit_X)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        Z_tr = reducer.transform(fit_X)
        Z_te = reducer.transform(eval_X)
        transform_time = time.perf_counter() - t0
        clf = _logreg()
        clf.fit(Z_tr, y_train)
        pred = clf.predict(Z_te)
        prob = clf.predict_proba(Z_te)[:, 1]
        metrics = classification_metrics(y_test, pred, prob)
        explained = float(np.sum(reducer.explained_variance_ratio_)) if hasattr(reducer, "explained_variance_ratio_") else np.nan
        recon = np.nan
        if hasattr(reducer, "inverse_transform"):
            try:
                recon = float(mean_squared_error(eval_X, reducer.inverse_transform(Z_te)))
            except Exception:
                recon = np.nan
        trust = float(trustworthiness(fit_X, Z_tr, n_neighbors=10))
        rows.append(
            {
                "algorithm": name,
                "task": "dimensionality_reduction",
                "dataset": "Breast Cancer Wisconsin (30 features)",
                "production_status": status,
                "n_components": 10,
                "downstream_model": "LogisticRegression",
                **metrics,
                "trustworthiness": trust,
                "explained_variance": explained,
                "reconstruction_mse": recon,
                "fit_time_s": fit_time,
                "transform_time_s": transform_time,
            }
        )
        models[f"{name} + Logistic Regression"] = Pipeline(
            [
                ("prep", build_preprocessor(X_train, non_negative=non_negative)),
                ("reduce", clone(reducer)),
                ("model", _logreg()),
            ]
        ).fit(X_train, y_train)
        try:
            embeddings_2d[name] = _embedding_2d(
                reducer, fit_X, eval_X, name, np.asarray(y_train) if supervised else None
            )
        except Exception:
            pass

    # ---- Classical MDS (transductive) -------------------------------------
    t0 = time.perf_counter()
    mds = MDS(n_components=10, metric="euclidean", n_init=1, max_iter=300, random_state=RANDOM_STATE)
    mds_embedding = mds.fit_transform(X_tr)
    fit_time = time.perf_counter() - t0
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    prob_cv = cross_val_predict(_logreg(), mds_embedding, y_train, cv=cv, method="predict_proba")[:, 1]
    pred_cv = (prob_cv >= 0.5).astype(int)
    metrics = classification_metrics(y_train, pred_cv, prob_cv)
    rows.append(
        {
            "algorithm": "Classical MDS",
            "task": "manifold_learning",
            "dataset": "Breast Cancer Wisconsin (30 features)",
            "production_status": "[Specialized]",
            "n_components": 10,
            "downstream_model": "LogisticRegression (5-fold CV on train embedding)",
            **metrics,
            "trustworthiness": float(trustworthiness(X_tr, mds_embedding, n_neighbors=10)),
            "explained_variance": np.nan,
            "reconstruction_mse": np.nan,
            "fit_time_s": fit_time,
            "transform_time_s": np.nan,
        }
    )
    mds_2d = MDS(n_components=2, metric="euclidean", n_init=1, max_iter=300, random_state=RANDOM_STATE)
    embeddings_2d["Classical MDS"] = mds_2d.fit_transform(X_tr)

    # ---- t-SNE (transductive) ---------------------------------------------
    t0 = time.perf_counter()
    tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, learning_rate="auto", init="pca", random_state=RANDOM_STATE)
    tsne_embedding = tsne.fit_transform(X_tr)
    fit_time = time.perf_counter() - t0
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    prob_cv = cross_val_predict(_logreg(), tsne_embedding, y_train, cv=cv, method="predict_proba")[:, 1]
    pred_cv = (prob_cv >= 0.5).astype(int)
    metrics = classification_metrics(y_train, pred_cv, prob_cv)
    rows.append(
        {
            "algorithm": "t-SNE",
            "task": "manifold_learning",
            "dataset": "Breast Cancer Wisconsin (30 features)",
            "production_status": "[Specialized]",
            "n_components": 2,
            "downstream_model": "LogisticRegression (5-fold CV on train embedding)",
            **metrics,
            "trustworthiness": float(trustworthiness(X_tr, tsne_embedding, n_neighbors=10)),
            "explained_variance": np.nan,
            "reconstruction_mse": np.nan,
            "fit_time_s": fit_time,
            "transform_time_s": np.nan,
        }
    )
    embeddings_2d["t-SNE"] = tsne_embedding

    # ---- UMAP --------------------------------------------------------------
    from umap import UMAP

    umap = UMAP(n_components=10, n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=RANDOM_STATE)
    t0 = time.perf_counter()
    Z_tr = umap.fit_transform(X_tr)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    Z_te = umap.transform(X_te)
    transform_time = time.perf_counter() - t0
    clf = _logreg()
    clf.fit(Z_tr, y_train)
    pred = clf.predict(Z_te)
    prob = clf.predict_proba(Z_te)[:, 1]
    metrics = classification_metrics(y_test, pred, prob)
    rows.append(
        {
            "algorithm": "UMAP",
            "task": "manifold_learning",
            "dataset": "Breast Cancer Wisconsin (30 features)",
            "production_status": "[Specialized]",
            "n_components": 10,
            "downstream_model": "LogisticRegression",
            **metrics,
            "trustworthiness": float(trustworthiness(X_tr, Z_tr, n_neighbors=10)),
            "explained_variance": np.nan,
            "reconstruction_mse": np.nan,
            "fit_time_s": fit_time,
            "transform_time_s": transform_time,
        }
    )
    models["UMAP + Logistic Regression"] = Pipeline(
        [
            ("prep", build_preprocessor(X_train)),
            ("reduce", UMAP(n_components=10, n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=RANDOM_STATE)),
            ("model", _logreg()),
        ]
    ).fit(X_train, y_train)
    umap_embedding = UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=RANDOM_STATE).fit_transform(X_tr)
    embeddings_2d["UMAP"] = umap_embedding

    # ---- Mutual Information feature selection -----------------------------
    selector = SelectKBest(score_func=mutual_info_classif, k=10)
    t0 = time.perf_counter()
    Z_tr = selector.fit_transform(X_tr, y_train)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    Z_te = selector.transform(X_te)
    transform_time = time.perf_counter() - t0
    clf = _logreg()
    clf.fit(Z_tr, y_train)
    pred = clf.predict(Z_te)
    prob = clf.predict_proba(Z_te)[:, 1]
    metrics = classification_metrics(y_test, pred, prob)
    mi_scores = pd.DataFrame(
        {"feature": X.columns, "mutual_information": selector.scores_}
    ).sort_values("mutual_information", ascending=False).reset_index(drop=True)
    rows.append(
        {
            "algorithm": "Mutual Information Selection",
            "task": "feature_selection",
            "dataset": "Breast Cancer Wisconsin (30 features)",
            "production_status": "[Production Workhorse]",
            "n_components": 10,
            "downstream_model": "LogisticRegression",
            **metrics,
            "trustworthiness": np.nan,
            "explained_variance": np.nan,
            "reconstruction_mse": np.nan,
            "fit_time_s": fit_time,
            "transform_time_s": transform_time,
        }
    )
    models["Mutual Info + Logistic Regression"] = Pipeline(
        [
            ("prep", build_preprocessor(X_train)),
            ("reduce", SelectKBest(score_func=mutual_info_classif, k=10)),
            ("model", _logreg()),
        ]
    ).fit(X_train, y_train)

    # PCA downstream predictions for the default live model / plots.
    pca_pipe = models["PCA + Logistic Regression"]
    prob_pca = pca_pipe.predict_proba(X_test)[:, 1]
    pred_pca = (prob_pca >= 0.5).astype(int)

    benchmark = pd.DataFrame(rows)
    insert_at = benchmark.columns.get_loc("downstream_model") + 1
    benchmark.insert(insert_at, "downstream_accuracy", benchmark["accuracy"])
    benchmark.insert(insert_at + 1, "downstream_f1", benchmark["f1"])
    return {
        "benchmark": benchmark,
        "models": models,
        "predictions": {"y_true": np.asarray(y_test), "y_prob": prob_pca, "y_pred": pred_pca},
        "embeddings_2d": embeddings_2d,
        "y_train": np.asarray(y_train),
        "mi_scores": mi_scores,
        "input_schema": _numeric_schema(X),
        "default_model": "PCA + Logistic Regression",
        "pca_pipe": pca_pipe,
        "pca_test_prob": prob_pca,
    }


def train_test_split_stratified(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified 80/20 split with the shared random state."""
    from sklearn.model_selection import train_test_split

    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def save_artifacts(results: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist benchmark, models, metadata, projections and diagnostic plots."""
    out = Path(output_dir) if output_dir is not None else ARTIFACT_DIR
    (out / "plots").mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"

    benchmark: pd.DataFrame = results["benchmark"]
    benchmark.to_csv(out / "benchmark.csv", index=False)
    joblib.dump(results["models"], out / "models.joblib")
    results["mi_scores"].to_csv(out / "mutual_info_scores.csv", index=False)
    pd.DataFrame(results["predictions"]).to_csv(out / "predictions.csv", index=False)

    try:
        import matplotlib.pyplot as plt

        plot_roc_pr_curves(
            results["predictions"]["y_true"],
            {"PCA + Logistic Regression": results["predictions"]["y_prob"]},
            plots_dir / "roc_pr.png",
            title="PCA (10) + Logistic Regression — ROC / PR",
        )
        plot_feature_importance(
            results["mi_scores"].head(15).rename(columns={"mutual_information": "importance"}),
            plots_dir / "mutual_info.png",
            title="Mutual information — top features",
        )
        for name, emb in results["embeddings_2d"].items():
            fig, ax = plt.subplots(figsize=(7.2, 5.4))
            labels = results["y_train"]
            ax.scatter(emb[labels == 0, 0], emb[labels == 0, 1], s=14, alpha=0.65, color="#2563eb", label="Malignant (0)")
            ax.scatter(emb[labels == 1, 0], emb[labels == 1, 1], s=14, alpha=0.65, color="#dc2626", label="Benign (1)")
            ax.set(title=f"{name} — 2-D projection", xlabel="Component 1", ylabel="Component 2")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(plots_dir / f"{name.lower().replace(' ', '_')}_projection.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print(f"[warn] diagnostic plotting skipped: {exc}")

    metadata = {
        "module": MODULE_NAME,
        "title": TITLE,
        "description": DESCRIPTION,
        "task": "dimensionality_reduction",
        "primary_metric": "downstream_accuracy",
        "higher_is_better": True,
        "default_model": results["default_model"],
        "datasets": ["Breast Cancer Wisconsin (30 features, 569 samples)"],
        "input_schema": results["input_schema"],
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "top_mutual_information": to_jsonable(results["mi_scores"].head(15).to_dict(orient="records")),
        "artifacts": sorted(
            ["benchmark.csv", "models.joblib", "metadata.json", "predictions.csv", "mutual_info_scores.csv"]
            + [f"plots/{path.name}" for path in plots_dir.glob("*.png")]
        ),
        "notes": (
            "The live model is PCA(10) + Logistic Regression. "
            "t-SNE and Classical MDS are transductive: they have no transform for unseen data, so their downstream scores are 5-fold CV on the training embedding and they are unsuitable as production feature transforms. "
            "Gaussian Random Projection is a fast data-independent distance-preserving linear map. "
            "Trustworthiness uses 10 neighbours and measures how well local neighbourhoods survive the projection."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(models: dict[str, Any], inputs: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """Classify a live tumour record through a reduction + Logistic Regression pipeline."""
    name = model_name or "PCA + Logistic Regression"
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(models)}")
    row = pd.DataFrame([inputs])
    pipe = models[name]
    prob = float(pipe.predict_proba(row)[0, 1])
    pred = int(prob >= 0.5)
    details: dict[str, Any] = {"model": name, "threshold": 0.5, "probability_benign": prob, "probability_malignant": 1.0 - prob}
    reduce_step = pipe.named_steps.get("reduce")
    if reduce_step is not None:
        try:
            z = pipe.named_steps["prep"].transform(row)
            z = reduce_step.transform(z)
            details["latent_dimensions"] = int(np.asarray(z).shape[1])
        except Exception:
            pass
    return {
        "task": "classification",
        "prediction": pred,
        "probability": prob,
        "score": prob,
        "label": "Benign (model positive class)" if pred == 1 else "Malignant (model negative class)",
        "details": details,
    }


def run_pipeline(output_dir: str | Path | None = None) -> dict[str, Any]:
    results = train_and_benchmark()
    save_artifacts(results, output_dir)
    return results


def main() -> None:
    results = run_pipeline()
    benchmark = results["benchmark"]
    cols = ["algorithm", "production_status", "n_components", "downstream_model", "downstream_accuracy", "downstream_f1", "roc_auc", "trustworthiness", "explained_variance", "reconstruction_mse", "fit_time_s", "transform_time_s"]
    print(f"\n{TITLE} — benchmark\n" + "=" * 120)
    print(format_benchmark_table(benchmark[[c for c in cols if c in benchmark.columns]]))
    valid = benchmark.dropna(subset=["downstream_accuracy"]).sort_values("downstream_accuracy", ascending=False)
    if len(valid):
        print(f"\nBest downstream accuracy: {valid.iloc[0]['algorithm']} ({valid.iloc[0]['downstream_accuracy']:.4f})")
    print(f"Artifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
