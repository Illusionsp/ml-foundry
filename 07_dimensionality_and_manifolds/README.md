# 07 · Dimensionality Reduction & Manifold Learning

> **Book coverage:** this module keeps the strict book-core algorithms only. Production status tags: `[Production Workhorse]` PCA, `[Specialized]` Kernel PCA, Isomap, Locally Linear Embedding (LLE), Classical MDS, t-SNE.

## Overview

Six book-core dimensionality-reduction and manifold methods on 30-feature breast-cancer data: PCA, Kernel PCA, Isomap, Locally Linear Embedding (LLE), Classical MDS and t-SNE. Supervised downstream accuracy uses a leakage-safe Logistic Regression trained on training embeddings, while trustworthiness measures local-neighbourhood fidelity.

## Algorithms and objectives

### PCA

Finds orthogonal directions of maximal variance via SVD; linear, fast and invertible, with explained variance as an interpretability signal.

### Kernel PCA

Performs PCA in an implicit RBF kernel feature space, capturing non-linear structure; requires storing/evaluating training points at transform time.

### Isomap

Builds a k-NN graph, estimates geodesic distances via shortest paths on the graph, then applies classical MDS to those distances.

### Locally Linear Embedding (LLE)

Reconstructs each point from its neighbours and finds low-dimensional coordinates that preserve those local reconstruction weights.

### Classical MDS

Embeddings that preserve pairwise Euclidean distances; transductive (no native `transform` for unseen points).

### t-SNE

Stochastic neighbour-embedding that preserves local neighbourhood probabilities; excellent for 2-D exploration, transductive and not a production feature transform.

## Experimental protocol

- **Breast Cancer Wisconsin** (569 x 30), stratified 80/20 split (`RANDOM_STATE = 42`).
- 10 components for PCA, Kernel PCA, Isomap and LLE (t-SNE uses 2 components for visualization). Preprocessing (median imputation + scaling) is fit on the training split only.
- Downstream model: Logistic Regression trained on the training embedding and evaluated on the test embedding.
- Classical MDS and t-SNE are transductive: their downstream scores are 5-fold CV on the training embedding and they are excluded from production live inference.
- Trustworthiness ($k=10$) measures how well local neighbourhoods survive; reconstruction MSE/explained variance are reported where available.

## Benchmark snapshot

Results from the reproducible pipeline run on this machine (`RANDOM_STATE = 42`); exact values depend on library versions and hardware.

| algorithm | production_status | n_components | downstream_accuracy | downstream_f1 | roc_auc | trustworthiness | explained_variance | reconstruction_mse | fit_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PCA | [Production Workhorse] | 10 | 0.9474 | 0.9571 | 0.9954 | 0.9985 | 0.9527 | 0.0496 | 0.0015 |
| Kernel PCA | [Specialized] | 10 | 0.9561 | 0.9650 | 0.9934 | 0.9771 | — | — | 0.1620 |
| Isomap | [Specialized] | 10 | 0.9474 | 0.9577 | 0.9888 | 0.9896 | — | — | 0.1733 |
| Locally Linear Embedding (LLE) | [Specialized] | 10 | 0.9386 | 0.9510 | 0.9911 | 0.9378 | — | — | 0.1008 |
| Classical MDS | [Specialized] | 10 | 0.9758 | 0.9807 | 0.9950 | 0.9989 | — | — | 0.5608 |
| t-SNE | [Specialized] | 2 | 0.9604 | 0.9684 | 0.9831 | 0.9493 | — | — | 2.6891 |

## Production trade-offs

| algorithm | production_status | training_speed | inference_latency | scalability | missing_values | interpretability | key_hyperparameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PCA | [Production Workhorse] | Fast (randomized SVD / full SVD) | Microseconds (matrix multiply) | High; randomized solver for large n/p | No — impute first | High (variance explained, loadings) | n_components, svd_solver, whiten |
| Kernel PCA | [Specialized] | Moderate–high; O(n²) kernel matrix | Moderate (kernel evaluation against training points) | Limited to medium n; Nyström for larger data | No — impute first | Low–moderate | n_components, kernel, gamma, degree |
| Isomap | [Specialized] | Moderate; k-NN graph + shortest paths + eigendecomposition | Low–moderate (out-of-sample kernel / Nyström extension) | Small/medium n; graph shortest paths grow with n | No — impute first | Moderate (geodesic distances unfold global manifold) | n_neighbors, n_components, path_method, metric |
| Locally Linear Embedding (LLE) | [Specialized] | Moderate; local reconstruction weights + sparse eigenproblem | Low–moderate (out-of-sample transform via local weights) | Small/medium n; neighbour graph memory | No — impute first | Moderate (local neighbourhood geometry preserved) | n_neighbors, n_components, method, reg, eigen_solver |
| Classical MDS | [Specialized] | Moderate; pairwise distance matrix + eigendecomposition | No native transform on new points (transductive) | Small/medium n; O(n²) distance matrix | No — impute first | Moderate (preserves global pairwise distances, not local neighbourhoods) | n_components, metric, dissimilarity, n_init, max_iter |
| t-SNE | [Specialized] | Slow; O(n²) or Barnes-Hut O(n log n) | No native transform on new points (transductive) | Small/medium n for visualization, not a production feature transform | No — impute first | Low–moderate (visual only; distances not global) | perplexity, learning_rate, max_iter, early_exaggeration |

## Production notes and pitfalls

- PCA is the production default for linear compression and live inference; Kernel PCA and Isomap/LLE are useful when non-linear structure matters but scale less well.
- Classical MDS and t-SNE have no out-of-sample transform; do not use them to featurize new production records. t-SNE is for visualization only.
- Standardize features before distance/eigenvalue-based reductions; inspect explained variance and trustworthiness together rather than downstream accuracy alone.

## Reproducing this module

```bash
.venv/bin/python 07_dimensionality_and_manifolds/pipeline.py
jupyter nbconvert --to notebook --execute 07_dimensionality_and_manifolds/notebook.ipynb --output /tmp/07_dimensionality_and_manifolds.ipynb
```

Artifacts under `artifacts/07_dimensionality_and_manifolds/`:

- `benchmark.csv`
- `models.joblib` (PCA/Kernel PCA/Isomap/LLE + Logistic Regression pipelines)
- `metadata.json`
- `predictions.csv`
- `plots/roc_pr.png` and 2-D projection PNGs for all six methods

## Notebook walkthrough

The notebook reruns all six methods, compares downstream accuracy and trustworthiness, and displays the ROC/PR curve plus 2-D projections.

Every artifact is regenerated by `pipeline.py`, and the Streamlit workbench (`streamlit run app.py`) can load the module, show trade-offs and benchmark tables, and score live inputs when a live schema exists.
