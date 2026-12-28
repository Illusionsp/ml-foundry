# 06 · Clustering & Customer Segmentation

> **Book coverage:** this module keeps the strict book-core algorithms only. Production status tags: `[Production Workhorse]` K-Means, Gaussian Mixture Model, `[Specialized]` DBSCAN, `[Foundational]` Agglomerative (Hierarchical).

## Overview

Four foundational unsupervised structure-discovery families on a synthetic customer-segmentation dataset: centroid (K-Means), probabilistic mixture (Gaussian Mixture), density-based (DBSCAN) and hierarchical (Agglomerative). There is no target, so the preprocessor is fit once on the clustering sample and reused for live cluster assignment.

## Algorithms and objectives

### K-Means

Minimizes within-cluster inertia $\sum_k \sum_{x\in C_k}\lVert x-\mu_k\rVert^2$ with k-means++ initialization; assumes roughly spherical clusters and requires choosing $k$.

### Gaussian Mixture (GMM)

Models the data as $\sum_k \pi_k\mathcal{N}(x;\mu_k,\Sigma_k)$ fitted by EM with full covariance; gives soft cluster memberships.

### DBSCAN

Groups points with at least `min_samples` neighbours within `eps`, expanding density-connected regions; labels sparse points as noise (-1) and does not require $k$.

### Agglomerative (Hierarchical)

Bottom-up merging of nearest clusters with Ward linkage, minimizing within-cluster variance; produces a dendrogram-friendly hierarchy.

## Experimental protocol

- **Synthetic Customer Segmentation** (1,600 x 2, five uneven clusters plus background noise).
- Numeric features are median-imputed and standardized inside a Pipeline fit on the clustering sample.
- Internal validity metrics: silhouette (higher is better, primary), Davies-Bouldin (lower is better), Calinski-Harabasz (higher is better), plus cluster count and noise fraction.
- DBSCAN uses `eps=0.15`, `min_samples=10`; K-Means, GMM and Agglomerative use 5 clusters on this synthetic sample.

## Benchmark snapshot

Results from the reproducible pipeline run on this machine (`RANDOM_STATE = 42`); exact values depend on library versions and hardware.

| algorithm | production_status | n_clusters | noise_fraction | silhouette | davies_bouldin | calinski_harabasz | fit_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K-Means | [Production Workhorse] | 5.0000 | 0.0000 | 0.7782 | 0.3061 | 14,613.8 | 0.0906 |
| Gaussian Mixture | [Production Workhorse] | 5.0000 | 0.0000 | 0.7354 | 0.3537 | 11,165.5 | 0.1519 |
| DBSCAN | [Specialized] | 5.0000 | 0.0375 | 0.8240 | 0.2438 | 41,014.6 | 0.0407 |
| Agglomerative (Hierarchical) | [Foundational] | 5.0000 | 0.0000 | 0.7578 | 0.3513 | 10,715.0 | 0.1805 |

## Production trade-offs

| algorithm | production_status | training_speed | inference_latency | scalability | missing_values | interpretability | key_hyperparameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K-Means | [Production Workhorse] | Fast; O(n · k · d · iterations) | Very low (nearest centroid) | High; scales to large n with k-means++ initialization | No — impute first | High (centroids + distances) | n_clusters, n_init, max_iter, init |
| Gaussian Mixture Model | [Production Workhorse] | Moderate (EM iterations) | Low (Gaussian likelihoods) | Moderate; full covariance scales O(k · d²) | No — impute first | Moderate–high (soft responsibilities, covariances) | n_components, covariance_type, reg_covar, n_init |
| DBSCAN | [Specialized] | Moderate; O(n log n) with spatial index | No native predict; approximate with nearest core point | Moderate; eps sensitive in high dimensions | No — impute first | High (arbitrary shapes, explicit noise label) | eps, min_samples, metric |
| Agglomerative (Hierarchical) | [Foundational] | Moderate; O(n²) memory for full tree | No native predict; cut tree or nearest centroid | Limited to small/medium n without connectivity tricks | No — impute first | Very high (dendrogram, linkage) | n_clusters, linkage, distance_threshold, metric |

## Production notes and pitfalls

- Silhouette/Davies-Bouldin are computed with DBSCAN noise excluded; noise ratio is reported separately because DBSCAN can trade coverage for tighter clusters.
- K-Means and Agglomerative assume Euclidean geometry and need scaled features; GMM allows elliptical clusters; DBSCAN finds arbitrary shapes but is sensitive to `eps` and density variation.
- Cluster labels are not comparable across algorithms; evaluate stability across resamples before using segments operationally.

## Reproducing this module

```bash
.venv/bin/python 06_clustering_and_segmentation/pipeline.py
jupyter nbconvert --to notebook --execute 06_clustering_and_segmentation/notebook.ipynb --output /tmp/06_clustering_and_segmentation.ipynb
```

Artifacts under `artifacts/06_clustering_and_segmentation/`:

- `benchmark.csv`
- `models.joblib`
- `metadata.json`
- `cluster_labels.csv`
- `plots/cluster_projection.png`, `plots/cluster_projection_dbscan.png`

## Notebook walkthrough

The notebook loads the segmentation data, reruns all four clusterings, compares internal metrics and displays the PCA cluster projections for K-Means and DBSCAN.

Every artifact is regenerated by `pipeline.py`, and the Streamlit workbench (`streamlit run app.py`) can load the module, show trade-offs and benchmark tables, and score live inputs when a live schema exists.
