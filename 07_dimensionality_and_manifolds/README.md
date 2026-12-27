# 07 · Dimensionality Reduction & Manifold Learning

> **Production status tags:** `[Production Workhorse]` PCA, Incremental PCA, Truncated SVD, Mutual Information Selection · `[Specialized]` Kernel PCA, FastICA, Factor Analysis, NMF, PLS Regression, Isomap, Locally Linear Embedding (LLE), Classical MDS, Gaussian Random Projection, t-SNE, UMAP

High-dimensional tabular data often contains correlated, redundant or noisy columns. Dimensionality reduction compresses $x \in \mathbb{R}^p$ into $z \in \mathbb{R}^k$ ($k \ll p$) while preserving variance, distances, neighbourhoods or predictive information. This module benchmarks fifteen methods on the 30-feature Breast Cancer Wisconsin dataset, measuring both **embedding quality** (trustworthiness, reconstruction error, explained variance) and **downstream usefulness** (a leakage-safe Logistic Regression trained on the reduced features).

---

## 1. Mathematical intuition & objective functions

### 1.1 Principal Component Analysis (PCA)

PCA finds orthonormal directions (principal components) that successively maximize projected variance. Centering $X$ (and standardizing in this pipeline), the sample covariance is $C = \frac{1}{n-1}X^\top X$. The solution is the eigendecomposition of $C$:

$$
C = V \Lambda V^\top, \qquad z_i = V_k^\top x_i
$$

equivalently the top-$k$ right singular vectors of the centered data matrix (SVD), which is numerically preferred. The optimization is

$$
\max_{W^\top W = I_k}\ \mathrm{tr}\!\left(W^\top C W\right)
= \min_{W^\top W = I_k}\ \sum_{i=1}^{n}\left\lVert x_i - W W^\top x_i\right\rVert_2^2
$$

The second form shows PCA is also the **best linear reconstruction** in mean-squared error. `explained_variance_ratio_` $= \lambda_j / \sum_l \lambda_l$ tells us how much information each component carries. Choosing $k$ is a bias–variance decision: more components retain more signal but fewer noise dimensions are discarded. **Incremental PCA** computes the same projection from mini-batches ($b=64$) by maintaining running statistics and partial SVD, using constant memory — essential when $n$ is too large for RAM.

### 1.2 Kernel PCA

Kernel PCA performs PCA in an implicit feature space $\phi(x)$ without ever constructing it. With a kernel matrix $K_{ij} = k(x_i, x_j)$, we center it in feature space:

$$
\tilde{K} = K - \mathbf{1}_n K - K \mathbf{1}_n + \mathbf{1}_n K \mathbf{1}_n,
\qquad \mathbf{1}_n = \frac{1}{n}\mathbf{1}\mathbf{1}^\top
$$

and eigendecompose $\tilde{K} = U \Lambda U^\top$. Projections are $z(x) = \sum_i \alpha_i k(x_i, x)$ with $\alpha_i = u_i / \sqrt{\lambda_i}$. The RBF kernel $k(x,x') = \exp(-\gamma\lVert x - x'\rVert^2)$ ($\gamma = 0.02$) captures non-linear manifolds, but the method scales as $O(n^2)$ memory and $O(n^3)$ time, and the transform for new points requires the training set.

### 1.3 Truncated SVD (Latent Semantic Analysis)

Truncated SVD computes the top-$k$ singular triplets of $X$ **without centering**:

$$
X \approx U_k \Sigma_k V_k^\top
$$

It is equivalent to PCA on uncentered data, and is the standard tool for sparse bag-of-words / TF-IDF matrices and recommendation/user-item matrices where centering densifies the data. Here it runs on dense standardized features for comparison; on sparse data it is often the only scalable linear option. The `n_iter` parameter controls the randomized SVD power iterations.

### 1.4 FastICA (Independent Component Analysis)

FastICA is a **linear latent-variable** method that assumes the observed features are mixed from independent, non-Gaussian sources. In matrix form $x = A s$ with latent sources $s$; the goal is to estimate an unmixing matrix $W \approx A^{-1}$ so that $z = W x$ has maximally independent components. After whitening ($\tilde{x}$ has identity covariance), FastICA maximizes a non-Gaussianity proxy — the squared negentropy approximation

$$
J(w) \propto \left(\mathbb{E}[G(w^\top \tilde{x})]\right)^2,
$$

with a contrast function $G$ such as $\log\cosh$, using the fixed-point update

$$
w^+ = \mathbb{E}[\tilde{x}\,g(w^\top \tilde{x})] - \mathbb{E}[g'(w^\top \tilde{x})]\,w,
$$

followed by Gram–Schmidt decorrelation across components and normalization. Unlike PCA, which only decorrelates (second-order) directions ordered by variance, ICA exploits higher-order statistics to find statistically independent sources — the classic blind source-separation / EEG/audio use case. It is deterministic given a seed, fast for $p$ moderate, and linear, with `inverse_transform` mixing components back to feature space. Caveats: component **sign and order are arbitrary**, components are only as independent as the non-Gaussianity assumption allows, and whitening/standardisation is essential.

### 1.5 Factor Analysis

Factor Analysis is a **probabilistic linear Gaussian** latent-variable model:

$$
x = \Lambda f + \varepsilon, \qquad f \sim \mathcal{N}(0, I_k), \qquad \varepsilon \sim \mathcal{N}(0, \Psi),
$$

where $\Lambda \in \mathbb{R}^{p\times k}$ holds factor loadings and $\Psi = \mathrm{diag}(\psi_1,\dots,\psi_p)$ is per-feature noise variance. The implied covariance is $\Sigma = \Lambda\Lambda^\top + \Psi$; parameters are fitted by EM or SVD-based factor extraction by maximizing the Gaussian likelihood (often with a small ridge/regularization on $\Psi$). Unlike PCA's isotropic-noise view, Factor Analysis explicitly separates **shared latent factors** from feature-specific noise, so it is the right linear model when correlated features share common drivers but each has its own measurement noise. The pipeline uses 10 factors; factor loadings can be rotated for interpretation. It outputs only transformed factors (`transform`) — it has no `inverse_transform` or `explained_variance_ratio_` in scikit-learn, so those diagnostics are `—`.

### 1.5b Non-negative Matrix Factorization (NMF)

NMF approximates a non-negative data matrix as a low-rank product of non-negative factors, $X \approx W H$ with $W \in \mathbb{R}_+^{n\times k}$, $H \in \mathbb{R}_+^{k\times p}$, by minimizing

$$
\min_{W,H \ge 0} \lVert X - WH \rVert_F^2
\quad (\text{or a Kullback–Leibler / } \beta\text{-divergence objective}).
$$

Because negative entries are forbidden, factors combine additively into interpretable **parts** (topics, spectral components, image patches). It requires non-negative inputs, so this pipeline uses median imputation plus `MinMaxScaler` for NMF rather than `StandardScaler`.

### 1.5c Partial Least Squares (PLS)

PLS is a **supervised** latent-variable method: it finds directions in $X$ that maximize covariance with the target $y$ (and subsequent directions maximize residual covariance after deflation):

$$
w = \arg\max_{\lVert w\rVert=1} \mathrm{Cov}(Xw, y), \qquad t = Xw.
$$

For regression with many correlated features, PLS often needs fewer components than PCA and can improve downstream prediction. Because it uses $y$, the benchmark fits PLS only on the training split and evaluates a downstream Logistic Regression on held-out embeddings, preserving anti-leakage guarantees.

### 1.5d Isomap and Locally Linear Embedding (LLE)

Both are **non-linear manifold learning** methods that build a $k$-nearest-neighbour graph:

- **Isomap** approximates geodesic distances along the manifold by shortest paths in the neighbour graph, $d_G(i,j) = \min_{\text{paths}}\sum d(x_a,x_b)$, then applies classical multidimensional scaling to embed those distances. It preserves global manifold geometry but is sensitive to graph connectivity and noisy shortcuts.
- **LLE** reconstructs each point from its $k$ neighbours with weights $W_{ij}$ minimizing $\lVert x_i - \sum_j W_{ij}x_j\rVert^2$, then finds low-dimensional coordinates $Y$ that preserve the same local reconstructions: $\min_Y \lVert (I-W)Y \rVert_F^2$ with $Y^\top Y = I$. It preserves local neighbourhood geometry, but weights can be unstable with noisy or ill-conditioned neighbourhoods.

### 1.5e Classical Multidimensional Scaling (MDS)

Classical MDS finds a low-dimensional configuration $Z \in \mathbb{R}^{n\times k}$ whose Euclidean distances approximate a given pairwise dissimilarity (distance) matrix $D = [d_{ij}]$. With $B = -\tfrac{1}{2} H D^{(2)} H$, where $D^{(2)}$ is the elementwise squared distance matrix and $H = I - \tfrac{1}{n}\mathbf{1}\mathbf{1}^\top$ is the centering matrix, the embedding is obtained from the top-$k$ eigenpairs of $B$:

$$
B = V \Lambda V^\top, \qquad Z_k = V_k \Lambda_k^{1/2}.
$$

For Euclidean distances this reproduces PCA exactly; unlike PCA it accepts any distance matrix (e.g., geodesic distances in Isomap). Non-metric variants optimize only rank order, whereas the benchmark uses metric Euclidean MDS with SMACOF (`n_init=1`). MDS is transductive — there is no out-of-sample `transform` — so the downstream score is 5-fold CV on the training embedding, like t-SNE. Its cost is $O(n^3)$ for the eigendecomposition/SMACOF iterations.

### 1.5f Gaussian Random Projection

Random projection is a **data-independent** dimensionality reduction method grounded in the Johnson–Lindenstrauss lemma: for any set of $n$ points, a random linear map $R \in \mathbb{R}^{k\times p}$ with entries drawn i.i.d. from $\mathcal{N}(0, 1/k)$ preserves pairwise distances up to $(1 \pm \varepsilon)$ when $k = O(\varepsilon^{-2}\log n)$. The projected data are

$$
Z = X R^\top, \qquad R_{jl} \sim \mathcal{N}(0, 1/k),
$$

which costs only a matrix multiplication and supports `transform` for new points. With 30 features and 10 components it is faster than PCA/eigendecomposition but preserves distances only approximately (no variance maximization), making it useful for very wide or streaming data where computing covariance is expensive.

### 1.6 t-SNE (t-distributed Stochastic Neighbour Embedding)

t-SNE is a **non-linear, non-parametric visualization** technique that tries to preserve local neighbourhood probabilities. It converts pairwise Euclidean distances into conditional probabilities with a Gaussian whose bandwidth (perplexity $\approx 30$ here) adapts to local density:

$$
p_{j|i} = \frac{\exp\!\left(-\lVert x_i - x_j\rVert^2 / 2\sigma_i^2\right)}{\sum_{k \ne i}\exp\!\left(-\lVert x_i - x_k\rVert^2 / 2\sigma_i^2\right)},
\qquad p_{ij} = \frac{p_{j|i} + p_{i|j}}{2n}
$$

In the low-dimensional map $z_i \in \mathbb{R}^d$ ($d=2$ typically), it uses a heavy-tailed Student-t distribution with one degree of freedom:

$$
q_{ij} = \frac{\left(1 + \lVert z_i - z_j\rVert^2\right)^{-1}}{\sum_{k \ne l}\left(1 + \lVert z_k - z_l\rVert^2\right)^{-1}}
$$

It minimizes the Kullback–Leibler divergence

$$
\mathrm{KL}(P \Vert Q) = \sum_{i \ne j} p_{ij}\log\frac{p_{ij}}{q_{ij}}
$$

using gradient descent with momentum and early exaggeration. Crucial caveats:
- **No `transform` for new data** — t-SNE is transductive. It cannot be used as a production feature transformer; the benchmark scores its downstream classifier with 5-fold CV on the training embedding and flags the limitation.
- Distances *between* clusters and cluster sizes in a t-SNE plot are not meaningful; only local neighbourhood structure is.
- It is stochastic and can produce different layouts across runs; seed with `RANDOM_STATE`.

### 1.7 UMAP (Uniform Manifold Approximation and Projection)

UMAP builds a weighted $k$-nearest-neighbour graph (fuzzy simplicial set) approximating the data's topological structure, then optimizes a low-dimensional layout by cross-entropy between the high- and low-dimensional fuzzy graphs:

$$
\mathcal{L} = \sum_{(i,j)} \left[ w_{ij}\log\frac{w_{ij}}{v_{ij}} + (1 - w_{ij})\log\frac{1 - w_{ij}}{1 - v_{ij}} \right]
$$

where $v_{ij} = \left(1 + a\lVert z_i - z_j\rVert^{2b}\right)^{-1}$ is a parametrized curve fitted to `min_dist`. UMAP typically preserves more global structure than t-SNE, is faster, and — unlike t-SNE — **supports `transform` on unseen points** via the learned graph, so it can be used both for visualization and as a downstream feature transform. Caveats: it is stochastic, assumptions are theoretical (manifold uniform-density and local connectivity), and `n_neighbors` controls the local/global trade-off (low = local detail, high = global structure).

### 1.8 Mutual Information Feature Selection

Instead of rotating features, MI selection keeps the $k$ original features most informative about the target. Mutual information between feature $X_j$ and target $Y$ is

$$
I(X_j; Y) = \sum_{x_j}\sum_{y} p(x_j, y)\log\frac{p(x_j, y)}{p(x_j)p(y)}
$$

scikit-learn's `mutual_info_classif` estimates it from $k$-nearest-neighbour distances (Kraskov estimator), capturing **any** statistical dependence — not just linear correlation. `SelectKBest(score_func=mutual_info_classif, k=10)` ranks features univariately and drops the rest. It is fast, interpretable and creates sparse models, but it ignores feature interactions and redundancy (two identical informative features both score high). Its output is a column subset, so `trustworthiness` is not applicable (not an embedding).

---

## 2. Trustworthiness

Trustworthiness (Venna & Kaski, 2001) penalizes neighbours in the embedding that were *not* close in the original space. For $n$ points and $k$ neighbours:

$$
T(k) = 1 - \frac{2}{n k (2n - 3k - 1)}\sum_{i=1}^{n}\sum_{j \in \mathcal{N}^{\text{emb}}_k(i)}\max\left(0,\ r(i,j) - k\right)
$$

where $r(i,j)$ is the rank of point $j$ among the $k$-neighbours of $i$ in the original space. $T \in (0,1]$ with 1 meaning perfect preservation of local neighbourhoods. It measures **local** fidelity and says nothing about global geometry (t-SNE scores well despite arbitrary global placement).

---

## 3. Production status rationale

| Algorithm | Status | Why |
|---|---|---|
| PCA | `[Production Workhorse]` | Deterministic, fast, has `transform` and `inverse_transform`; excellent preprocessing, compression, de-correlation, denoising |
| Incremental PCA | `[Production Workhorse]` | Streaming/out-of-core variant with same semantics; ideal for batches or large $n$ |
| Kernel PCA | `[Specialized]` | Captures non-linear structure but $O(n^2)$ memory, no cheap out-of-sample scaling, hard to invert |
| Truncated SVD | `[Production Workhorse]` | The scalable linear method for sparse/high-dimensional matrices (text, recommendations) |
| FastICA | `[Specialized]` | Finds independent non-Gaussian latent sources (blind source separation, EEG/audio); sign/order ambiguous and assumes a linear mixing model |
| Factor Analysis | `[Specialized]` | Probabilistic Gaussian latent-factor model separating shared factors from per-feature noise; linear, rotation-friendly and exploratory |
| NMF | `[Specialized]` | Parts-based non-negative decomposition for interpretable additive topics/spectra; requires non-negative features |
| PLS Regression | `[Specialized]` | Supervised latent factors for correlated high-dimensional regression; uses the target and needs train-only fitting |
| Isomap | `[Specialized]` | Global geodesic manifold unfolding for small/medium non-linear data; graph connectivity and shortcut noise matter |
| Locally Linear Embedding (LLE) | `[Specialized]` | Local-geometry-preserving manifold embedding; sensitive to neighbour count and ill-conditioned local patches |
| Classical MDS | `[Specialized]` | Distance-preserving low-dimensional embedding for any pairwise distance matrix; transductive and $O(n^3)$, so small/medium exploratory use |
| Gaussian Random Projection | `[Specialized]` | Data-independent, very fast linear projection with Johnson–Lindenstrauss guarantees; approximate distance preservation and no variance interpretation |
| t-SNE | `[Specialized]` | Best-in-class 2-D visualization; no out-of-sample transform, stochastic, not for feature pipelines |
| UMAP | `[Specialized]` | Fast manifold visualization and usable embedding features; stochastic and requires `umap-learn` |
| Mutual Information Selection | `[Production Workhorse]` | Simple non-linear univariate screening; retains original interpretable features |

---

## 4. Trade-off comparison

| Algorithm | Status | Training speed | Inference latency | Scalability | Missing values | Interpretability | Key hyperparameters |
|---|---|---|---|---|---|---|---|
| PCA | [Production Workhorse] | Fast (randomized/full SVD) | Microseconds (matrix multiply) | High; randomized solver for large $n/p$ | No — impute first | High (variance explained, loadings) | `n_components`, `svd_solver`, `whiten` |
| Incremental PCA | [Production Workhorse] | Fast; streaming mini-batches | Microseconds | Excellent for out-of-core / large $n$ | No — impute first | High | `n_components`, `batch_size` |
| Kernel PCA | [Specialized] | Moderate–high ($O(n^2)$ kernel matrix) | Moderate (kernel evaluation against training points) | Limited to medium $n$; Nyström for larger data | No — impute first | Low–moderate | `n_components`, `kernel`, `gamma`, `degree` |
| Truncated SVD | [Production Workhorse] | Fast (randomized SVD) | Microseconds | Excellent for sparse / very high-dimensional matrices | No — impute first | High (latent factors, loadings) | `n_components`, `algorithm`, `n_iter` |
| FastICA | [Specialized] | Fast (iterative fixed-point ICA) | Microseconds (linear unmixing matrix) | High; converges best after standardisation and whitening | No — impute first | Moderate (independent latent components; sign/order ambiguous) | `n_components`, `whiten`, `max_iter`, `tol`, `fun` |
| Factor Analysis | [Specialized] | Fast (iterative EM / SVD factor extraction) | Microseconds (linear loadings) | High; scales with $p^2$ and latent dimension | No — impute first | High (Gaussian latent factors + noise variances) | `n_components`, `svd_method`, `max_iter`, `rotation` |
| NMF | [Specialized] | Moderate (multiplicative updates / coordinate descent) | Microseconds (linear projection) | Good on non-negative sparse features | No — impute first | High (parts-based additive basis) | `n_components`, `init`, `beta_loss`, `max_iter` |
| PLS Regression | [Specialized] | Fast (NIPALS/SVD on cross-covariance) | Microseconds | High; strong for $p \gg n$ and correlated blocks | No — impute first | High (latent factors correlated with target) | `n_components`, `scale`, `max_iter` |
| Isomap | [Specialized] | Moderate (kNN graph + shortest paths + eigendecomposition) | Low–moderate (out-of-sample approximation) | Small/medium $n$; graph memory grows with $n$ | No — impute first | Moderate (global geodesic structure) | `n_neighbors`, `n_components`, `path_method` |
| Locally Linear Embedding (LLE) | [Specialized] | Moderate (local weights + sparse eigenproblem) | Low–moderate (out-of-sample via local weights) | Small/medium $n$ | No — impute first | Moderate (local geometry preservation) | `n_neighbors`, `n_components`, `method`, `reg` |
| Classical MDS | [Specialized] | Moderate–slow (SMACOF / eigendecomposition, $O(n^3)$) | No native transform on new points (transductive) | Small/medium $n$ | No — impute first | Moderate (Euclidean distances on embedding) | `n_components`, `metric`, `n_init`, `max_iter` |
| Gaussian Random Projection | [Specialized] | Very fast (single random matrix multiply) | Microseconds (linear map) | Excellent; streaming/very high-dimensional data | No — impute first | Low (data-independent linear combinations) | `n_components`, `eps`, `random_state` |
| t-SNE | [Specialized] | Slow ($O(n^2)$ or Barnes-Hut $O(n\log n)$) | No native transform on new points (transductive) | Small/medium $n$ for visualization only | No — impute first | Low–moderate (visual only; distances not global) | `perplexity`, `learning_rate`, `max_iter`, `early_exaggeration` |
| UMAP | [Specialized] | Moderate (kNN graph + SGD) | Low–moderate (`transform` via learned graph) | Good for medium/large $n$ | No — impute first | Low–moderate | `n_neighbors`, `min_dist`, `n_components`, `metric` |
| Mutual Information Selection | [Production Workhorse] | Fast (univariate nonparametric estimates) | Zero at inference (column subset) | High | No — impute first | High (per-feature relevance scores) | `k`, `score_func` |

---

## 5. Benchmark design

- **Dataset:** Breast Cancer Wisconsin — 569 samples, 30 numeric features, binary label (benign = 1, malignant = 0).
- **Split:** stratified 80/20 (`RANDOM_STATE = 42`).
- **Preprocessing:** median impute + `StandardScaler` inside a `ColumnTransformer`.
- **Protocol:** for each reducer, fit on the training features only, transform train/test, then fit Logistic Regression on the training embedding and evaluate on the held-out test embedding. For t-SNE and Classical MDS, use 5-fold CV on the training embedding (transductive; no test transform).
- **Settings:** 10 components for PCA / Incremental PCA / Kernel PCA (RBF, $\gamma=0.02$) / Truncated SVD / FastICA (`whiten="unit-variance"`, `max_iter=500`) / Factor Analysis / NMF / PLS / Isomap (`n_neighbors=15`) / LLE (`n_neighbors=15`) / Classical MDS / Gaussian Random Projection / UMAP; 2 components for t-SNE visualization; `SelectKBest` with 10 features.
- **Metrics:** downstream accuracy, F1, ROC-AUC, PR-AUC, log-loss, Brier; trustworthiness ($k=10$); explained variance (where defined); reconstruction MSE (`inverse_transform`); fit and transform time.

---

## 6. Run it

```bash
python 07_dimensionality_and_manifolds/pipeline.py
```

Artifacts under `artifacts/07_dimensionality_and_manifolds/`:

```text
benchmark.csv
models.joblib                       # one full pipeline per reduction method
metadata.json
predictions.csv
mutual_info_scores.csv
plots/roc_pr.png
plots/mutual_info.png
plots/<method>_projection.png       # 2-D scatter for every reducer (PCA, FastICA, Factor Analysis, NMF, PLS, Isomap, LLE, t-SNE, UMAP, ...)
```

Verified results (held-out downstream Logistic Regression, 10 components unless noted): Classical MDS (~0.976), Gaussian Random Projection (~0.974), FastICA/Factor Analysis (~0.965), t-SNE (~0.960), Incremental/Kernel PCA and PLS (~0.956), PCA/Truncated SVD/MI/Isomap (~0.947), LLE (~0.939) and NMF/UMAP (~0.921) separate the methods on this 30-feature dataset; Classical MDS and t-SNE are scored by 5-fold CV on the training embedding. Trustworthiness differs sharply: Classical MDS/PCA-family methods exceed ~0.97, while ICA, Factor Analysis, NMF and random projection sit around ~0.95 because their axes are not optimized for local Euclidean neighbourhoods; random projection is data-independent, and NMF is fitted on MinMax-scaled rather than standardized data.

The live model defaults to **PCA (10) + Logistic Regression** with the 30 breast-cancer features; the details panel reports the latent dimensionality. FastICA, Factor Analysis, NMF, PLS, Isomap, LLE and Gaussian Random Projection live models are also selectable in the workbench; transductive Classical MDS and t-SNE are benchmark-only.

---

## 7. Practical notes

- **PCA vs MI:** PCA components are dense linear combinations — great for decorrelation and compression, hard to map back to original features. MI selection keeps the original 10 most informative columns, often nearly matching PCA's downstream accuracy with simpler, interpretable models.
- **Don't use t-SNE features in production:** the lack of an out-of-sample transform means new patients cannot be placed consistently. Use t-SNE only for the notebook/exploration plot. UMAP is the manifold method with a usable `transform`.
- **Standardize before PCA / Kernel PCA:** variance-based projections on unscaled features are dominated by large-unit columns (e.g., `area` vs `smoothness`).
- **FastICA and Factor Analysis:** use FastICA when the story is *independent sources* (artifact/signal separation, sensor mixing) and Factor Analysis when the story is *shared latent traits plus feature-specific noise* (psychometrics, psychometric-style survey factors, correlated biomarkers). Neither is a drop-in replacement for PCA compression — inspect loading stability and, for ICA, seed/sign consistency.
- **NMF vs PCA:** NMF's additive, non-negative parts aid interpretation, but standardization destroys the non-negative domain, so use MinMax scaling and inspect reconstruction; **PLS** is the supervised option when the target should guide compression; **Isomap/LLE** preserve non-linear manifold geometry but mostly suit exploratory visualization on small/medium data. **Classical MDS** is the distance-matrix analogue of PCA (and transductive), while **Gaussian Random Projection** is the cheap data-independent baseline for very wide data.
- **Kernel PCA** usually underperforms linear PCA on this dataset because the classes are already nearly linearly separable and the RBF kernel with fixed $\gamma$ does not preserve global variance; it can still be useful when classes lie on a non-linear manifold.
- **Evaluation subtlety:** comparing downstream accuracy across methods with different output dimensions is not apples-to-apples; the benchmark holds $k=10$ constant for all projection methods (except t-SNE, which is 2-D and scored on the training embedding only).

---

## 8. Notebook

`notebook.ipynb` covers feature-correlation EDA, standardized preprocessing, the full fifteen-method benchmark and trustworthiness comparison, mutual-information ranking, 2-D projection scatter plots for all reducers including NMF, PLS, Isomap, LLE, Classical MDS, Gaussian Random Projection and UMAP coloured by diagnosis, and a discussion of where each method belongs in a production pipeline.
