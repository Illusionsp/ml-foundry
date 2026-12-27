# 06 · Clustering & Customer Segmentation

> **Production status tags:** `[Production Workhorse]` K-Means, MiniBatch K-Means, Gaussian Mixture Model · `[Specialized]` Bayesian Gaussian Mixture, MeanShift, BIRCH, Affinity Propagation, DBSCAN, HDBSCAN, Spectral Clustering, OPTICS, Fuzzy C-Means · `[Foundational]` Agglomerative (Hierarchical)

Clustering is unsupervised structure discovery: given only features $x_1, \dots, x_n$, partition them (or score their membership) so that points in the same group are more similar than points in different groups. There is no single objective every algorithm optimizes, so this module benchmarks thirteen methods on the classic customer-segmentation geometry (annual income vs spending score, five well-separated segments plus background noise) using **internal validity metrics** and a PCA projection.

---

## 1. Mathematical intuition & objective functions

### 1.1 K-Means (Lloyd's algorithm)

K-Means minimizes the **within-cluster sum of squares (inertia)** over assignments $c_i \in \{1,\dots,K\}$ and centroids $\mu_k$:

$$
J = \sum_{i=1}^{n}\left\lVert x_i - \mu_{c_i}\right\rVert_2^2
$$

It alternates two steps until convergence: (1) assign each point to its nearest centroid, (2) recompute centroids as cluster means. Each step decreases $J$, so convergence to a local optimum is guaranteed; `n_init=10` restarts mitigate bad local minima. K-Means assumes roughly spherical, similar-sized clusters and is sensitive to scaling (hence standardization) and outliers. **MiniBatch K-Means** uses random mini-batches ($b=256$) to update centroids, giving large speed/memory gains for streaming or web-scale data at a small accuracy cost.

### 1.2 Gaussian Mixture Model (GMM)

GMM is the probabilistic generalization of K-Means: it assumes data are drawn from a mixture of $K$ Gaussians:

$$
p(x) = \sum_{k=1}^{K} \pi_k\, \mathcal{N}(x \mid \mu_k, \Sigma_k)
$$

Parameters are fit by **Expectation–Maximization (EM)**:

- **E-step:** responsibility of component $k$ for point $i$:
  $\gamma_{ik} = \dfrac{\pi_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_j \pi_j \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}$
- **M-step:** update $\pi_k = \frac{1}{n}\sum_i \gamma_{ik}$, $\mu_k = \frac{\sum_i \gamma_{ik}x_i}{\sum_i \gamma_{ik}}$, and $\Sigma_k$ from weighted covariances (full covariance here).

EM maximizes the log-likelihood $\sum_i \log p(x_i)$ and monotonically increases it. Unlike K-Means, GMM models **elliptical clusters** with different shapes/orientations and yields **soft memberships** ($\gamma_{ik}$); `n_init=3` restarts and `reg_covar=1e-4` stabilize covariance estimation.

### 1.2b Bayesian Gaussian Mixture

A Bayesian GMM places a Dirichlet-process prior over mixture weights (and optional priors over means/covariances) and maximizes the variational lower bound instead of the plain likelihood. The concentration prior lets irrelevant components collapse toward zero weight, so `n_components=5` can yield fewer effective clusters automatically:

$$
p(\pi) = \mathrm{Dir}(\alpha/K, \dots, \alpha/K), \qquad
\mathcal{L}(q) = \mathbb{E}_q[\log p(X, Z, \pi)] - \mathbb{E}_q[\log q(Z, \pi)].
$$

It is useful when the number of segments is uncertain; the cost is a variational approximation (local optima possible) and slower fitting than standard EM.

### 1.2c MeanShift

MeanShift is a non-parametric **mode-seeking** algorithm. Starting from each point (or seeded bins), it iterates

$$
m(x) = \frac{\sum_i K\!\left(\frac{\lVert x-x_i\rVert}{h}\right) x_i}{\sum_i K\!\left(\frac{\lVert x-x_i\rVert}{h}\right)}, \qquad x \leftarrow m(x)
$$

until convergence. Points whose trajectories end at the same mode form a cluster; the bandwidth $h$ sets the kernel scale and implicitly controls the number of clusters. It needs no $K$, handles arbitrary shapes, and can label clusters from new points, but complexity grows with $n$ and bandwidth selection is critical.

### 1.2d BIRCH

BIRCH compresses the dataset into a **Clustering Feature (CF) tree** in one pass. Each CF entry stores $(N, \overrightarrow{LS}, SS)$ — count, linear sum and sum of squares — which is enough to compute a subcluster centroid and radius. New points are inserted into a CF node when the merged subcluster threshold radius remains below `threshold`; leaves form subclusters that are then grouped by agglomerative clustering into `n_clusters`. Memory is bounded by the tree size, making BIRCH attractive for large/streaming datasets, though its spherical subcluster assumption can hurt non-convex clusters.

### 1.2e Affinity Propagation

Affinity Propagation is an exemplar-based message-passing algorithm. It takes a similarity matrix $s(i,k)$ (here negative squared Euclidean distance, $s(i,k) = -\lVert x_i - x_k\rVert^2$) with diagonal entries $s(k,k)$ set to the **preference**; larger preference produces more clusters. Two messages are exchanged between every pair of points:

$$
r(i,k) \leftarrow s(i,k) - \max_{k' \ne k}\left[a(i,k') + s(i,k')\right],
\qquad
a(i,k) \leftarrow \min\!\left(0,\ r(k,k) + \sum_{i' \ne i, k}\max(0, r(i',k))\right),
$$

where $r(i,k)$ is the responsibility of exemplar $k$ for point $i$ and $a(i,k)$ its availability. After damping ($\lambda=0.9$ here) to prevent oscillation, each point is assigned to the exemplar maximizing $a(i,k)+r(i,k)$. Affinity Propagation discovers the number of clusters itself and chooses real data points as centres, which makes segments directly interpretable. Its $O(n^2)$ time and memory message passing limits it to small/medium datasets, and the preference strongly controls granularity.

### 1.3 DBSCAN (Density-Based Spatial Clustering of Applications with Noise)

DBSCAN defines clusters as dense regions separated by sparse regions. For parameters $\varepsilon$ (`eps`) and `min_samples`:
- A point is a **core point** if at least `min_samples` points (including itself) lie within distance $\varepsilon$.
- Core points within $\varepsilon$ are density-connected and form a cluster; non-core points within $\varepsilon$ of a core point are border points assigned to that cluster.
- All remaining points are labelled **noise** ($-1$).

It finds **arbitrary-shaped clusters**, does not require specifying $K$, and explicitly flags outliers, but a single global $\varepsilon$ struggles with varying densities (and in high dimensions distances concentrate).

### 1.4 HDBSCAN (Hierarchical DBSCAN)

HDBSCAN removes the single-$\varepsilon$ assumption:
1. Build a mutual-reachability graph using core distances $d_{\text{mreach}}(a,b) = \max(\text{core}_k(a), \text{core}_k(b), d(a,b))$.
2. Construct a minimum spanning tree and a hierarchy of connected components across all density thresholds.
3. **Condense** the hierarchy using `min_cluster_size`, keeping clusters that persist over the widest density range, and choose clusters via excess-of-mass (`cluster_selection_method="eom"`).
4. Points not in any selected cluster are noise ($-1$).

The benchmark uses `min_cluster_size=30`, `min_samples=10`. HDBSCAN handles **variable-density clusters** and needs no `eps` tuning; it is slower than K-Means but still practical for tens of thousands of rows.

### 1.5 Spectral Clustering

Spectral clustering treats the data as a graph and finds clusters as **well-separated graph cuts**. Build a sparse affinity matrix $W$ (here a symmetric $k$-nearest-neighbour graph with $k=15$ neighbours and Gaussian/RBF edge weights from the nearest-neighbour distances), degree matrix $D = \mathrm{diag}(W\mathbf{1})$, and normalized graph Laplacian

$$
L_{\text{sym}} = I - D^{-1/2} W D^{-1/2}.
$$

The eigenvectors associated with the smallest eigenvalues of $L_{\text{sym}}$ form a low-dimensional spectral embedding $U \in \mathbb{R}^{n\times K}$ (using the $K$ smallest eigenvectors); rows of $U$ are then clustered with K-Means. This approximately minimizes the **normalized cut** objective

$$
\mathrm{Ncut}(A_1,\dots,A_K) = \sum_{k=1}^{K} \frac{\mathrm{cut}(A_k, \bar{A}_k)}{\mathrm{vol}(A_k)},
$$

which penalizes cuts that separate small, weakly connected groups. Spectral clustering can recover non-convex, elongated or ring-shaped clusters that K-Means cannot, and it does not assume a centroid geometry. The cost is building/storing the graph and an eigendecomposition ($O(n^2)$ memory in the dense case; sparse solvers help), and there is **no native out-of-sample `predict`** — new points must be assigned by nearest-cluster rules or a Nyström/approximate extension.

### 1.6 OPTICS (Ordering Points To Identify the Clustering Structure)

OPTICS generalizes DBSCAN to **varying density** without choosing a single global $\varepsilon$. For each point it computes a core distance $d_{\text{core}}(p)$ (distance to its `min_samples`-th nearest neighbour) and a reachability distance from a predecessor $q$:

$$
d_{\text{reach}}(p \mid q) = \max\left(d_{\text{core}}(q),\ \lVert p-q\rVert\right).
$$

A priority-queue traversal produces a point ordering whose **reachability plot** shows valleys (dense clusters) separated by peaks (sparse regions). Clusters are extracted either by a horizontal `max_eps` cut (DBSCAN-style) or by the `xi` steepness method that identifies valleys in the plot; `min_cluster_size` controls the smallest extractable valley. OPTICS handles clusters of different densities and explicitly labels noise ($-1$), but its output depends on reachability extraction parameters and it has **no native `predict`** for unseen points (the fitted model can assign via nearest-neighbour logic instead).

### 1.7 Agglomerative (Hierarchical) Clustering

Bottom-up hierarchical clustering starts with each point as its own cluster and repeatedly merges the two closest clusters. With **Ward linkage** (used here, `n_clusters=5`), the merge cost is the increase in within-cluster sum of squares:

$$
\Delta(A, B) = \frac{|A|\,|B|}{|A|+|B|}\left\lVert \mu_A - \mu_B\right\rVert_2^2
$$

Ward linkage produces compact, similarly sized clusters and a full dendrogram from which any number of clusters can be cut. Cost is $O(n^2)$ memory/time (or $O(n^2\log n)$), so it is suited to small/medium datasets.

### 1.8 Fuzzy C-Means (FCM)

FCM (Bezdek) generalizes K-Means to **soft membership**. It minimizes

$$
J_m = \sum_{i=1}^{n}\sum_{k=1}^{K} u_{ik}^{\,m}\left\lVert x_i - c_k\right\rVert_2^2,
\qquad \sum_{k=1}^{K} u_{ik} = 1,\quad u_{ik} \ge 0
$$

with fuzzifier $m > 1$ (here $m=2$; as $m \to 1^+$ it approaches hard K-Means). Alternating updates:

$$
u_{ik} = \frac{1}{\sum_{j=1}^{K}\left(\frac{\lVert x_i - c_k\rVert}{\lVert x_i - c_j\rVert}\right)^{\frac{2}{m-1}}},
\qquad
c_k = \frac{\sum_i u_{ik}^m x_i}{\sum_i u_{ik}^m}
$$

FCM is implemented from scratch in `utils/clustering.py` (`class FuzzyCMeans`, shared with the repository's utility package) with only NumPy/SciPy. Its value is in **overlapping segments**: a customer can be 70% "loyal high-spender" and 30% "budget explorer", and marketing can target by membership degree.

---

## 2. Internal validation metrics

Without labels, we judge partitions by how compact and separated they are (all computed on standardized features; DBSCAN/HDBSCAN noise points excluded from silhouette/DB/CH):

| Metric | Definition | Direction | Notes |
|---|---|---|---|
| **Silhouette** | $s(i) = \frac{b(i)-a(i)}{\max(a(i), b(i))}$, where $a(i)$ is mean intra-cluster distance and $b(i)$ mean distance to the nearest other cluster | Higher (≤ 1) | Works for any shape; penalizes noise handling indirectly |
| **Davies–Bouldin** | $\frac{1}{K}\sum_k \max_{j \ne k}\frac{\sigma_k + \sigma_j}{d(c_k, c_j)}$ | Lower (≥ 0) | Ratio of within-cluster scatter to between-centroid distance |
| **Calinski–Harabasz** | $\frac{\mathrm{tr}(B_K)/(K-1)}{\mathrm{tr}(W_K)/(n-K)}$ | Higher | Between/within variance ratio; biased toward convex clusters |

Silhouette is the primary metric for this module. The synthetic generator also returns **latent ground-truth labels** (5 segments plus background noise labelled `-1`); they are used only in the notebook for adjusted-Rand diagnostics and never during fitting.

---

## 3. Production status rationale

| Algorithm | Status | Why |
|---|---|---|
| K-Means | `[Production Workhorse]` | Fast, simple, predictable; the default segmentation tool when clusters are roughly convex |
| MiniBatch K-Means | `[Production Workhorse]` | Scales to streaming/millions of rows with nearly identical partitions |
| Gaussian Mixture | `[Production Workhorse]` | Soft probabilities, elliptical clusters, density values for anomaly scoring; robust go-to when K-Means geometry is too rigid |
| Bayesian Gaussian Mixture | `[Specialized]` | Automatic component pruning via Dirichlet-process prior; useful when K is unknown, at higher variational cost |
| MeanShift | `[Specialized]` | Finds modes without a fixed K; bandwidth-sensitive and slower on large n, good for small/medium spatial or segmentation data |
| BIRCH | `[Specialized]` | Single-pass bounded-memory CF-tree clustering for large/streaming data; spherical subclusters can merge non-convex groups |
| Affinity Propagation | `[Specialized]` | Chooses exemplars automatically with no fixed K and real data points as centres; $O(n^2)$ memory/time and preference-sensitive |
| DBSCAN | `[Specialized]` | Non-convex shapes and explicit noise; requires density-aware `eps` tuning per dataset |
| HDBSCAN | `[Specialized]` | Variable densities without a global `eps`; exploratory analytics and geospatial/hotspot detection |
| Spectral Clustering | `[Specialized]` | Non-convex graph-cut clusters when K-Means geometry fails; needs graph construction/scaling and new-point assignment strategy |
| OPTICS | `[Specialized]` | Variable-density clusters and reachability diagnostics; no native predict and extraction parameters need care |
| Agglomerative | `[Foundational]` | Dendrograms, taxonomy building, small data; $O(n^2)$ memory limits scale |
| Fuzzy C-Means | `[Specialized]` | Overlapping segments and graded memberships; extra hyperparameter $m$ and no built-in noise class |

---

## 4. Trade-off comparison

| Algorithm | Status | Training speed | Inference latency | Scalability | Missing values | Interpretability | Key hyperparameters |
|---|---|---|---|---|---|---|---|
| K-Means | [Production Workhorse] | Fast ($O(nKd)$ per iteration) | Microseconds (nearest centroid) | High; mini-batch for larger data | No — impute first | High (centroids, inertia) | `n_clusters`, `n_init`, `max_iter` |
| MiniBatch K-Means | [Production Workhorse] | Very fast; constant-memory batches | Microseconds | Excellent for streaming / large $n$ | No — impute first | High (centroids) | `n_clusters`, `batch_size`, `max_iter` |
| Gaussian Mixture | [Production Workhorse] | Moderate (EM iterations, full covariances) | Low (mixture likelihood) | Medium; $O(nKd^2)$ with full covariance | No — impute first | High (means, covariances, responsibilities) | `n_components`, `covariance_type`, `reg_covar`, `n_init` |
| Bayesian Gaussian Mixture | [Specialized] | Moderate (variational EM with Dirichlet-process prior) | Low (posterior responsibilities) | Medium; full covariance $O(kd^2)$, prunes unneeded components | No — impute first | Moderate–high (soft memberships + effective component count) | `n_components`, `weight_concentration_prior_type`, `covariance_type`, `n_init` |
| MeanShift | [Specialized] | Slow; iterative mode seeking over points | Moderate (nearest mode) | Limited to small/medium n | No — impute first | High (discovered modes, no fixed K) | `bandwidth`, `bin_seeding`, `min_bin_freq`, `cluster_all` |
| BIRCH | [Specialized] | Very fast; single-pass CF-tree | Low (tree/subcluster assignment) | Excellent for large/streaming n with bounded memory | No — impute first | Moderate (CF subcluster statistics) | `threshold`, `branching_factor`, `n_clusters` |
| Affinity Propagation | [Specialized] | Slow ($O(n^2)$ message passing) | Microseconds (nearest exemplar) | Small/medium $n$; memory $O(n^2)$ | No — impute first | High (exemplars are real data points) | `preference`, `damping`, `max_iter`, `affinity` |
| DBSCAN | [Specialized] | Fast with spatial index | No native `predict` for new points | Medium; degrades in high $d$ | No — impute first | High (core/border/noise) | `eps`, `min_samples`, `metric` |
| HDBSCAN | [Specialized] | Moderate (MST + hierarchy) | No native `predict` on the fitted partition | Medium; approximate for large $n$ | No — impute first | Medium–high (cluster hierarchy, persistence) | `min_cluster_size`, `min_samples`, `cluster_selection_method` |
| Spectral Clustering | [Specialized] | Moderate; sparse graph + eigendecomposition | No native `predict`; assign new points to nearest cluster or use Nyström | Limited to small/medium $n$; memory grows with neighbourhood graph | No — impute first | Moderate (graph-cut clusters; affinity construction matters) | `n_clusters`, `affinity`, `n_neighbors`, `assign_labels`, `gamma` |
| OPTICS | [Specialized] | Moderate; ordering + reachability plot | No native `predict`; extraction parameters determine labels | Moderate; variable-density neighbourhood search | No — impute first | Moderate–high (reachability plot exposes density structure) | `min_samples`, `xi`, `min_cluster_size`, `max_eps` |
| Agglomerative | [Foundational] | Moderate–slow ($O(n^2)$–$O(n^2\log n)$) | No predicted assignment for new points | Small/medium $n$; memory $O(n^2)$ | No — impute first | Very high with dendrogram | `n_clusters`, `linkage`, `metric` |
| Fuzzy C-Means | [Specialized] | Fast ($O(nKd)$ per iteration) | Microseconds (centroid distances + memberships) | High | No — impute first | High (soft memberships, overlap) | `n_clusters`, $m$ (fuzzifier), `max_iter` |

---

## 5. Benchmark design

- **Dataset:** Synthetic Customer Segmentation — 1,600 customers, 2 features (`annual_income_k` in 8–220k, `spending_score` 1–100). Five Gaussian segments around (20k, 20), (55k, 50), (95k, 85), (165k, 20), (75k, 105) with different spreads, plus 80 uniform background points (5%) labelled as noise in the ground truth.
- **Preprocessing:** median impute + `StandardScaler`, fitted once and reused in each model `Pipeline`. Because clustering is unsupervised, fitting the scaler on the full sample is not supervised leakage; the same fitted pipeline transforms live inputs.
- **Settings:** K-Means / MiniBatch / GMM / Spectral / Agglomerative / FCM with $K=5$; GMM `covariance_type="full"`, `n_init=3`; Bayesian GMM `weight_concentration_prior_type="dirichlet_process"`, `n_init=2`; MeanShift `bandwidth=0.4`, `bin_seeding=True`; BIRCH `threshold=0.5`, `n_clusters=5`; Affinity Propagation `preference=-20`, `damping=0.9`, `max_iter=300`; DBSCAN `eps=0.15`, `min_samples=10`; HDBSCAN `min_cluster_size=30`, `min_samples=10`, `eom`; Spectral `affinity="nearest_neighbors"`, `n_neighbors=15`, `assign_labels="kmeans"`; OPTICS `min_samples=10`, `xi=0.05`, `min_cluster_size=0.05`; Agglomerative Ward; FCM $m=2$, `max_iter=150`.

| Algorithm | Settings |
|---|---|
| K-Means | `n_clusters=5`, `n_init=10`, `max_iter=300` |
| MiniBatch K-Means | `n_clusters=5`, `batch_size=256`, `n_init=10` |
| Gaussian Mixture | `n_components=5`, `covariance_type="full"`, `reg_covar=1e-4`, `n_init=3` |
| Bayesian Gaussian Mixture | `n_components=5`, `covariance_type="full"`, `dirichlet_process` prior, `n_init=2` |
| MeanShift | `bandwidth=0.4`, `bin_seeding=True`, `min_bin_freq=20` |
| BIRCH | `n_clusters=5`, `threshold=0.5`, `branching_factor=50` |
| Affinity Propagation | `preference=-20.0`, `damping=0.9`, `max_iter=300` |
| DBSCAN | `eps=0.15`, `min_samples=10` |
| HDBSCAN | `min_cluster_size=30`, `min_samples=10`, `eom` |
| Spectral Clustering | `n_clusters=5`, `affinity="nearest_neighbors"`, `n_neighbors=15`, `assign_labels="kmeans"` |
| OPTICS | `min_samples=10`, `xi=0.05`, `min_cluster_size=0.05`, `n_jobs=1` |
| Agglomerative | `n_clusters=5`, `linkage="ward"` |
| Fuzzy C-Means | `n_clusters=5`, `m=2.0`, `max_iter=150`, `tol=1e-4` |

---

## 6. Run it

```bash
python 06_clustering_and_segmentation/pipeline.py
```

Artifacts under `artifacts/06_clustering_and_segmentation/`:

```text
benchmark.csv
models.joblib
metadata.json
cluster_labels.csv
plots/cluster_projection.png          # K-Means segments in PCA space
plots/cluster_projection_dbscan.png    # DBSCAN incl. noise markers
```

Verified results on the 2-D dataset (standardized): OPTICS reaches the highest silhouette (~0.85) and finds all 5 segments, but labels ~27% of points as noise, so its score partly reflects excluding ambiguous points; DBSCAN and HDBSCAN recover all 5 segments at ~0.82 while flagging ~3–4% as noise. K-Means, MiniBatch K-Means, MeanShift, Fuzzy C-Means and Affinity Propagation reach ~0.78 (Affinity Propagation chooses 5 exemplars automatically at `preference=-20`, with 0% noise and ~3.2 s fit time from its O(n²) message passing), Spectral Clustering ~0.77, Bayesian GMM ~0.76, Agglomerative ~0.76, BIRCH ~0.66 and full-covariance GMM ~0.74. That ordering is expected: density methods fit the ground-truth mechanism (compact islands + noise) while centroid/EM methods must assign every background point to some cluster; compare noise fractions and ARI before declaring a density method the winner.

Live prediction: choose K-Means, MiniBatch K-Means, Gaussian Mixture, Bayesian Gaussian Mixture, MeanShift, BIRCH, Affinity Propagation or Fuzzy C-Means, enter income and spending score, and receive a cluster ID, centroid distance and (for GMM/Bayesian GMM/FCM) soft membership probabilities. Models without a native out-of-sample assignment (DBSCAN, HDBSCAN, Spectral, OPTICS, Agglomerative) are benchmark-only and raise an informative error if selected.

---

## 7. Practical notes

- **Choosing $K$:** elbow (inertia) and silhouette curves for K-Means/GMM; for HDBSCAN inspect cluster persistence rather than forcing $K$.
- **Scaling matters:** income spans 8–220 while spending spans 1–100; without standardization income would dominate DBSCAN's radius and K-Means inertia.
- **Evaluating against business goals:** a high silhouette is not the end goal — segments must be actionable (size, stability over time, distinct marketing response).
- **Stability:** fit on bootstrap resamples or different time windows and measure adjusted Rand index between runs; segments that do not persist are artifacts.
- **DBSCAN `eps` tuning:** use a k-distance plot (sorted distance to the k-th nearest neighbour) and look for the knee; here `eps=0.15` on the standardized scale cleanly separates the five islands from the background.
- **Spectral vs centroid methods:** spectral clustering is worth trying when clusters are connected but non-convex; inspect the affinity graph and tune `n_neighbors`/`gamma`, and plan how new points will be assigned because there is no native `predict`.
- **OPTICS diagnostics:** read the reachability plot alongside metrics; a high silhouette with a large noise fraction can hide over-rejection, so compare cluster sizes and stability.

---

## 8. Notebook

`notebook.ipynb` covers EDA of the income/spending geometry, scaling inspection, the thirteen-model benchmark (including Bayesian GMM, MeanShift, BIRCH and Affinity Propagation), a 12-panel PCA projection of every partitioner's cluster assignments, ground-truth contingency (ARI) as a sanity check, and a DBSCAN `eps` sensitivity sweep.
