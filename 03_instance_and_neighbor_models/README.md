# 03 · Instance-Based & Neighbourhood Models

> **Production status tags:** `[Specialized]` Radius Neighbors, Kernel Density Estimation · `[Foundational]` KNN Classifier, KNN Regressor

Instance-based ("lazy") learners defer all computation to query time. They store the training set and predict by comparing a new point to its neighbours. This module benchmarks four neighbourhood methods across three tasks: KNN classification and Radius Neighbors on Breast Cancer, KNN regression on California Housing, and Kernel Density Estimation (KDE) for density modelling on credit features.

---

## 1. Mathematical intuition & objective functions

### 1.1 K-Nearest Neighbours (KNN)

There is no parametric model or explicit training loss: the "training objective" is simply to retain the data. At inference, for a query $x$, let $\mathcal{N}_k(x)$ be its $k$ closest training points under a distance metric (Euclidean / Minkowski $p=2$ here).

**KNN Classifier** — distance-weighted posterior over classes:

$$
\hat{P}(y=c \mid x) = \frac{\sum_{i \in \mathcal{N}_k(x)} w_i\,\mathbf{1}[y_i = c]}{\sum_{i \in \mathcal{N}_k(x)} w_i},
\qquad w_i = \frac{1}{d(x, x_i) + \varepsilon}
$$

(Uniform weights use $w_i=1$; the benchmark uses `weights="distance"`, $k=15$.) Prediction is $\hat{y} = \arg\max_c \hat{P}(y=c \mid x)$.

**KNN Regressor** — local weighted average:

$$
\hat{y}(x) = \frac{\sum_{i \in \mathcal{N}_k(x)} w_i\, y_i}{\sum_{i \in \mathcal{N}_k(x)} w_i}
$$

The benchmark uses $k=25$, `weights="distance"`, on scaled California Housing features.

Key properties:
- The effective model complexity is controlled by $k$: small $k$ = flexible/low bias/high variance; large $k$ = smooth/high bias/low variance.
- **Curse of dimensionality:** in high dimensions, Euclidean distances concentrate, so the gap between nearest and farthest neighbours shrinks. Feature scaling is mandatory (all features standardised here).
- Training cost is $O(np)$ memory; prediction cost is $O(np)$ brute force (KD-tree/Ball-tree acceleration only helps at low–moderate $p$).

### 1.2 Radius Neighbors

Instead of fixing $k$, Radius Neighbors takes **all** training points within distance $r$ of the query:

$$
\mathcal{B}_r(x) = \{i : d(x, x_i) \le r\}
$$

and classifies by weighted majority vote in $\mathcal{B}_r(x)$. In the benchmark, `radius=4.0` on standardized 30-D features, `outlier_label="most_frequent"` handles sparse regions with no neighbours. This adapts naturally to varying local density and acts as a novelty rejection mechanism: points with an empty ball are flagged as outliers rather than forced into a class. The trade-off is that a single global radius works poorly when class densities differ wildly.

### 1.3 Kernel Density Estimation (KDE)

KDE is the non-parametric continuous analogue of a histogram. For a sample $x_1, \ldots, x_n \in \mathbb{R}^d$:

$$
\hat{f}_h(x) = \frac{1}{n h^d}\sum_{i=1}^{n} K\!\left(\frac{x - x_i}{h}\right),
\qquad
K_{\text{Gaussian}}(u) = (2\pi)^{-d/2}\exp\!\left(-\frac{1}{2}\lVert u\rVert^2\right)
$$

- The bandwidth $h$ is the smoothing parameter: small $h$ produces spiky densities (low bias, high variance), large $h$ over-smooths. In scikit-learn's `KernelDensity` the bandwidth scales the kernel directly (`bandwidth=0.55` here); the log-likelihood $\sum_i \log \hat{f}_h(x_i^{\text{test}})$ is the natural evaluation metric, and its maximizer is the cross-validated $h$.
- KDE scales as $O(n^2)$ for fitting and $O(n \cdot n_{\text{queries}})$ for scoring with a Gaussian kernel, and is only practical directly in low dimensions ($d \lesssim 5$).
- The benchmark fits KDE on three standardized credit features (`credit_score`, `debt_to_income`, `utilization`) after train/test split, and reports mean held-out log-likelihood. It can serve as a generative anomaly score: low density = unusual observation.

---

## 2. Production status rationale

| Algorithm | Status | Why |
|---|---|---|
| KNN Classifier | `[Foundational]` | Excellent small-data baseline and interpretable ("similar cases"), but slow at inference and weak in high dimensions |
| KNN Regressor | `[Foundational]` | Same trade-offs; useful for local interpolation, imputation and spatial data |
| Radius Neighbors | `[Specialized]` | Variable-density decisions and novelty rejection; global radius is hard to tune |
| Kernel Density Estimation | `[Specialized]` | Flexible density estimation/anomaly scoring in low dimensions; does not scale to high $d$ or large $n$ |

---

## 3. Trade-off comparison

| Algorithm | Status | Training speed | Inference latency | Scalability | Missing values | Interpretability | Key hyperparameters |
|---|---|---|---|---|---|---|---|
| KNN Classifier | [Foundational] | Instant (store data) | High ($O(np)$; grows with $n$) | Poor beyond ~10⁵ rows / high $d$; approximate NN helps | No — impute first | High (neighbours are explanations) | `n_neighbors`, `weights`, `metric`, `p` |
| KNN Regressor | [Foundational] | Instant | High | Poor at scale / high $d$ | No — impute first | High (local averages) | `n_neighbors`, `weights`, `metric` |
| Radius Neighbors | [Specialized] | Instant | Moderate–high (range query) | Poor in high $d$; radius becomes meaningless | No — impute first | High (neighbourhood members) | `radius`, `weights`, `outlier_label` |
| Kernel Density Estimation | [Specialized] | Fast–moderate ($O(n^2)$) | Moderate–high (sum over all points) | Low–medium; low dimensions only | No — impute first | Moderate–high (density surface; bandwidth controls smoothness) | `kernel`, `bandwidth`, `metric` |

---

## 4. Benchmark design

| Task | Dataset | Method | Primary metrics |
|---|---|---|---|
| Classification | Breast Cancer Wisconsin (569 × 30, 80/20 stratified) | KNN (`k=15`, distance weights), Radius Neighbors (`r=4.0`) | accuracy, F1, ROC-AUC, PR-AUC, log-loss, Brier |
| Regression | California Housing (20,640 × 8, 80/20) | KNN Regressor (`k=25`, distance weights) | RMSE, MAE, MAPE, R² |
| Density estimation | Synthetic Credit Default (3 numeric features) | Gaussian KDE (`bandwidth=0.55`) | mean test log-likelihood |

Preprocessing: every estimator is a `Pipeline` with a `ColumnTransformer` performing median imputation, `StandardScaler` on numeric features and `OneHotEncoder(handle_unknown="ignore")` for categoricals (credit/housing), fitted on the training split only. The KDE model is stored together with its fitted scaler.

**Label semantics:** Breast Cancer follows scikit-learn (`1 = benign`, `0 = malignant`); credit `1 = default`.

---

## 5. Run it

```bash
python 03_instance_and_neighbor_models/pipeline.py
```

Artifacts:

```text
artifacts/03_instance_and_neighbor_models/
├── benchmark.csv
├── models.joblib            # KNN Classifier, Radius Neighbors, KNN Regressor, KDE bundle
├── metadata.json
├── predictions.csv
└── plots/
    ├── roc_pr.png
    ├── knn_regression_diagnostics.png
```

Live prediction supports KNN Classifier, Radius Neighbors (classification) and KDE (returns log-density and density for a 3-feature input).

---

## 6. What to look for

- KNN reaches ~0.99 ROC-AUC on Breast Cancer; Radius Neighbors is somewhat lower because a fixed radius in 30-D standardized space is a blunt instrument. Try a range of radii and watch the empty-neighbourhood rate.
- Because the target is benign/malignant, KNN predictions are smooth probability estimates based on the 15 closest historical tumours — useful for "case-based explanation" in clinical settings.
- KNN regression on housing is competitive with linear models but inference cost grows linearly with the training set; approximate nearest-neighbour libraries (FAISS, HNSW) are the production remedy.
- For KDE, compare test log-likelihood across bandwidths 0.2–1.5 to see the bias–variance trade-off directly.

---

## 7. Notebook

`notebook.ipynb` covers dataset shapes and class balance, why scaling dominates distance-based methods, the classification + regression + KDE benchmark table, ROC/PR curves, KNN regression residual diagnostics, and a bandwidth sensitivity experiment for KDE.
