# 08 · Anomaly Detection & Association Rules

> **Production status tags:** `[Production Workhorse]` Isolation Forest, FP-Growth · `[Specialized]` One-Class SVM, Local Outlier Factor (novelty), Elliptic Envelope · `[Foundational]` Apriori

This module covers two unsupervised pattern-discovery tasks that often sit beside supervised models in production: **finding rare/unusual observations** (fraud triage, telemetry, quality control) and **finding co-occurrence patterns** (market-basket analysis, cross-sell, root-cause rule mining). Four anomaly detectors are benchmarked on a synthetic transaction dataset with planted outliers (5%), and two frequent-itemset miners (Apriori, FP-Growth) on a synthetic grocery basket.

---

## 1. Mathematical intuition & objective functions

### 1.1 Isolation Forest

Isolation Forest exploits a simple observation: anomalies are **few and different**, so they are easier to isolate. The algorithm builds an ensemble of random binary trees (`ExtraTree`-like). At each node, a random feature and a random split value between its min and max are chosen, partitioning the data recursively until points are isolated (or `max_samples` depth limits are reached).

For a point $x$, the **path length** $h(x)$ is the number of edges from the root to the leaf where $x$ lands. The anomaly score aggregates path lengths over $T$ trees:

$$
s(x, n) = 2^{-\dfrac{\mathbb{E}[h(x)]}{c(n)}},
\qquad
c(n) = 2H(n-1) - \frac{2(n-1)}{n}
$$

where $c(n)$ is the average path length of an unsuccessful BST search (harmonic number $H(i) \approx \ln i + 0.5772$). Scores near 1 indicate anomalies (short paths), scores below ~0.5 indicate normal points. No distance metric or density assumption is needed, and the cost is $O(T\,n\log m)$ with subsample size $m$ — it scales to large data, handles mixed feature types after encoding, and is robust to irrelevant features (they are rarely chosen for splits). Contamination sets the threshold (here `contamination=0.05`).

### 1.2 One-Class SVM

One-Class SVM (Schölkopf et al.) learns a boundary around the normal data. In the dual, it solves

$$
\min_{\alpha}\ \frac{1}{2}\sum_{i,j}\alpha_i\alpha_j K(x_i,x_j)
\quad \text{s.t.}\quad 0 \le \alpha_i \le \frac{1}{\nu n},\quad \sum_i \alpha_i = 1
$$

The decision function is $f(x) = \sum_i \alpha_i K(x_i, x) - \rho$, with $\rho$ the offset at the boundary. The RBF kernel $K(x,x') = \exp(-\gamma\lVert x-x'\rVert^2)$ makes the boundary non-linear around the high-density region. The parameter $\nu \in (0,1]$ is an **upper bound on the fraction of training outliers** and a lower bound on the fraction of support vectors (here $\nu = 0.05$). It is sensitive to `gamma` and feature scaling, and kernel computation scales as $O(n^2)$–$O(n^3)$; for large datasets use `SGDOneClassSVM` or subsampling.

### 1.3 Local Outlier Factor (LOF) — novelty mode

LOF (Breunig et al.) compares the **local density** of a point to the local densities of its neighbours, so it detects points that are anomalous *relative to their neighbourhood* even when global densities vary.

1. **k-distance** $d_k(x)$: distance to the $k$-th nearest neighbour; $\mathcal{N}_k(x)$ contains all points within $d_k(x)$.
2. **Reachability distance:** $d_{\text{reach},k}(x, y) = \max\left(d_k(y), d(x,y)\right)$.
3. **Local reachability density:**
   $$
   \mathrm{lrd}_k(x) = \left(\frac{1}{|\mathcal{N}_k(x)|}\sum_{y \in \mathcal{N}_k(x)} d_{\text{reach},k}(x,y)\right)^{-1}
   $$
4. **LOF score:**
   $$
   \mathrm{LOF}_k(x) = \frac{1}{|\mathcal{N}_k(x)|}\sum_{y \in \mathcal{N}_k(x)} \frac{\mathrm{lrd}_k(y)}{\mathrm{lrd}_k(x)}
   $$

$\mathrm{LOF} \approx 1$ means density similar to neighbours; $\mathrm{LOF} \gg 1$ flags an outlier. The benchmark uses `n_neighbors=35` and `novelty=True` so the model can score **new** points at inference (`decision_function` is positive for inliers, negative for outliers).

### 1.4 Elliptic Envelope

Elliptic Envelope fits a robust Gaussian (elliptical) envelope to the inliers using the **Minimum Covariance Determinant (MCD)** estimator: it finds the subset of $h$ observations whose sample covariance has the lowest determinant. Given robust location $\hat{\mu}$ and covariance $\hat{\Sigma}$, the **Mahalanobis distance**

$$
D^2(x) = (x - \hat{\mu})^\top \hat{\Sigma}^{-1}(x - \hat{\mu})
$$

follows approximately $\chi^2_p$ for Gaussian data, and points with $D^2(x) > \chi^2_{p,\,1-\alpha}$ are flagged. MCD tolerates up to nearly 50% contaminated training data (depending on support fraction), which makes it robust to masking (outliers hiding each other). Assumption: inliers are approximately one elliptical Gaussian cloud; it is fast and highly interpretable (covariance structure), but fails for multi-modal or non-elliptical normal data.

### 1.5 Frequent itemsets: Apriori and FP-Growth

Let $\mathcal{T} = \{T_1, \dots, T_N\}$ be transactions over items $I$. An itemset $X \subseteq I$ has **support**

$$
\mathrm{supp}(X) = \frac{|\{t : X \subseteq T_t\}|}{N}
$$

Frequent itemsets have support $\ge$ `min_support` (here 0.03). From them, **association rules** $A \Rightarrow B$ (disjoint, $A \cup B$ frequent) are measured by

$$
\text{confidence}(A \Rightarrow B) = \frac{\mathrm{supp}(A \cup B)}{\mathrm{supp}(A)},
\qquad
\text{lift}(A \Rightarrow B) = \frac{\mathrm{supp}(A \cup B)}{\mathrm{supp}(A)\,\mathrm{supp}(B)}
$$

**Apriori** (Agrawal & Srikant, 1994) uses the anti-monotonicity property ("all subsets of a frequent itemset are frequent"): it generates candidate $(k+1)$-itemsets from frequent $k$-itemsets and prunes those containing infrequent subsets, scanning the database once per level. It is simple but can suffer from candidate explosion and repeated scans.

**FP-Growth** (Han et al., 2000) avoids candidate generation. It compresses transactions into a **frequent-pattern tree (FP-tree)** where shared item prefixes are shared paths, ordered by descending item frequency. Mining proceeds recursively over the tree by building *conditional FP-trees* for each item suffix, which is typically much faster on dense/long transactions. Both are implemented via `mlxtend` (`apriori`, `fpgrowth`, `association_rules`) and should produce identical frequent itemsets; any differences reflect implementation/tie-handling details.

Rules are ranked by `lift` (lift > 1 means positive association beyond chance), also reporting support and confidence; the benchmark filters to `confidence >= 0.5`, `lift > 1.0`, `max_len=3`.

---

## 2. Production status rationale

| Algorithm | Status | Why |
|---|---|---|
| Isolation Forest | `[Production Workhorse]` | Scales well, no distance metric, robust to irrelevant features, handles mixed data after encoding; strong default for tabular anomaly triage |
| One-Class SVM | `[Specialized]` | Good for small/medium one-class boundaries; kernel/`nu`/`gamma` tuning and $O(n^2)$ cost limit scale |
| Local Outlier Factor (novelty) | `[Specialized]` | Excels when anomalies are locally defined (density-varying data); kNN query per point at inference |
| Elliptic Envelope | `[Specialized]` | Ideal when normal data are a single Gaussian cloud; fast, interpretable, but brittle to multi-modality |
| Apriori | `[Foundational]` | Pedagogically central; repeated scans and candidate explosion make it slower on larger baskets |
| FP-Growth | `[Production Workhorse]` | Scales better, no candidates, widely available; the default for basket/rule mining |

---

## 3. Trade-off comparison

| Algorithm | Status | Training speed | Inference latency | Scalability | Missing values | Interpretability | Key hyperparameters |
|---|---|---|---|---|---|---|---|
| Isolation Forest | [Production Workhorse] | Fast; $O(T\, n \log m)$ | Very low (tree path length) | Excellent; subsampling and parallel trees | No (sklearn) — impute first | Moderate (path length, SHAP/feature contribution) | `n_estimators`, `max_samples`, `contamination`, `max_features` |
| One-Class SVM | [Specialized] | Moderate–high; $O(n^2)$–$O(n^3)$ | Moderate (kernel sum over support vectors) | Small/medium $n$ | No — impute first | Low–moderate | `kernel`, `nu`, `gamma` |
| Local Outlier Factor (novelty) | [Specialized] | Fast; KD-tree / ball-tree neighbour search | Moderate; k-NN query per point | Medium $n$; high-dimensional distances degrade | No — impute first | Moderate (local density ratio) | `n_neighbors`, `contamination`, `metric`, `novelty` |
| Elliptic Envelope | [Specialized] | Moderate (robust covariance MCD) | Very low (Mahalanobis distance) | Low–medium; assumes elliptical unimodal inliers | No — impute first | High (covariance + Mahalanobis distance) | `contamination`, `support_fraction`, `random_state` |
| Apriori | [Foundational] | Slow on dense/long baskets; repeated candidate generation | Not applicable (offline mining) | Limited; candidate explosion | Not applicable | Very high (support, confidence, lift) | `min_support`, `min_confidence`, `max_len` |
| FP-Growth | [Production Workhorse] | Fast; compressed FP-tree, no candidate generation | Not applicable (offline mining) | Good for sparse transaction data | Not applicable | Very high (support, confidence, lift) | `min_support`, `min_confidence`, `max_len` |

---

## 4. Benchmark design

### Anomaly detection (supervised evaluation of unsupervised models)

- **Dataset:** Synthetic Transaction Anomalies — 2,000 rows × 5 features (`amount_zscore`, `velocity_24h`, `distance_from_home`, `device_risk_score`, `failed_logins`), 5% planted anomalies generated on high-velocity, high-distance, high-risk-device and high-zscore combinations.
- **Split:** 75/25 stratified (`RANDOM_STATE = 42`), 1,500 train / 500 test.
- **Preprocessing:** median impute + `StandardScaler` fitted on the training split inside each `Pipeline`.
- **Training regime:** fully unsupervised — models see only $X_{\text{train}}$ (no labels); the planted labels are used only for test-set evaluation. `contamination=0.05` (IF, LOF, Elliptic Envelope) and `nu=0.05` (One-Class SVM) match the known anomaly rate; in practice this is set from domain expectations or score quantiles.
- **Scores:** scikit-learn's `decision_function` is positive for inliers, so the pipeline negates it: `score = -decision_function(X)`; higher = more anomalous. Predicted anomalies are `score >= 0`.
- **Metrics:** ROC-AUC, PR-AUC, accuracy, precision, recall, F1, specificity, fit/predict times (plus PR curve sanity check). PR-AUC matters more at low contamination rates.

### Association rules

- **Dataset:** Synthetic Market Basket — 600 transactions over 18 grocery items with planted dependencies (e.g., bread → milk, pasta → sauce, chips → salsa, burgers → buns, coffee → filters) plus random noise.
- **Parameters:** `min_support=0.03`, `min_confidence=0.5`, `max_len=3`, rules filtered to `lift > 1.0`.
- **Outputs:** number of frequent itemsets, number of rules, mean confidence and lift per miner; top rules saved to CSV. **These metrics are not comparable to classifier metrics**; they occupy separate columns in the benchmark table.

---

## 5. Run it

```bash
python 08_anomaly_and_association/pipeline.py
```

Artifacts under `artifacts/08_anomaly_and_association/`:

```text
benchmark.csv
models.joblib                 # the four anomaly detectors
metadata.json                 # includes top_rules for both miners
predictions.csv               # y_true + per-model anomaly scores
rules_apriori.csv
rules_fpgrowth.csv
plots/roc_pr.png
plots/anomaly_scores.png      # score distribution for normal vs planted anomalies
plots/association_rules.png   # top rules by lift
```

Live prediction accepts the 5 anomaly features and returns an anomaly score and decision for Isolation Forest, One-Class SVM, LOF or Elliptic Envelope. Isolation Forest is the default because it is usually fastest and best-calibrated out of the box.

---

## 6. What to look for

- All four detectors should achieve high ROC-AUC (>0.9) because the planted anomalies are strongly separated in feature space; the ranking among them is less important than understanding the assumptions. LOF and Elliptic Envelope can be sensitive to the exact contamination fraction and the non-Gaussian shape of the normal cloud.
- **Threshold selection is the real production decision:** `contamination`/`nu` fix the alert volume. Rank scores and choose a threshold from the expected cost of investigation vs missed anomalies; monitor alert rates and drift.
- **Feature scaling** is essential for One-Class SVM, LOF and Elliptic Envelope; Isolation Forest is invariant to monotone feature scaling.
- **Apriori vs FP-Growth:** both find the same planted rules. FP-Growth is faster and scales better; use Apriori for teaching or very small catalogs. Watch `min_support` — lowering it causes a combinatorial explosion in both item count and rule count.
- Rules with high lift but low support can be spurious; require a minimum support and validate on a hold-out time window before acting on them.

---

## 7. Notebook

`notebook.ipynb` covers EDA of the anomaly-generating process and score distributions, the unsupervised-training protocol, the four-detector comparison (ROC/PR + score histograms), the association-rule tables for Apriori vs FP-Growth, a lift–support scatter of the top rules, and a discussion of threshold and contamination choices.
