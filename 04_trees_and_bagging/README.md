# 04 · Decision Trees & Bagging Ensembles

> **Production status tags:** `[Production Workhorse]` Bagging Classifier, Random Forest, Extra Trees · `[Specialized]` Pasting Classifier, Random Patches (Bagging), Random Subspaces (Bagging) · `[Foundational]` Decision Tree (CART, Gini)

A single decision tree is the most interpretable non-linear model; an ensemble of trees is one of the strongest off-the-shelf tabular models. This module bridges the two: it benchmarks a CART tree split by **Gini impurity**, four **Bagging**-API variants (Bootstrap Aggregating, Pasting, Random Patches and Random Subspaces), and the specialised **Random Forest** and **Extra Trees** ensembles on the imbalanced synthetic credit-default dataset. The earlier duplicate entropy-tree entry was removed because it read the same CART family with only a `criterion` change; Gini is the cheaper default and entropy can be selected via `DecisionTreeClassifier(criterion="entropy")` when needed.

---

## 1. Mathematical intuition & objective functions

### 1.1 CART splitting criteria

A tree recursively partitions the feature space into axis-aligned leaves. At each node $m$ holding $n_m$ samples with class proportions $p_{mk}$, a candidate split $s = (j, t)$ ("feature $j \le t$?") divides the node into left and right children. CART greedily chooses the split that maximizes the **impurity decrease**:

$$
\Delta I(s) = I(m) - \frac{n_L}{n_m} I(L) - \frac{n_R}{n_m} I(R)
$$

with one of two impurity functions:

**Gini impurity**

$$
I_{\text{Gini}}(m) = 1 - \sum_{k=1}^{K} p_{mk}^2
$$

$I_{\text{Gini}} = 0$ for a pure node, $1 - 1/K$ for a uniform node. It is the expected error rate if a random sample is labelled according to the node distribution. Splitting maximizes the decrease in Gini (default in scikit-learn).

**Entropy / information gain**

$$
I_{\text{Entropy}}(m) = -\sum_{k=1}^{K} p_{mk}\log_2 p_{mk},
\qquad
\text{InformationGain}(s) = H(m) - \frac{n_L}{n_m}H(L) - \frac{n_R}{n_m}H(R)
$$

Entropy penalizes uncertainty logarithmically and is more sensitive to small probability changes in pure nodes; in practice Gini and entropy produce very similar trees, with entropy occasionally favouring more balanced splits. The benchmark fits `DecisionTreeClassifier(criterion="gini", max_depth=6, min_samples_leaf=25, class_weight="balanced")`. The same CART implementation also supports `criterion="entropy"`; it is a hyperparameter choice rather than a separate algorithm entry.

**Cost-complexity pruning** (optional, post-hoc): minimize $R_\alpha(T) = R(T) + \alpha|T|$, trading leaf purity against tree size. Without pruning, a fully grown tree can memorize the training set, yielding near-zero bias and huge variance — the motivation for bagging.

### 1.2 Bootstrap aggregation (bagging)

Given a base learner, bagging fits $B$ copies on bootstrap resamples and averages their predictions:

$$
\hat{f}_{\text{bag}}(x) = \frac{1}{B}\sum_{b=1}^{B} \hat{f}_b(x)
$$

If base predictions have variance $\sigma^2$ and pairwise correlation $\rho$, the variance of the average is

$$
\mathrm{Var}(\hat{f}_{\text{bag}}) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2
$$

The second term vanishes as $B$ grows, but the $\rho$ term does not: **decorrelating trees is as important as averaging many of them**.

### 1.2b Bagging variants: Pasting, Random Patches and Random Subspaces

The benchmark separates three classic ways to decorrelate base trees using `BaggingClassifier`:

| Variant | Rows per learner | Features per learner | `bootstrap` | `max_samples` | `max_features` | Notes |
|---|---|---|---|---|---|---|
| **Bagging** | bootstrap resample (duplicates allowed) | all | `True` | `1.0` | `1.0` | Classic Breiman bagging; OOB score available |
| **Pasting** | random subset without replacement | all | `False` | `0.8` | `1.0` | Avoids duplicate rows; no OOB estimate |
| **Random Patches** | bootstrap resample | random feature subset | `True` | `0.6` | `0.6` | Samples both rows and features per learner |
| **Random Subspaces** | all rows | random feature subset without replacement | `False` | `1.0` | `0.6` | Keeps rows fixed and decorrelates through features |

For each learner the base estimator is the same shallow pruned CART tree (`max_depth=8`, `min_samples_leaf=10`, `class_weight="balanced"`); only the sampling scheme changes. Random Patches is especially useful on wide datasets with many correlated features, while Random Subspaces isolates feature-group diversity. Bagging and Pasting reduce variance through row resampling; feature subsampling lowers the tree correlation $\rho$ in the variance formula above.

### 1.3 Random Forest

Random Forest averages deep, low-bias trees on bootstrap samples and, at each split, only considers a random subset of $m \le p$ features. Because split randomisation decorrelates trees, $\rho$ decreases, and variance drops substantially. The benchmark uses `n_estimators=300`, `max_features="sqrt"`, `min_samples_leaf=2`, `class_weight="balanced_subsample"`.

- No pruning is needed: averaging hundreds of deep trees removes the variance.
- Predictions: mean of per-tree class probabilities (`soft vote`), giving smooth scores and usable ROC-AUC.
- Out-of-bag (OOB) samples (~36.8% of rows per tree are never drawn) allow an honest internal error estimate without a separate validation split.
- Feature importance is available as mean impurity decrease (MDI), though permutation importance and SHAP are preferable when features hold unequal cardinality.

### 1.4 Extremely Randomized Trees (Extra Trees)

Extra Trees pushes randomisation further:
1. Use the **entire** training set (no bootstrap).
2. For each candidate split, pick a **random threshold** for each of the $m$ selected features.
3. Choose the best of those random thresholds to split the node.

This removes split-threshold optimization, making training faster and reducing variance further (often with a small increase in bias). The benchmark uses `n_estimators=300`, `max_features="sqrt"`, `min_samples_leaf=2`, `class_weight="balanced_subsample"`.

---

## 2. Production status rationale

| Algorithm | Status | Why |
|---|---|---|
| Decision Tree (CART, Gini) | `[Foundational]` | Transparent, human-readable risk rules; high variance alone, but the building block of every forest and booster |
| Bagging Classifier | `[Production Workhorse]` | Strong variance reduction with any base estimator, OOB validation, parallelisable; less specialised than Random Forest when the base learner is a tree |
| Pasting Classifier | `[Specialized]` | Useful when bootstrap duplicates are undesirable or data are many; loses OOB estimates and needs larger `n_estimators` for variance reduction |
| Random Patches (Bagging) | `[Specialized]` | Decorrelates learners on wide/noisy feature spaces by sampling rows and features; extra sampling hyperparameters need tuning |
| Random Subspaces (Bagging) | `[Specialized]` | Good when many correlated features dominate splits; needs enough trees to cover low-variance feature views |
| Random Forest | `[Production Workhorse]` | Strong low-tuning baseline, robust to outliers and scaling, handles mixed features and missing values (with imputation), parallel training |
| Extra Trees | `[Production Workhorse]` | Faster to train, lower variance on noisy data, often competitive with Random Forest |

---

## 3. Trade-off comparison

| Algorithm | Status | Training speed | Inference latency | Scalability | Missing values | Interpretability | Key hyperparameters |
|---|---|---|---|---|---|---|---|
| Decision Tree (CART, Gini) | [Foundational] | Very fast | Microseconds | High; needs sorting $O(n\log n)$ per feature | No (sklearn) — impute first | Very high (full rule path) | `criterion`, `max_depth`, `min_samples_leaf`, `ccp_alpha`, `class_weight` |
| Bagging Classifier | [Production Workhorse] | Fast (parallel across base learners) | Low–moderate (average over $B$) | High; $O(B \cdot \text{base cost})$ | No — impute first | Moderate (ensemble; OOB score) | `estimator`, `n_estimators`, `max_samples`, `max_features`, `bootstrap`, `oob_score` |
| Pasting Classifier | [Specialized] | Fast (parallel across base learners) | Low–moderate (average over $B$) | High; no bootstrap duplicates | No — impute first | Moderate | `estimator`, `n_estimators`, `max_samples`, `max_features`, `bootstrap=False` |
| Random Patches (Bagging) | [Specialized] | Fast; smaller row/feature samples | Low–moderate | High; extra decorrelation for wide data | No — impute first | Moderate | `max_samples`, `max_features`, `bootstrap`, `bootstrap_features`, `n_estimators` |
| Random Subspaces (Bagging) | [Specialized] | Fast; random feature subsets | Low–moderate | High; suited to many correlated features | No — impute first | Moderate | `max_features`, `bootstrap_features=False`, `bootstrap=False`, `n_estimators` |
| Random Forest | [Production Workhorse] | Fast (parallel across trees) | Low–moderate (sum over trees) | Excellent; $O(n\,m\,B\log n)$ | No (sklearn) — impute first | Moderate (MDI / permutation / SHAP) | `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`, `class_weight` |
| Extra Trees | [Production Workhorse] | Faster than RF (random thresholds) | Low–moderate | Excellent | No — impute first | Moderate (MDI / SHAP) | `n_estimators`, `max_features`, `min_samples_leaf`, `class_weight` |

---

## 4. Benchmark design

- **Dataset:** Synthetic Credit Default (6,000 × 12, ~8% defaults, numeric + categorical features, ~1.5% missing numeric values).
- **Split:** stratified 80/20 (`RANDOM_STATE = 42`).
- **Preprocessing:** median impute numeric, most-frequent impute + `OneHotEncoder(handle_unknown="ignore")` for categoricals, inside each `Pipeline`; trees are scale-invariant, so no scaling step.
- **Imbalance handling:** `class_weight="balanced"` for trees; `balanced_subsample` for forests.
- **Metrics:** accuracy, precision, recall, F1, specificity, ROC-AUC, PR-AUC, log-loss, Brier, fit/predict time.

| Algorithm | Key settings |
|---|---|
| Decision Tree (CART, Gini) | `criterion="gini"`, `max_depth=6`, `min_samples_leaf=25`, `class_weight="balanced"` |
| Bagging Classifier | 150 base trees (`max_depth=8`, `min_samples_leaf=10`, balanced), `max_samples=1.0`, `max_features=1.0`, `bootstrap=True`, `oob_score=True` |
| Pasting Classifier | 150 base trees, `max_samples=0.8`, `max_features=1.0`, `bootstrap=False` |
| Random Patches (Bagging) | 150 base trees, `max_samples=0.6`, `max_features=0.6`, `bootstrap=True`, `bootstrap_features=True` |
| Random Subspaces (Bagging) | 150 base trees, `max_samples=1.0`, `max_features=0.6`, `bootstrap=False`, `bootstrap_features=False` |
| Random Forest | 300 trees, `max_features="sqrt"`, `min_samples_leaf=5`, `class_weight="balanced_subsample"` |
| Extra Trees | 300 trees, `max_features="sqrt"`, `min_samples_leaf=5`, `class_weight="balanced"` |

---

## 5. Run it

```bash
python 04_trees_and_bagging/pipeline.py
```

Artifacts:

```text
artifacts/04_trees_and_bagging/
├── benchmark.csv
├── models.joblib
├── metadata.json
├── predictions.csv
├── feature_importance.csv     # Random Forest MDI importance
└── plots/
    ├── roc_pr.png
    ├── calibration.png
    ├── feature_importance.png
    └── confusion_random_forest.png
```

Live prediction defaults to **Random Forest** and accepts the 12 credit-applicant fields.

---

## 6. What to look for

- **Bias–variance in action:** the single tree is interpretable but noticeably worse in PR-AUC than the ensembles. Bagging, Pasting and their random-feature variants use shallower base trees and trade some variance reduction for decorrelation; Random Forest and Extra Trees remain the strongest general-purpose choices here (Random Forest ROC-AUC ≈ 0.797, Extra Trees ≈ 0.782), with single CART ≈ 0.735. The bagging variants land between, and their relative order depends on how much feature sampling/bootstrapping helps the correlated credit features.
- **Imbalance:** accuracy is misleading at 8% positives (predicting "no default" gives 92% accuracy). Focus on PR-AUC, recall and the confusion matrix.
- **Feature importance:** `loan_amount`, `credit_score`, `debt_to_income` and `utilization` dominate the Random Forest's MDI importance. MDI is biased toward high-cardinality/continuous features, so treat it as a screening tool.
- **Tuning knobs:** `max_depth` for single trees (`2–10`), `min_samples_leaf` and `max_features` for forests. Deeper trees trade bias for variance; forests mostly benefit from more trees and shallower leaves.

---

## 7. Notebook

`notebook.ipynb` walks through EDA (class balance, missingness, feature distributions), preprocessing inspection, the seven-model benchmark (single CART, Bagging, Pasting, Random Patches, Random Subspaces, Random Forest, Extra Trees), ROC/PR curves and reliability diagram, feature-importance analysis, confusion matrix and threshold trade-offs for Random Forest, and a depth/leaf sensitivity experiment for single trees.
