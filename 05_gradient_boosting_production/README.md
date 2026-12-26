# 05 · Production Gradient Boosting & SHAP Explainability `[MODERN CORE]`

> **Production status tags:** `[Production Workhorse]` HistGradientBoosting, XGBoost, LightGBM, CatBoost · `[Specialized]` SHAP / TreeSHAP · `[Foundational]` AdaBoost, GradientBoosting

Gradient boosted decision trees are the default winning family on structured/tabular data. This module benchmarks the four production boosters — scikit-learn's **HistGradientBoosting**, **XGBoost**, **LightGBM** and **CatBoost** — alongside scikit-learn's classic **GradientBoosting** and **AdaBoost** on an imbalanced card-fraud dataset (~2.4% fraud), then explains the strongest model globally and locally with **TreeSHAP**.

---

## 1. Mathematical intuition & objective functions

### 1.1 Gradient boosting — functional gradient descent

Boosting builds an additive model of $M$ weak learners (usually shallow trees):

$$
F_M(x) = F_0(x) + \sum_{m=1}^{M} \nu\, h_m(x)
$$

where $\nu$ is the learning rate (shrinkage). Starting from a constant $F_0$, each stage fits a new tree $h_m$ to the pseudo-residuals — the negative gradient of the training loss with respect to the current prediction:

$$
r_{im} = -\left[\frac{\partial \mathcal{L}(y_i, F(x_i))}{\partial F(x_i)}\right]_{F = F_{m-1}}
$$

and updates $F_m = F_{m-1} + \nu h_m$. For **binary log-loss**, this yields the familiar algorithm:

$$
\mathcal{L} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log p_i + (1-y_i)\log(1-p_i)\right], \quad p_i = \sigma(F(x_i)), \quad r_{im} = y_i - p_i
$$

Each tree is fit by minimizing a second-order (Newton) approximation of the loss using leaf values:

$$
w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}, \qquad g_i = \frac{\partial \mathcal{L}}{\partial F}, \quad h_i = \frac{\partial^2 \mathcal{L}}{\partial F^2}
$$

with leaf weights shrunk by $\lambda$ (L2 regularization). XGBoost, LightGBM and HistGradientBoosting differ mainly in *how* they find splits and grow trees; CatBoost adds ordered boosting and native categorical handling.

| Algorithm | What makes it distinct | Key regularization |
|---|---|---|
| **AdaBoost** | Reweights misclassified samples after each stump; final prediction is a weighted vote of weak learners. Minimizes **exponential loss** $\sum_i \exp(-y_i F(x_i))$ (with $y_i \in \{-1,+1\}$). | Number of estimators, learning rate, weak-learner depth |
| **GradientBoosting** | Classic scikit-learn stagewise gradient boosting with exact split search and shrinkage; the reference implementation for understanding boosting before histogram/GPU optimizations. | `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `max_features` |
| **HistGradientBoosting** | Histogram-based split finding (discretizes features into ≤255 bins) with native NaN handling and Leaf-wise growth; scikit-learn implementation, single dependency | `max_leaf_nodes`, `l2_regularization`, `min_samples_leaf`, `max_iter` |
| **XGBoost** | Second-order Taylor approximation, regularized objective $\sum_i \ell(y_i,\hat{y}_i) + \sum_m \Omega(h_m)$ with $\Omega(h) = \gamma T + \tfrac{1}{2}\lambda\lVert w\rVert^2 + \alpha\lVert w\rVert_1$; `hist` tree method; native missing values; dtype-aware | `max_depth`, `min_child_weight`, `reg_lambda`, `reg_alpha`, `subsample`, `colsample_bytree` |
| **LightGBM** | **Leaf-wise** (best-first) tree growth and histogram binning; Gradient-based One-Side Sampling (GOSS) and Exclusive Feature Bundling (EFB) for speed/memory; native categorical features | `num_leaves`, `min_child_samples`, `reg_lambda`, `colsample_bytree`, `subsample` |
| **CatBoost** | **Ordered boosting** reduces prediction shift from target leakage in standard gradient boosting; **ordered target statistics** encode categoricals without target leakage; symmetric (oblivious) trees by default | `depth`, `l2_leaf_reg`, `iterations`, `auto_class_weights` |

**Why class imbalance matters here:** with ~2.4% fraud, plain log-loss lets the model buy accuracy by predicting "not fraud". Each package uses its own corrective mechanism:

- AdaBoost: `class_weight="balanced"` on the base tree; HistGradientBoosting: `class_weight="balanced"` (sklearn).
- GradientBoosting: scikit-learn's classic estimator has no `class_weight` parameter, so it is benchmarked as an **unweighted** baseline (its threshold-0.5 recall is naturally lower).
- XGBoost: `scale_pos_weight = n_negative / n_positive` scales positive gradients; this effectively turns the objective into a cost-sensitive log-loss.
- LightGBM: `class_weight="balanced"`.
- CatBoost: `auto_class_weights="Balanced"`.

This makes the benchmark a fair fight, but it also means **raw probabilities are not calibrated** to the 2.4% base rate — module 10's Platt/Isotonic calibration addresses that downstream.

### 1.2 SHAP and TreeSHAP

SHAP (SHapley Additive exPlanations) attributes a prediction to features using Shapley values from cooperative game theory. For model $f$ and feature coalition $S \subseteq \{1,\dots,p\}$:

$$
\phi_j(x) = \sum_{S \subseteq \{1,\dots,p\}\setminus\{j\}} \frac{|S|!\,(p-|S|-1)!}{p!}\left[v(S \cup \{j\}) - v(S)\right],
\qquad
f(x) = \phi_0 + \sum_{j=1}^{p}\phi_j(x)
$$

where $v(S)$ is the expected model output with only the features in $S$ observed. Shapley values are the **unique** attribution satisfying efficiency (additivity to the prediction gap), symmetry, dummy and linearity axioms.

Computing them exactly is exponential, but **TreeSHAP** computes exact tree-ensemble Shapley values in polynomial time by exploiting the tree structure (Lundberg et al., 2018/2020). For each instance, the sum of SHAP values equals the log-odds prediction minus the base rate — an additive, locally faithful explanation.

The benchmark computes TreeSHAP on up to 400 test observations using the best PR-AUC model, and reports:
- **Global importance:** mean $\lvert\phi_j\rvert$ per feature (`shap_importance.csv`, `plots/shap_importance.png`).
- **Local structure:** beeswarm summary of $\phi_j$ coloured by feature value (`plots/shap_summary.png`), revealing *direction* (e.g., high `ratio_to_median` pushes toward fraud).

---

## 2. Production status rationale

| Algorithm | Status | Why |
|---|---|---|
| AdaBoost | `[Foundational]` | Historically pivotal; sensitive to noisy labels and outliers because misclassified points get exponentially increasing weight. Good for clean binary problems and teaching ensembling |
| GradientBoosting | `[Foundational]` | The classic textbook gradient-boosting implementation with exact splits; slower and less feature-rich than HistGBM/packages, but transparent, dependency-light and an essential reference baseline |
| HistGradientBoosting | `[Production Workhorse]` | Native scikit-learn, no extra dependency, native NaN, fast histogram splits; excellent when a single library/toolchain is valued |
| XGBoost | `[Production Workhorse]` | Battle-tested, strong regularization, mature serving ecosystem (GPU, distributed, DMatrix, ONNX), TreeSHAP-friendly |
| LightGBM | `[Production Workhorse]` | Fastest training/memory profile on wide/large data via leaf-wise growth and EFB; great for low-latency serving and forecasting |
| CatBoost | `[Production Workhorse]` | Best-in-class when many categorical features exist (native ordered target statistics); strong out-of-the-box performance with minimal tuning and good probability quality |
| SHAP / TreeSHAP | `[Specialized]` | Model-agnostic explainability, exact and fast for trees; adds computational overhead and requires careful interpretation (correlated features, base-rate choice) |

---

## 3. Trade-off comparison

| Algorithm | Status | Training speed | Inference latency | Scalability | Missing values | Interpretability | Key hyperparameters |
|---|---|---|---|---|---|---|---|
| AdaBoost | [Foundational] | Fast for shallow stumps; sequential | Low–moderate (sum of weak learners) | Moderate; sensitive to label noise/outliers | No (sklearn) — impute first | Moderate (stump ensemble, feature importance) | `n_estimators`, `learning_rate`, estimator depth |
| GradientBoosting | [Foundational] | Moderate; exact splits, sequential stagewise fitting | Low | Moderate; fine for small/medium datasets, prefer HistGBM for large $n$ | No (sklearn) — impute first | Moderate–high (TreeSHAP, staged feature importance) | `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `max_features` |
| HistGradientBoosting | [Production Workhorse] | Very fast (histogram bins, native NaN) | Low | Excellent on CPU; millions of rows | Native support in scikit-learn (shared pipeline still imputes for comparability) | Moderate (TreeSHAP, permutation importance) | `max_iter`, `learning_rate`, `max_leaf_nodes`, `l2_regularization` |
| XGBoost | [Production Workhorse] | Fast (`hist` tree method, multi-threaded) | Very low | Excellent; GPU, distributed, out-of-core | Native (default direction) | Moderate–high (TreeSHAP first-class) | `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `scale_pos_weight` |
| LightGBM | [Production Workhorse] | Extremely fast (leaf-wise, histogram) | Very low | Excellent; large data, GPU, distributed | Native | Moderate–high (TreeSHAP, split gain) | `n_estimators`, `num_leaves`, `learning_rate`, `min_child_samples`, `class_weight` |
| CatBoost | [Production Workhorse] | Fast CPU/GPU; ordered boosting adds overhead | Low | High; strongest with categoricals | Native | Moderate–high (TreeSHAP, feature importance) | `iterations`, `depth`, `learning_rate`, `l2_leaf_reg`, `auto_class_weights` |
| SHAP (TreeSHAP) | [Specialized] | Not applicable (post-hoc) | Explanation cost per sample; background sampling for large data | Good for tree ensembles; kernel/permutation SHAP is slower | Inherits model handling | Very high (additive local + global) | explainer type, background data, `max_display`, perturbation |

---

## 4. Benchmark design

- **Dataset:** Synthetic Card Fraud — 12,000 rows × 12 features, ~2.43% fraud. Features: transaction amount, hour, day of week, merchant category (8 levels), foreign transaction flag, distance from home, 24h velocity, card-present flag, CVV retries, account age, amount/personal-median ratio, device risk score. Missing values are injected into `distance_from_home` and `device_risk_score` (~2%) to reflect real transaction streams. The data-generating process concentrates fraud at night, online/crypto/gambling merchants, foreign or card-not-present transactions, high velocity and high amount ratios.
- **Split:** stratified 80/20 (9,600 train / 2,400 test), `RANDOM_STATE = 42`.
- **Preprocessing:** shared leakage-safe `ColumnTransformer` — median impute numeric, most-frequent impute + `OneHotEncoder(handle_unknown="ignore")` for categorical. No scaling (trees are invariant), but it also makes the preprocessing portable across packages.
- **Primary metric:** **PR-AUC** (average precision), because with 2.4% positives ROC-AUC is optimistic. ROC-AUC, recall, precision, F1, Brier, log-loss and fit/predict times are also reported.

| Algorithm | Settings |
|---|---|
| AdaBoost | `DecisionTreeClassifier(max_depth=2, class_weight="balanced")`, `n_estimators=200`, `learning_rate=0.5` |
| GradientBoosting | `n_estimators=200`, `learning_rate=0.05`, `max_depth=3`, `subsample=0.8` (unweighted baseline) |
| HistGradientBoosting | `max_iter=300`, `learning_rate=0.05`, `max_leaf_nodes=31`, `l2_regularization=1.0`, `class_weight="balanced"`, no early stopping |
| XGBoost | `n_estimators=300`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=2`, `reg_lambda=1`, `scale_pos_weight=n_neg/n_pos`, `tree_method="hist"` |
| LightGBM | `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=20`, `subsample=0.8` (`subsample_freq=1`), `colsample_bytree=0.8`, `class_weight="balanced"` |
| CatBoost | `iterations=300`, `depth=4`, `learning_rate=0.05`, `l2_leaf_reg=3.0`, `auto_class_weights="Balanced"`, silent, no disk writes |

**SHAP protocol:** the best PR-AUC model is explained with `shap.TreeExplainer` on a 400-row random sample of the test set (after preprocessing, with real feature names). Positive-class SHAP values are used; global importance is mean $\lvert\phi_j\rvert$ across samples.

---

## 5. Run it

```bash
python 05_gradient_boosting_production/pipeline.py
```

Artifacts under `artifacts/05_gradient_boosting_production/`:

```text
benchmark.csv
models.joblib
metadata.json
predictions.csv
shap_importance.csv
plots/roc_pr.png
plots/calibration.png
plots/confusion_default.png
plots/shap_summary.png
plots/shap_importance.png
```

Live prediction accepts the 12 transaction fields and can be run with any of the six fitted boosters. Expected top SHAP drivers: `ratio_to_median` and `transaction_amount` (amount anomalies), `hour` (late-night activity), `foreign_transaction`, `merchant_category` (crypto/gambling/online) and `device_risk_score`/`distance_from_home` (missing values are informative too).

---

## 6. Engineering notes

- **Trees and missing values:** XGBoost, LightGBM, CatBoost and HistGradientBoosting learn a default branch direction for missing values; the shared imputer means missingness itself is not used as a signal here. In a real fraud system, consider *adding missing-indicator features* or letting CatBoost/LightGBM handle NaNs natively.
- **Imbalance and thresholds:** PR-AUC measures ranking quality. For deployment, pick an operating threshold from the precision–recall curve using the expected cost of false positives vs false negatives (e.g., manual review cost vs fraud loss).
- **Calibration:** class weighting deliberately distorts probability scale. If scores feed a decision engine or cost model, recalibrate (module 10).
- **Speed vs accuracy:** CatBoost and XGBoost are typically strongest here; LightGBM and HistGradientBoosting are close and faster. Classic GradientBoosting is a useful unweighted reference but lacks the imbalance weighting and histogram speedups of the production boosters. Differences of 0.005 PR-AUC on 2,400 test rows with ~58 frauds are within noise — validate with repeated CV before declaring a winner.
- **Responsible explanations:** TreeSHAP explains the model, not causality. Correlated features (e.g., `transaction_amount` and `ratio_to_median`) share credit in ways that depend on tree structure. Pair SHAP with domain review and monitor feature drift in production.

---

## 7. Notebook

`notebook.ipynb` covers EDA on the fraud dataset (class imbalance, time-of-day and category fraud rates), preprocessing checks, the six-model benchmark, ROC/PR curves on the imbalanced test set, calibration curves, confusion matrix at threshold 0.5, the TreeSHAP global importance and beeswarm summary, and a threshold-sweep analysis showing the precision–recall trade-off.
