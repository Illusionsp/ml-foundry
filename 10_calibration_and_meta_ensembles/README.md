# 10 · Calibration, Meta-Ensembles & Conformal Prediction `[MODERN CORE]`

> **Production status tags:** `[Production Workhorse]` Stacking Classifier, Soft Voting Classifier, Platt Scaling · `[Specialized]` Hard Voting Classifier, Isotonic Calibration, Beta Calibration, Conformal Prediction, CQR

A model that ranks well is not automatically usable in production. Decision systems need **probabilities that mean what they say** (calibration) and **honest uncertainty** (conformal prediction). This module combines heterogeneous base learners into **Stacking** and **Voting** ensembles, compares **Platt (sigmoid)**, **Isotonic** and **Beta** probability calibration judged by **Brier score**, and builds **split-conformal prediction sets** for classification plus **split-conformal** and **CQR** intervals for regression with finite-sample coverage guarantees.

---

## 1. Mathematical intuition & objective functions

### 1.1 Stacking (Stacked Generalisation)

Stacking (Wolpert, 1992) learns how to combine base models. Let $h_1, \dots, h_L$ be heterogeneous base learners (here Logistic Regression, Random Forest, HistGradientBoosting). To avoid giving the meta-learner overconfident in-sample predictions, stacking uses **out-of-fold** predictions:

1. Split the training set into $K$ folds (here $K=5$).
2. For each fold $k$, train each base learner on the other $K-1$ folds and predict the held-out fold. This yields an $n \times L$ meta-feature matrix $Z$ of out-of-fold probabilities (for each class, `stack_method="predict_proba"`).
3. Fit the **meta-learner** $g$ on $(Z, y)$ — here a Logistic Regression with balanced class weights:

$$
\hat{p}_{\text{stack}}(x) = \sigma\!\left(w_0 + \sum_{l=1}^{L} w_l\, \mathrm{logit}\,\hat{p}_l(x)\right)
\quad\text{(or directly on probabilities via the meta-learner's linear model)}
$$

4. Refit each base learner on the full training set; at inference, its predictions feed the meta-learner. Cost: one meta-learner + all base learners; inference latency is the sum of base models plus a tiny linear model.

The meta-learner learns which base model to trust and how to correct systematic biases (e.g., correlated errors). Pass `passthrough=True` to also give the meta-learner raw features.

### 1.2 Voting (soft and hard)

Soft voting averages predicted class probabilities, $\hat{p}(x) = \frac{1}{L}\sum_l \hat{p}_l(x)$, then takes argmax; hard voting takes the majority vote of predicted labels, $\hat{y}(x) = \arg\max_k \sum_l \mathbf{1}[\hat{y}_l(x)=k]$. Soft voting uses confidence information and is usually stronger when base models are reasonably calibrated; hard voting only needs label outputs and is robust when some base learners lack probabilities, but it discards confidence and its Brier/log-loss columns are based on 0/1 decisions.


Voting fits base learners independently and combines them:

- **Hard voting:** majority vote of predicted labels, $\hat{y} = \arg\max_c \sum_l \mathbf{1}[\hat{y}_l = c]$.
- **Soft voting:** average predicted class probabilities, $\hat{p}(x) = \frac{1}{L}\sum_l \hat{p}_l(x)$ (optionally weighted), then take argmax.

The benchmark fits equal-weight soft and hard voting over the same three base learners (`n_jobs=-1`). Unlike stacking, there is no second-level training and no cross-fitting.

### 1.3 Probability calibration

A classifier is **calibrated** if, among all inputs where it predicts probability $p$, the true positive frequency is approximately $p$:

$$
P\!\left(Y = 1 \mid \hat{p}(X) = p\right) = p
$$

Boosted trees and SVMs are often miscalibrated (overconfident or underconfident), and class weighting deliberately distorts probability scale. Calibration learns a monotone mapping $g: [0,1] \to [0,1]$ such that $g(\hat{p})$ is calibrated. scikit-learn's `CalibratedClassifierCV` uses **cross-validated** calibration: it splits training data into $K=5$ folds, fits the base model on $K-1$ and the calibrator on the held-out fold, then averages the ensemble's calibrated predictions at inference (or refits the base model on all data when `ensemble=False`). Three methods:

**Platt scaling (sigmoid)** — parametric logistic map on the logit (or score) $s$:

$$
g_{\text{Platt}}(s) = \frac{1}{1 + \exp\left(-(a s + b)\right)}
$$

$a$ and $b$ are fit by maximum likelihood on the calibration scores. It has only two parameters, so it works with small calibration sets and cannot overfit much, but it assumes the distortion is sigmoid-shaped (e.g., underconfidence/overconfidence symmetric in log-odds) and cannot fix asymmetric distortions.

**Isotonic regression** — non-parametric monotone piecewise-constant mapping:

$$
\min_{g \text{ nondecreasing}} \sum_{i=1}^{n_{\text{cal}}}\left(y_i - g(\hat{p}_i)\right)^2
$$

solved exactly by the **Pool Adjacent Violators Algorithm (PAVA)**. It can represent any monotone distortion, but is flexible enough to overfit noise when the calibration set is small; the resulting step function is flat outside the calibration range ("out_of_bounds" handling needed in production). Rule of thumb: Platt for small calibration sets or sigmoid distortion, Isotonic for large calibration sets ($\ge$ a few thousand samples) and non-sigmoidal distortion.

**Evaluation — Brier score and log-loss:**

$$
\mathrm{Brier} = \frac{1}{n}\sum_{i=1}^{n}\left(\hat{p}_i - y_i\right)^2,
\qquad
\mathrm{LogLoss} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i\log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\right]
$$

Brier score is a proper scoring rule that decomposes into reliability, resolution and uncertainty; lower is better. Reliability diagrams (predicted vs observed frequency per bin) visualize calibration directly. **Important:** calibration must be evaluated on data not used to fit the calibrator — here the untouched test split.

**Beta calibration** learns a logistic map on two features of the base probability, $\mathrm{logit}(\hat{p}_{\text{cal}}) = a\log p + b(-\log(1-p)) + c$, fit on out-of-fold base predictions. Unlike Platt's single log-odds slope, its two shape parameters can correct asymmetric miscalibration (e.g., overconfident low scores and underconfident high scores) while staying low-variance on small calibration sets.

### 1.3b Conformal prediction and CQR

Conformal prediction turns any point predictor into a set/intervel predictor with a **distribution-free, finite-sample coverage guarantee**, under the sole assumption that calibration and test data are exchangeable (i.i.d. is sufficient).

**Classification (split conformal prediction sets):**
1. Split training data into a *proper* training set and a *calibration* set (here 80/20 of the training split).
2. Fit the base model on the proper set; choose any **nonconformity score** $s(x, y)$ — here the "one-minus-probability" score $s_i = 1 - \hat{p}_{y_i}(x_i)$ for the true label $y_i$.
3. Compute the calibration quantile:

$$
\hat{q} = \text{the } \left\lceil \frac{(n_{\text{cal}} + 1)(1 - \alpha)}{n_{\text{cal}}}\right\rceil\text{-th smallest value of } \{s_i\}
$$

(with $\hat{q} = 1$ if the index exceeds $n_{\text{cal}}$). The ceiling with the $+1$ correction is the **finite-sample** adjustment that makes the guarantee exact.
4. For a new $x$, include label $c$ in the prediction set if $s(x, c) \le \hat{q}$, i.e. $\hat{p}_c(x) \ge 1 - \hat{q}$:

$$
C(x) = \left\{c : 1 - \hat{p}_c(x) \le \hat{q}\right\}
$$

Then $P\left(Y_{\text{new}} \in C(X_{\text{new}})\right) \ge 1 - \alpha$, and with exchangeability the coverage is $\ge 1-\alpha$ in finite samples (and $\le 1-\alpha + \frac{1}{n_{\text{cal}}+1}$). The set can be empty, a singleton or contain both classes; set size adapts automatically — ambiguous patients get bigger sets, clear ones smaller.

**Regression (split conformal intervals):**
1. Split training data into proper/calibration sets.
2. Fit a regressor $\hat{f}$ (here HistGradientBoostingRegressor) on the proper set.
3. Nonconformity scores are absolute residuals on calibration data: $s_i = |y_i - \hat{f}(x_i)|$.
4. $\hat{q}$ is the same conformal quantile of $\{s_i\}$.
5. Prediction interval: $\left[\hat{f}(x) - \hat{q},\ \hat{f}(x) + \hat{q}\right]$, which has marginal coverage $\ge 1 - \alpha$ and constant width $2\hat{q}$.

Because the interval width is constant, this is *marginal* coverage — not conditional on $x$. Locally adaptive variants use normalized residuals $s_i = |y_i - \hat{f}(x_i)|/\hat{\sigma}(x_i)$ (e.g., conformalized quantile regression) to vary width with difficulty.

**CQR (Conformalized Quantile Regression)** replaces constant-width split conformal intervals. Fit lower and upper quantile regressors at levels $\alpha/2$ and $1-\alpha/2$ (here 5% and 95% HistGradientBoosting models), compute calibration nonconformity scores

$$
E_i = \max\left(\hat{q}_{\alpha/2}(x_i) - y_i,\; y_i - \hat{q}_{1-\alpha/2}(x_i)\right),
$$

take the finite-sample conformal quantile $\hat{q}$ of these scores, and output

$$
\left[\hat{q}_{\alpha/2}(x) - \hat{q},\; \hat{q}_{1-\alpha/2}(x) + \hat{q}\right].
$$

CQR keeps finite-sample marginal coverage while making widths feature-dependent (wider for hard/heteroscedastic regions).

---

## 2. Production status rationale

| Algorithm | Status | Why |
|---|---|---|
| Stacking Classifier | `[Production Workhorse]` | Best accuracy from heterogeneous tabular models when inference budget allows; meta-learner learns model weighting/calibration |
| Soft Voting | `[Production Workhorse]` | Simple, robust, independent base training; good when base learners are diverse and reasonably calibrated |
| Hard Voting | `[Specialized]` | Majority label vote when base learners are accurate but probabilities are unavailable/unreliable; discards confidence and does not rank |
| Platt Scaling | `[Production Workhorse]` | Low-variance two-parameter calibration, works with small calibration sets; ideal when scores are already rank-good |
| Isotonic Calibration | `[Specialized]` | Flexible non-parametric calibration for large calibration sets and non-sigmoid distortion; can overfit small sets |
| Beta Calibration | `[Specialized]` | Two-feature logistic calibration handles asymmetric miscalibration with a low-variance parametric map |
| Conformal Prediction | `[Specialized]` | Distribution-free finite-sample coverage for high-stakes uncertainty reporting; requires exchangeability and held-out calibration data |
| CQR | `[Specialized]` | Adaptive-width regression intervals with distribution-free coverage; needs quantile surrogate models and exchangeable calibration data |

---

## 3. Trade-off comparison

| Algorithm | Status | Training speed | Inference latency | Scalability | Missing values | Interpretability | Key hyperparameters |
|---|---|---|---|---|---|---|---|
| Stacking Classifier | [Production Workhorse] | Slow; K-fold out-of-fold predictions × base learners | Moderate; all base learners + meta-learner | Good with parallel base learners; memory $K \times n$ | Inherits base pipelines (imputed here) | Moderate (meta weights + base explanations) | `estimators`, `final_estimator`, `cv`, `stack_method`, `passthrough` |
| Soft Voting | [Production Workhorse] | Fast; base learners fit independently | Moderate; all base learners | High; embarrassingly parallel | Inherits base pipelines (imputed here) | Moderate | `estimators`, `weights` |
| Hard Voting | [Specialized] | Fast; base learners fit independently | Moderate; all base learners | High; embarrassingly parallel | Inherits base pipelines (imputed here) | Moderate | `estimators`, `weights` |
| Platt Scaling (sigmoid) | [Production Workhorse] | Fast; 1-D logistic fit on scores | Negligible | Excellent | Inherits base model | High (monotone two-parameter map) | base estimator, `cv`, `method="sigmoid"` |
| Isotonic Calibration | [Specialized] | Fast (PAVA), but needs enough calibration data | Negligible (piecewise-constant lookup) | High | Inherits base model | Moderate–high (monotone step function) | base estimator, `cv`, `method="isotonic"`, `out_of_bounds` |
| Beta Calibration | [Specialized] | Moderate; out-of-fold base predictions + 2-feature logistic fit | Negligible | High | Inherits base model | High (log-probability and log-complement map) | base estimator, `cv` |
| Conformal Prediction | [Specialized] | Fast; one extra calibration pass | Negligible on top of point predictor | Excellent; wraps any point model | Inherits base model | High (explicit coverage guarantee and set/interval size) | `alpha`, calibration size, nonconformity score, base model |
| CQR | [Specialized] | Moderate; fits two quantile regressors | Low; two quantile predictions + offset | Excellent; adaptive-width intervals | Inherits base quantile model | High (coverage + feature-dependent width) | `alpha`, quantile levels, base quantile model |

---

## 4. Benchmark design

Two datasets and three task families:

### A. Credit classification (Stacking, Voting, Platt, Isotonic, Conformal sets)

- **Dataset:** Synthetic Credit Default — 6,000 × 12 mixed features, ~8% default, ~1.5% missing numerics.
- **Split:** stratified 80/20 train/test (`RANDOM_STATE = 42`), 4,800 train / 1,200 test. A further 20% of the training split (960 rows) is held out as the conformal calibration set.
- **Base learners:** Logistic Regression (balanced), Random Forest (250 trees, `min_samples_leaf=5`, balanced subsample), HistGradientBoosting (250 iterations, lr 0.05, balanced).
- **Stacking:** 5-fold out-of-fold base probabilities → Logistic Regression meta-learner (balanced).
- **Voting:** equal-weight soft voting and hard majority voting over the three base learners.
- **Platt / Isotonic:** `CalibratedClassifierCV(HistGradientBoostingClassifier, method="sigmoid"|"isotonic", cv=5)`.
- **Beta calibration:** `BetaCalibratedClassifier` wraps HistGradientBoosting, fitting a logistic calibrator on out-of-fold `log(p)` and `-log(1-p)` features with 5-fold CV.
- **Conformal classification:** HistGradientBoosting on the proper split; nonconformity $1-\hat{p}_{y}$; conformal quantile at $\alpha=0.10$:
  $\hat{q} = \lceil (n_{\text{cal}}+1) \cdot 0.9\rceil / n_{\text{cal}}$ quantile of calibration scores. Prediction set at inference: include default if $\hat{p}_{\text{default}} \ge 1-\hat{q}$, include no-default if $1-\hat{p}_{\text{default}} \ge 1-\hat{q}$.
- **Metrics:** accuracy, precision, recall, F1, specificity, ROC-AUC, PR-AUC, **Brier score**, **log-loss**, classification **coverage** (fraction of test points whose set contains the true label), average set size.

### B. Housing regression (Conformal intervals)

- **Dataset:** California Housing — 20,640 × 8 features, target median house value (in $100k).
- **Split:** 80/20 train/test; 20% of the training split is used for conformal calibration.
- **Model:** HistGradientBoostingRegressor (`max_iter=250`, lr 0.05, `max_leaf_nodes=31`, `l2_regularization=1.0`).
- **Conformal interval:** $\hat{f}(x) \pm \hat{q}$ where $\hat{q}$ is the conformal quantile of calibration absolute residuals at $\alpha = 0.10$.
- **CQR:** 5% and 95% quantile HistGradientBoosting models fit on the proper split; calibration scores $E_i=\max(\hat{l}_i-y_i, y_i-\hat{u}_i)$; conformal quantile added/subtracted to the quantile bounds.
- **Metrics:** RMSE, MAE, MAPE, sMAPE, R², empirical **coverage**, average interval width.

---

## 5. Expected findings

- **Stacking vs Voting:** Stacking should have higher PR-AUC/recall than plain voting on this imbalanced task; the meta-learner learns to downweight the weakest base learner for the minority class. Fit time is much longer (5 folds × 3 base learners).
- **Platt vs Isotonic calibration:** Both calibrated models should have noticeably lower Brier scores than an uncalibrated, class-weighted HistGradientBoosting. Isotonic will typically achieve the lowest Brier/log-loss in terms of raw fit but can show more variance on small bins; Platt's smooth sigmoid is more stable with limited calibration data. Crucially, **calibration does not change ROC-AUC** (it is rank-invariant) — it changes the probability scale and the accuracy/recall at a fixed 0.5 threshold.
- **Beta vs Platt/Isotonic:** Beta's two-feature map adds asymmetric flexibility while remaining parametric; compare Brier and reliability tails, especially near 0 and 1.
- **CQR vs split conformal:** both target 90% coverage; CQR usually yields similar or narrower average width when difficulty varies with features, at the cost of fitting two quantile models and occasional quantile crossing on small data.
- **Conformal coverage:** with $\alpha = 0.10$, the empirical test coverage of the classification sets should be near 0.90 (finite-sample fluctuations of a few points are expected on 1,200 test rows). Average set size tells you how much uncertainty there is — sets of size 2 or 1, occasionally 0. For regression intervals, empirical coverage on California Housing should be close to 90% with width ≈ $2\hat{q}$ (roughly $\\\$100k$ units); heavy-tailed coastal/price-capped houses may cause undercoverage if the calibration split is not representative.
- **Empty sets:** an empty conformal set ($\emptyset$) is valid — it signals the model is "not confident enough about any class at this α"; flag those cases for human review rather than forcing a label.

---

## 6. Run it

```bash
python 10_calibration_and_meta_ensembles/pipeline.py
```

Artifacts under `artifacts/10_calibration_and_meta_ensembles/`:

```text
benchmark.csv
models.joblib                 # Stacking, Soft/Hard Voting, Platt, Isotonic, Beta bundles + conformal/CQR bundles
metadata.json                 # calibration_comparison and conformal summaries
predictions.csv               # y_true + probabilities per model + conformal probabilities
conformal_results.csv         # per-sample conformal set size, true label, p_default
plots/roc_pr.png
plots/calibration.png         # reliability diagram + prediction histograms
plots/confusion_stacking.png
plots/conformal_sets.png      # distribution of prediction-set sizes
plots/conformal_regression.png# 200 test samples with 90% conformal intervals
plots/cqr_regression.png      # 200 test samples with 90% adaptive CQR intervals
```

Live prediction returns the point probability for the selected model and, alongside it, the **conformal prediction set** (labels, set size, α, $\hat{q}$) from the dedicated split-conformal classifier.

---

## 7. Practical notes

- **When to calibrate:** whenever predicted probabilities feed a decision threshold, expected-value calculation, pricing, or regulated risk score. Calibrate on a held-out set that matches the deployment population; re-calibrate when the base rate shifts.
- **Choosing the calibration set size:** Platt needs a few hundred positives; isotonic benefits from thousands of samples and enough positives across the whole score range. Use reliability diagrams with confidence bands to compare.
- **Class weighting versus calibration:** balanced class weights improve PR-AUC/recall on rare events but distort probabilities toward the minority class. You can either calibrate the weighted model or set the decision threshold on unweighted calibrated probabilities; the latter often performs better for cost-sensitive decisions.
- **Conformal assumptions:** the coverage guarantee relies on **exchangeability** between calibration and test data. Time series, distribution shift, or grouped data (same patient/customer in both) break it. Use weighted conformal prediction for covariate shift or block/group-aware splits for dependent data.
- **Conformal regression adaptivity:** constant-width intervals are marginal; for heteroscedastic targets use normalized residuals (e.g., scale by predicted std) or conformalized quantile regression to get shorter intervals where the model is confident.
- **Set-valued decisions:** prediction sets can abstain (empty) or defer (size 2); design your review workflow for these outcomes rather than forcing a top-1 label.

---

## 8. Notebook

`notebook.ipynb` covers EDA on the credit dataset, the training/calibration/test split logic, the Stacking/Soft and Hard Voting benchmark, the calibration comparison with reliability diagrams and Brier/log-loss table, conformal set-size distribution and empirical coverage verification, and the California Housing conformal interval visualization.
