# 01 · Linear & Generalized Linear Models

> **Production status tags:** `[Production Workhorse]` Ridge, ElasticNet, Logistic Regression · `[Specialized]` Lasso, Huber Regression, Poisson GLM, Tweedie GLM · `[Foundational]` OLS

Linear and generalized linear models remain the default first choice for tabular problems that need calibrated probabilities, auditable coefficients and microsecond inference. This module benchmarks eight variants across three datasets: California Housing (regression), synthetic credit default (binary classification) and synthetic insurance claims (count and severity).

---

## 1. Mathematical intuition & objective functions

### 1.1 Ordinary Least Squares (OLS)

OLS assumes a linear conditional mean and minimizes the residual sum of squares:

$$
\hat{\beta}_{\text{OLS}} = \arg\min_{\beta \in \mathbb{R}^p} \sum_{i=1}^{n} \left(y_i - \beta_0 - x_i^\top \beta\right)^2
= \arg\min_{\beta} \lVert y - X\beta \rVert_2^2
$$

The closed-form solution is $\hat{\beta} = (X^\top X)^{-1}X^\top y$ (computed via SVD/QR in scikit-learn). It is unbiased under the Gauss–Markov assumptions but has high variance when features are correlated or $p$ is large.

### 1.2 Ridge Regression (L2)

Ridge adds an L2 penalty that shrinks coefficients continuously and stabilizes the inverse when $X^\top X$ is ill-conditioned:

$$
\hat{\beta}_{\text{Ridge}} = \arg\min_{\beta} \frac{1}{2n}\lVert y - X\beta \rVert_2^2 + \alpha \lVert \beta \rVert_2^2
$$

- $\alpha \ge 0$ controls shrinkage; $\alpha \to 0$ recovers OLS, $\alpha \to \infty$ drives coefficients toward zero.
- Ridge keeps all features, making it ideal for correlated feature groups.

### 1.3 Lasso Regression (L1)

Lasso replaces the L2 penalty with an L1 penalty, producing sparse solutions:

$$
\hat{\beta}_{\text{Lasso}} = \arg\min_{\beta} \frac{1}{2n}\lVert y - X\beta \rVert_2^2 + \alpha \lVert \beta \rVert_1
$$

The non-differentiable L1 term yields exact zeros and performs embedded feature selection. It is solved by coordinate descent. With correlated features, Lasso may arbitrarily pick one and drop the others.

### 1.4 ElasticNet

ElasticNet mixes L1 and L2 penalties to retain sparsity while stabilizing grouped correlated features:

$$
\hat{\beta}_{\text{EN}} = \arg\min_{\beta} \frac{1}{2n}\lVert y - X\beta \rVert_2^2 + \alpha \rho \lVert \beta \rVert_1 + \frac{\alpha(1-\rho)}{2}\lVert \beta \rVert_2^2
$$

Here $\rho = \text{l1\_ratio} \in [0,1]$. The benchmark uses $\alpha = 0.01$, $\rho = 0.5$, after median imputation and standardization.

### 1.5 Huber Regression (robust regression)

Huber regression replaces squared error with the Huber loss, which is quadratic for small residuals and linear for large ones:

$$
\mathcal{L}_{\epsilon}(r) =
\begin{cases}
\frac{1}{2} r^2, & |r| \le \epsilon,\\
\epsilon\left(|r| - \frac{1}{2}\epsilon\right), & |r| > \epsilon,
\end{cases}
\qquad
\hat{\beta}_{\text{Huber}} = \arg\min_{\beta} \sum_{i=1}^{n}\mathcal{L}_{\epsilon}\left(y_i - x_i^\top\beta\right) + \frac{\alpha}{2}\lVert\beta\rVert_2^2
$$

- Residuals inside the $\epsilon$ band are treated like least squares; larger residuals contribute a bounded, linear influence instead of growing without limit.
- $\epsilon = 1.35$ retains roughly 95% of the efficiency of OLS under Gaussian noise while limiting the leverage of outliers and heavy tails.
- The objective is convex but not twice differentiable at $|r|=\epsilon$, so scikit-learn optimizes it with L-BFGS; standardize features and impute missing values first.
- Huber is not scale-invariant in the residual, so target outliers (for example the censored California Housing cap) still affect the intercept and slope; it is a robust *slope* estimator, not a fix for a misspecified target.

### 1.6 Logistic Regression

Despite its name, logistic regression is a linear classifier for the log-odds. It models

$$
P(y=1 \mid x) = \sigma(x^\top \beta) = \frac{1}{1 + e^{-x^\top \beta}}
$$

and minimizes the negative conditional log-likelihood with optional L2 regularization:

$$
\mathcal{L}(\beta) = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\right] + \frac{1}{2C}\lVert \beta \rVert_2^2
$$

- $C = 1/\lambda$ is the inverse regularization strength in scikit-learn.
- `class_weight="balanced"` reweights the loss inversely to class frequency, which improves recall on the ~8% default class.
- Coefficients are log-odds ratios: a one-unit increase in a standardized feature multiplies the odds by $e^{\beta_j}$.

### 1.7 Poisson GLM

For non-negative counts $y_i \in \{0,1,2,\ldots\}$, Poisson regression assumes $y_i \sim \text{Poisson}(\mu_i)$ with a log link:

$$
\log \mu_i = x_i^\top \beta, \qquad
\hat{\beta} = \arg\min_{\beta} \frac{1}{n}\sum_{i=1}^{n}\left(\mu_i - y_i x_i^\top \beta\right) + \frac{\alpha}{2}\lVert \beta \rVert_2^2
$$

The first term is the Poisson negative log-likelihood up to constants. The log link guarantees positive rates and coefficients exponentiate to incidence-rate ratios. In insurance, an exposure column (time at risk) belongs in the model (or as an offset) so $\mu_i$ is a rate per unit exposure.

### 1.8 Tweedie GLM

Tweedie distributions generalize Poisson (power $p=1$), Gamma ($p=2$) and compound Poisson–Gamma ($1<p<2$). They are the natural likelihood for zero-inflated, right-skewed, non-negative targets such as aggregate claim amounts:

$$
\mathcal{L}_p(\beta) = \sum_{i=1}^{n}\left[\frac{y_i^{2-p}}{2-p} - y_i\frac{\mu_i^{1-p}}{1-p} + \frac{\mu_i^{2-p}}{2-p}\right], \qquad \log \mu_i = x_i^\top \beta
$$

The benchmark uses `power=1.5` and `link="log"`, targeting claim amount. The expected value $\mu_i$ is the pure-premium-like prediction; the Tweedie deviance is minimized by IRLS/L-BFGS.

---

## 2. Production status rationale

| Algorithm | Status | Why |
|---|---|---|
| OLS | `[Foundational]` | Essential baseline and statistical inference tool; rarely the best predictive model when features are many/correlated |
| Ridge | `[Production Workhorse]` | Stable, fast, closed-form; excellent default for numeric tabular regression |
| Lasso | `[Specialized]` | Sparse models and feature selection; needs correlated-feature care and scaling |
| ElasticNet | `[Production Workhorse]` | Combines sparsity and grouping stability; robust general-purpose regularized linear model |
| Huber Regression | `[Specialized]` | Robust to outliers/heavy-tailed targets; still linear and interpretable, but needs scaled residuals and careful $\epsilon$ selection |
| Logistic Regression | `[Production Workhorse]` | Fast, calibrated-enough baseline with explainable log-odds; widely accepted in regulated domains |
| Poisson GLM | `[Specialized]` | Correct likelihood for counts/rates; requires non-negative integer target and exposure handling |
| Tweedie GLM | `[Specialized]` | Strong for zero-inflated positive severity/premium targets; needs careful power/link selection |

---

## 3. Trade-off comparison

| Algorithm | Status | Training speed | Inference latency | Scalability | Missing values | Interpretability | Key hyperparameters |
|---|---|---|---|---|---|---|---|
| OLS | [Foundational] | Very fast (SVD / QR) | Microseconds | High for n ≫ p; O(p²n) memory | No — impute first | Very high (coefficients, inference) | `fit_intercept` |
| Ridge | [Production Workhorse] | Very fast | Microseconds | High; stable with correlated features | No — impute first | Very high (L2-shrunk coefficients) | `alpha` |
| Lasso | [Specialized] | Fast (coordinate descent) | Microseconds, sparse dot product | High; ideal when p is large | No — impute first | Very high (sparse feature selection) | `alpha`, `max_iter`, `selection` |
| ElasticNet | [Production Workhorse] | Fast (coordinate descent) | Microseconds | High; handles grouped correlated features | No — impute first | High (sparse, grouped selection) | `alpha`, `l1_ratio` |
| Huber Regression | [Specialized] | Fast (L-BFGS on smooth robust loss) | Microseconds | High; linear in $n$, robust to heavy-tailed targets | No — impute first | High (linear coefficients with outlier down-weighting) | `epsilon`, `alpha`, `max_iter` |
| Logistic Regression | [Production Workhorse] | Fast (lbfgs / saga) | Microseconds | High; millions of rows with SGD/saga | No — impute first | High (log-odds coefficients) | `C`, `penalty`, `class_weight`, `solver` |
| Poisson GLM | [Specialized] | Fast (IRLS / lbfgs) | Microseconds | High | No — impute first | High (log-link rate ratios) | `alpha`, `max_iter` |
| Tweedie GLM | [Specialized] | Moderate (IRLS / lbfgs) | Microseconds | High | No — impute first | High (log-link expected loss) | `power`, `alpha`, `link` |

---

## 4. Benchmark design

| Task | Dataset | Algorithms | Primary metrics |
|---|---|---|---|
| Regression | California Housing (20,640 × 8, 80/20 split) | OLS, Ridge, Lasso, ElasticNet | RMSE, MAE, MAPE, R² |
| Robust regression | California Housing (20,640 × 8, 80/20 split) | Huber Regression (`epsilon=1.35`, `alpha=0.0001`) | RMSE, MAE, MAPE, R² |
| Imbalanced classification | Synthetic Credit Default (6,000 × 12, ~8% defaults, mixed types, missing values) | Logistic Regression (`class_weight="balanced"`) | ROC-AUC, PR-AUC, F1, accuracy, log-loss, Brier |
| Count regression | Synthetic Insurance Claims (5,000 × 7, exposure) | Poisson GLM | RMSE, MAE, MAPE, R² |
| Severity regression | Synthetic Insurance Claims (zero-inflated amount) | Tweedie GLM (`power=1.5`) | RMSE, MAE, MAPE, R² |

**Anti-leakage:** every model is a `Pipeline` whose first step is a `ColumnTransformer` with median/mode imputation, `StandardScaler` for numeric features and `OneHotEncoder(handle_unknown="ignore")` for categorical features. The preprocessor is fitted only on the training split.

**Why standardization matters:** the penalty terms in Ridge/Lasso/ElasticNet and the lbfgs optimizer in Logistic Regression are not scale-invariant. Without scaling, `loan_amount` (tens of thousands) would dominate `utilization` (0–1).

---

## 5. Run it

```bash
python 01_linear_and_glm_models/pipeline.py
```

The script prints one formatted table containing all eight rows (with `—` where metrics do not apply) and saves:

```text
artifacts/01_linear_and_glm_models/
├── benchmark.csv
├── models.joblib
├── metadata.json
├── predictions.csv
└── plots/
    ├── roc_pr.png
    ├── calibration.png
    └── ridge_diagnostics.png
```

Live prediction uses the **Logistic Regression** pipeline on credit-applicant fields. The app builds the form from the `input_schema` stored in `metadata.json`.

---

## 6. Notebook

`notebook.ipynb` walks through:

1. **EDA** — shapes, class balance, missingness, feature distributions and target relationships for housing, credit and insurance data.
2. **Preprocessing & feature engineering** — fitting the `ColumnTransformer`, inspecting transformed feature names/dimensions, and explaining why scaling preserves leakage safety.
3. **Side-by-side comparison** — calling `run_pipeline()` and plotting the benchmark table.
4. **Visualization & error analysis** — ROC/PR curves, reliability diagram, Ridge predicted-vs-actual and residual diagnostics, and the largest logistic-regression coefficients.

---

## 7. Practical notes

- Tune `alpha`/`C` with `GridSearchCV` or `LogisticRegressionCV` inside the training set; never tune on the test split.
- For count data with varying exposure, pass `sample_weight=exposure` to `PoissonRegressor` (or use a log-exposure offset) to model rates rather than raw counts.
- Logistic Regression probabilities on linearly separable or small data can be overconfident; use module 10's calibration tools when probabilities drive money or safety decisions.
- Huber regression is a strong choice when a small fraction of the training target is corrupted or extreme; inspect residual influence and report both RMSE and MAE because Huber optimizes neither directly.
- Tree models will capture non-linearities and interactions that these linear models miss; use module 01 as an interpretable baseline, not an article of faith.
