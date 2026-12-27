# 02 · Probabilistic & Margin-Based Classifiers

> **Production status tags:** `[Production Workhorse]` RBF SVM · `[Specialized]` Complement NB, Linear SVM, Polynomial SVM, Gaussian Process Classifier, LinearSVR, SVR (RBF) · `[Foundational]` Gaussian NB, Multinomial NB, Linear Discriminant Analysis, Quadratic Discriminant Analysis

This module contrasts fundamentally different ways to draw a decision boundary: **generative probabilistic** classifiers (Naive Bayes, LDA and QDA) that model class-conditional distributions and invert them with Bayes' rule, **discriminative margin-based** classifiers (SVMs) that directly learn a boundary with maximum geometric separation, and a **Bayesian non-parametric** Gaussian process classifier that places a prior over latent functions. The same margin principle is then applied to **support-vector regression**. The nine classifiers are benchmarked on the 569-row, 30-feature Breast Cancer Wisconsin dataset; LinearSVR and SVR (RBF) are benchmarked on a deterministic 4,000-row California Housing subsample.

> **Label convention:** the target follows scikit-learn — `1 = benign`, `0 = malignant`. ROC/PR/F1 treat *benign* as the positive class; read the confusion matrix for the clinical framing.

---

## 1. Mathematical intuition & objective functions

### 1.1 Naive Bayes — generative modelling

Bayes' rule gives the posterior class probability:

$$
P(y = k \mid x) = \frac{P(x \mid y = k)\,P(y = k)}{P(x)}
\propto P(y = k)\prod_{j=1}^{p} P(x_j \mid y = k)
$$

The denominator $P(x)$ does not depend on the class, so prediction is $\hat{y} = \arg\max_k P(y=k)\prod_j P(x_j \mid y=k)$. The product is computed in log space to avoid underflow. The "naive" conditional-independence assumption is almost never true (e.g., tumour radius and perimeter are strongly correlated), yet the classifier still works well because it only needs the *argmax* to be right, not the probabilities to be exact. In fact, correlated features double-count evidence, pushing posteriors toward 0 or 1 — which is why Naive Bayes probabilities look overconfident on the reliability diagram.

Each variant changes only the class-conditional likelihood $P(x_j \mid y=k)$:

| Variant | Likelihood assumption | Objective (maximized) |
|---|---|---|
| **Gaussian NB** | $x_j \mid y=k \sim \mathcal{N}(\mu_{jk}, \sigma_{jk}^2)$ | $\log P(y=k) - \tfrac{1}{2}\sum_j \left[\log(2\pi\sigma_{jk}^2) + \frac{(x_j-\mu_{jk})^2}{\sigma_{jk}^2}\right]$ |
| **Multinomial NB** | Feature counts $x_j \ge 0$, $\sum_j x_j = n$; $x \sim \text{Multinomial}(\theta_k)$ | $\log P(y=k) + \sum_j x_j \log \theta_{jk}$ with Laplace/Lidstone smoothing $\theta_{jk} = \frac{N_{jk}+\alpha}{N_k + \alpha p}$ |
| **Complement NB** | Same multinomial events, but weights estimated from the **complement** of each class | $\log P(y=k) - \sum_j x_j \log \frac{N_{\bar{k}j} + \alpha}{N_{\bar{k}} + \alpha p}$ |

- The Gaussian parameters are estimated in closed form (mean and variance per class per feature); no iterative optimization.
- Multinomial NB requires non-negative features, so the pipeline applies `MinMaxScaler` to $[0,1]$ (a common, slightly adapted use of the count likelihood for continuous non-negative measurements). Complement NB uses the same preprocessing; it was designed for imbalanced text data and corrects Multinomial NB's bias toward the majority class.
- Smoothing $\alpha = 1$ prevents zero counts from annihilating the whole product.

### 1.1b Linear and Quadratic Discriminant Analysis

LDA and QDA are Gaussian generative classifiers that model $x \mid y=k \sim \mathcal{N}(\mu_k, \Sigma_k)$ and classify by the log posterior:

$$
\log P(y=k \mid x) = \log \pi_k - \frac{1}{2}\log|\Sigma_k| - \frac{1}{2}(x-\mu_k)^\top \Sigma_k^{-1}(x-\mu_k) + \text{const}.
$$

- **LDA** assumes a shared covariance $\Sigma_k = \Sigma$ across classes. The quadratic terms cancel, leaving a linear discriminant $\delta_k(x) = x^\top \Sigma^{-1}\mu_k - \frac{1}{2}\mu_k^\top\Sigma^{-1}\mu_k + \log\pi_k$; parameters are closed-form class means and the pooled covariance. It is extremely fast and stable when classes are roughly Gaussian with equal covariance.
- **QDA** estimates a separate covariance per class, producing quadratic decision boundaries. It needs more samples per class (`reg_param=0.1` here stabilizes the rank-deficient Breast Cancer covariance on this split) and overfits when $p$ is large relative to $n$.

### 1.2 Support Vector Machines — maximum-margin classifiers

An SVM separates classes with the hyperplane $w^\top x + b = 0$ that maximizes the geometric margin $2/\lVert w \rVert_2$. With slack variables $\xi_i \ge 0$ for soft margins, the primal objective is

$$
\min_{w,\,b,\,\xi} \quad \frac{1}{2}\lVert w \rVert_2^2 + C\sum_{i=1}^{n}\xi_i
\qquad \text{s.t.}\quad y_i\left(w^\top \phi(x_i) + b\right) \ge 1 - \xi_i,\quad \xi_i \ge 0
$$

Equivalently, this is regularized hinge loss:

$$
\min_{w,b} \; \frac{1}{2}\lVert w\rVert_2^2 + C \sum_{i=1}^{n} \max\left(0,\; 1 - y_i\left(w^\top\phi(x_i)+b\right)\right)
$$

- $C$ trades off margin width against training errors. The dual problem depends on data only through inner products $\phi(x_i)^\top\phi(x_j) = K(x_i,x_j)$, which is where kernels enter.
- Only points with $\xi_i > 0$ or exactly on the margin ("support vectors") define the boundary, so prediction cost scales with the number of support vectors, not $n$.
- The three kernels benchmarked:

| Kernel | $K(x, x')$ | Induced geometry |
|---|---|---|
| **Linear** | $x^\top x'$ | Linear boundary in input space; high-dimensional sparse problems |
| **RBF (Gaussian)** | $\exp(-\gamma\lVert x - x'\rVert_2^2)$ | Infinite-dimensional; smooth local boundaries around support vectors |
| **Polynomial (degree 3)** | $(\gamma\, x^\top x' + c_0)^3$ | Explicit feature interactions up to degree 3; captures curvature but can overfit |

- `gamma="scale"` sets $\gamma = 1/(p \cdot \mathrm{Var}(X))$. Probabilities are obtained by **Platt scaling**: an internal 5-fold CV logistic regression is fitted to the SVM decision-function outputs (`probability=True`), which is why the pipeline is wrapped and produces calibrated-enough scores for ROC/PR/Brier.

### 1.2b Support Vector Regression (LinearSVR and SVR-RBF)

Support-vector regression uses the same maximum-margin idea with an **$\varepsilon$-insensitive tube**: predictions within $\varepsilon$ of the target incur no loss, while larger deviations are penalized linearly. The primal objective is

$$
\min_{w,b,\xi,\xi^*} \; \frac{1}{2}\lVert w\rVert_2^2 + C\sum_{i=1}^{n}\left(\xi_i + \xi_i^*\right)
\quad\text{s.t.}\quad
\begin{cases}
y_i - (w^\top\phi(x_i)+b) \le \varepsilon + \xi_i,\\
(w^\top\phi(x_i)+b) - y_i \le \varepsilon + \xi_i^*,\\
\xi_i,\xi_i^* \ge 0.
\end{cases}
$$

Equivalently, it minimizes the regularized $\varepsilon$-insensitive loss
$\frac{1}{2}\lVert w\rVert_2^2 + C\sum_i \max(0, |y_i - f(x_i)| - \varepsilon)$.
`LinearSVR` solves the linear-kernel version in the primal/dual with a fast coordinate-descent/SMO implementation (linear in $n$), making it suitable for large sparse data. `SVR(kernel="rbf")` uses the kernel trick with $K(x,x')=\exp(-\gamma\lVert x-x'\rVert^2)$; only support vectors outside the $\varepsilon$ tube define the model, but optimization scales as $O(n^2)$–$O(n^3)$ in the number of samples. The benchmark evaluates both on a deterministic 4,000-row California Housing subsample (`C=1.0`, `epsilon=0.2` for LinearSVR; `C=10.0`, `epsilon=0.1`, `gamma="scale"` for SVR-RBF) and reports RMSE, MAE, MAPE and $R^2$.

### 1.3 Gaussian Process Classifier — Bayesian kernel classification

A Gaussian process defines a prior over functions $f(x)$, here with an RBF covariance $k(x,x') = \sigma_f^2\exp(-\lVert x-x'\rVert^2 / (2\ell^2))$. The latent function is mapped to class probabilities through a sigmoid link:

$$
f \sim \mathcal{GP}(0, k), \qquad P(y=1 \mid x) = \sigma(f(x)) = \frac{1}{1+e^{-f(x)}}
$$

Classification likelihoods are not Gaussian, so the posterior is approximated with the **Laplace approximation**: find the posterior mode $\hat{f}$ by Newton's method, then approximate the posterior covariance from the Hessian of the negative log-likelihood at $\hat{f}$. Predictions integrate the sigmoid over this Gaussian posterior. Kernel hyperparameters are selected by maximizing the approximate marginal likelihood. The method is **non-parametric** — it remembers the training points — and yields principled uncertainty, but fitting scales as $O(n^3)$ and prediction evaluates the kernel against all training points. On this small, clean dataset it is a useful Bayesian reference point.

---

## 2. Production status rationale

| Algorithm | Status | Why |
|---|---|---|
| Gaussian NB | `[Foundational]` | Near-instant baseline with closed-form fitting; strong when features are roughly independent, poor probability calibration |
| Multinomial NB | `[Foundational]` | Classic text/spam baseline; adapted here via min–max scaling on continuous features |
| Complement NB | `[Specialized]` | Better than Multinomial NB on imbalanced data; still a bag-of-words-style model |
| Linear Discriminant Analysis | `[Foundational]` | Closed-form linear classifier with strong small-data behaviour and interpretable class means; equal-covariance assumption is restrictive |
| Quadratic Discriminant Analysis | `[Foundational]` | Captures class-specific covariance shapes; needs enough samples per class and regularization when features are collinear |
| Linear SVM | `[Specialized]` | Excels on high-dimensional sparse data (text, TF-IDF); does not output probabilities natively |
| RBF SVM | `[Production Workhorse]` | Excellent small/medium non-linear tabular classifier with few hyperparameters and strong margin generalization |
| Polynomial SVM | `[Specialized]` | Useful when interactions are believed to matter, but degree/C/gamma are finicky and it rarely beats RBF in practice |
| Gaussian Process Classifier | `[Specialized]` | Principled probabilistic predictions and length-scale learning on small/medium data; $O(n^3)$ fitting and kernel memory make it unsuitable for large $n$ without sparse/variational approximations |
| LinearSVR | `[Specialized]` | Fast linear $\varepsilon$-insensitive regression for large tabular/sparse data; needs scaled features and offers no probabilistic uncertainty |
| SVR (RBF) | `[Specialized]` | Non-linear kernel regression with strong small/medium-data accuracy and robust $\varepsilon$-tube loss; super-linear fit cost limits scale |

---

## 3. Trade-off comparison

| Algorithm | Status | Training speed | Inference latency | Scalability | Missing values | Interpretability | Key hyperparameters |
|---|---|---|---|---|---|---|---|
| Gaussian Naive Bayes | [Foundational] | Instant ($O(np)$ closed form) | Microseconds | Excellent; streaming-friendly | No — impute first | High (class means/variances, log-likelihood) | `var_smoothing` |
| Multinomial Naive Bayes | [Foundational] | Instant | Microseconds | Excellent | No — impute first | High (token/feature log-probabilities) | `alpha`, `fit_prior` |
| Complement Naive Bayes | [Specialized] | Instant | Microseconds | Excellent | No — impute first | High | `alpha`, `norm` |
| Linear Discriminant Analysis | [Foundational] | Instant (closed form) | Microseconds | Excellent; linear boundary | No — impute first | High (class means, pooled covariance, linear weights) | `solver`, `shrinkage`, `priors` |
| Quadratic Discriminant Analysis | [Foundational] | Very fast | Low (quadratic discriminant) | Moderate; needs samples to estimate per-class covariance | No — impute first | Moderate–high (class means and covariances) | `reg_param`, `store_covariance` |
| Linear SVM | [Specialized] | Fast (liblinear/saga; $O(n)$ with SGD) | Low–moderate (support-vector dot product) | High for sparse/high-dimensional | No — impute first | Moderate (linear weights; Platt scaling for probabilities) | `C`, `loss`, `dual` |
| RBF SVM | [Production Workhorse] | Moderate–high ($O(n^2)$–$O(n^3)$) | Moderate (kernel sum over support vectors) | Small/medium $n$; degrades beyond ~10⁵ rows | No — impute first | Low–moderate (kernel decision function) | `C`, `gamma`, `kernel` |
| Polynomial SVM | [Specialized] | Moderate–high | Moderate | Small/medium $n$ | No — impute first | Low–moderate | `degree`, `C`, `gamma`, `coef0` |
| Gaussian Process Classifier | [Specialized] | Slow ($O(n^3)$ Laplace/marginal-likelihood optimization) | Moderate (kernel sum over all training points) | Limited to small/medium $n$; sparse/variational GPs for larger data | No — impute first | Moderate (posterior uncertainty + learned kernel length-scales) | `kernel`, `optimizer`, `max_iter_predict` |
| LinearSVR | [Specialized] | Fast (linear-time liblinear/coordinate descent) | Microseconds (linear dot product) | Excellent for large $n$ and sparse features | No — impute first | High (linear weights and $\varepsilon$-tube) | `epsilon`, `C`, `loss`, `dual`, `max_iter` |
| SVR (RBF) | [Specialized] | Moderate–slow ($O(n^2)$–$O(n^3)$ kernel optimization) | Moderate (support-vector kernel sum) | Small/medium $n$ (limits around $10^4$ rows) | No — impute first | Low–moderate (kernel support vectors) | `kernel`, `C`, `epsilon`, `gamma` |

---

## 4. Benchmark design

- **Dataset:** Breast Cancer Wisconsin — 569 samples, 30 numeric features, binary target (benign 62.7% / malignant 37.3%).
- **Split:** stratified 80/20 (`RANDOM_STATE = 42`), 455 train / 114 test.
- **Preprocessing (inside each `Pipeline`):** median impute → `StandardScaler` for Gaussian NB, LDA, QDA, all SVMs and the Gaussian Process Classifier; median impute → `MinMaxScaler` for Multinomial and Complement NB (their likelihood requires non-negative inputs).
- **Metrics:** accuracy, precision, recall, F1, specificity, ROC-AUC, PR-AUC, log-loss, Brier score, fit time, predict time.

```python
Pipeline([
    ("prep", ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler",  StandardScaler())]), numeric_cols)
    ])),
    ("model", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True)),
])
```

---

## 5. Run it

```bash
python 02_probabilistic_and_margin/pipeline.py
```

Outputs under `artifacts/02_probabilistic_and_margin/`:

```text
benchmark.csv · models.joblib · metadata.json · predictions.csv · regression_predictions.csv
plots/roc_pr.png · plots/calibration.png · plots/confusion_rbf_svm.png · plots/svr_diagnostics.png
```

The live default is **RBF SVM**; all nine classifiers are served through the same 30-feature numeric input schema. **LinearSVR and SVR (RBF)** are benchmark-only because they use the eight-feature California Housing schema; calling `predict_live` for them raises an informative error.

---

## 6. What to look for in the benchmark

- **LDA / QDA:** on this clean Gaussian-like data both are strong fast baselines; QDA's class-specific covariance edges out LDA (ROC-AUC ≈ 0.997 vs 0.992) but is more variance-prone if classes are small or features are collinear.
- **Naive Bayes vs SVM:** on clean, low-noise, well-separated data like Breast Cancer, even Gaussian NB reaches ~0.98 ROC-AUC, while RBF/Linear SVM reach ~0.995+. The gap widens on correlated, noisy features.
- **Calibration:** Gaussian NB is typically overconfident; SVM probabilities come from internal Platt scaling. Use the reliability diagram and Brier score (or module 10) when probabilities drive decisions.
- **Kernel choice:** Linear and RBF SVMs are close here; Polynomial degree 3 is the slowest and most sensitive to scaling.
- **Gaussian process classifier:** it performs close to the SVMs (~0.99 ROC-AUC) and adds explicit Bayesian uncertainty, but its cubic fit time and full-training-set prediction cost make it a small-data specialist, not a large-scale production default.
- **SVM regression:** LinearSVR is very fast and captures linear structure in the housing features; SVR (RBF) lowers training error with a smooth non-linear surface but is slower and needs the $C$/`epsilon`/`gamma` balance tuned. Compare both to module 01's scaled linear baselines: the RBF kernel usually improves RMSE substantially on this bounded, non-linear target.
- **Speed:** Naive Bayes fits in milliseconds; RBF SVM fitting grows super-linearly with $n$ and stores support vectors for inference.

---

## 7. Notebook

`notebook.ipynb` covers EDA (feature correlations, class balance), the two preprocessing branches (standard vs min–max), the full eleven-row benchmark (nine classifiers + two SVM regressors), ROC/PR curves, reliability diagrams, SVR diagnostics on California Housing, and a confusion-matrix/error discussion for the default RBF SVM.
