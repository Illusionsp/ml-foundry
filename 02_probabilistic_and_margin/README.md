# 02 · Probabilistic & Margin-Based Classifiers

> **Production status tags:** `[Production Workhorse]` RBF SVM · `[Specialized]` Complement NB, Linear SVM, Polynomial SVM, Gaussian Process Classifier · `[Foundational]` Gaussian NB, Multinomial NB

This module contrasts three fundamentally different ways to draw a decision boundary: **generative probabilistic** classifiers (Naive Bayes) that model $P(x \mid y)P(y)$ and invert it with Bayes' rule, **discriminative margin-based** classifiers (SVMs) that directly learn a boundary with maximum geometric separation, and a **Bayesian non-parametric** Gaussian process classifier that places a prior over latent functions. All are benchmarked on the 569-row, 30-feature Breast Cancer Wisconsin dataset.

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
| Linear SVM | `[Specialized]` | Excels on high-dimensional sparse data (text, TF-IDF); does not output probabilities natively |
| RBF SVM | `[Production Workhorse]` | Excellent small/medium non-linear tabular classifier with few hyperparameters and strong margin generalization |
| Polynomial SVM | `[Specialized]` | Useful when interactions are believed to matter, but degree/C/gamma are finicky and it rarely beats RBF in practice |
| Gaussian Process Classifier | `[Specialized]` | Principled probabilistic predictions and length-scale learning on small/medium data; $O(n^3)$ fitting and kernel memory make it unsuitable for large $n$ without sparse/variational approximations |

---

## 3. Trade-off comparison

| Algorithm | Status | Training speed | Inference latency | Scalability | Missing values | Interpretability | Key hyperparameters |
|---|---|---|---|---|---|---|---|
| Gaussian Naive Bayes | [Foundational] | Instant ($O(np)$ closed form) | Microseconds | Excellent; streaming-friendly | No — impute first | High (class means/variances, log-likelihood) | `var_smoothing` |
| Multinomial Naive Bayes | [Foundational] | Instant | Microseconds | Excellent | No — impute first | High (token/feature log-probabilities) | `alpha`, `fit_prior` |
| Complement Naive Bayes | [Specialized] | Instant | Microseconds | Excellent | No — impute first | High | `alpha`, `norm` |
| Linear SVM | [Specialized] | Fast (liblinear/saga; $O(n)$ with SGD) | Low–moderate (support-vector dot product) | High for sparse/high-dimensional | No — impute first | Moderate (linear weights; Platt scaling for probabilities) | `C`, `loss`, `dual` |
| RBF SVM | [Production Workhorse] | Moderate–high ($O(n^2)$–$O(n^3)$) | Moderate (kernel sum over support vectors) | Small/medium $n$; degrades beyond ~10⁵ rows | No — impute first | Low–moderate (kernel decision function) | `C`, `gamma`, `kernel` |
| Polynomial SVM | [Specialized] | Moderate–high | Moderate | Small/medium $n$ | No — impute first | Low–moderate | `degree`, `C`, `gamma`, `coef0` |
| Gaussian Process Classifier | [Specialized] | Slow ($O(n^3)$ Laplace/marginal-likelihood optimization) | Moderate (kernel sum over all training points) | Limited to small/medium $n$; sparse/variational GPs for larger data | No — impute first | Moderate (posterior uncertainty + learned kernel length-scales) | `kernel`, `optimizer`, `max_iter_predict` |

---

## 4. Benchmark design

- **Dataset:** Breast Cancer Wisconsin — 569 samples, 30 numeric features, binary target (benign 62.7% / malignant 37.3%).
- **Split:** stratified 80/20 (`RANDOM_STATE = 42`), 455 train / 114 test.
- **Preprocessing (inside each `Pipeline`):** median impute → `StandardScaler` for Gaussian NB, all SVMs and the Gaussian Process Classifier; median impute → `MinMaxScaler` for Multinomial and Complement NB (their likelihood requires non-negative inputs).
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
benchmark.csv · models.joblib · metadata.json · predictions.csv
plots/roc_pr.png · plots/calibration.png · plots/confusion_rbf_svm.png
```

The live default is **RBF SVM**; all seven models are served through the same 30-feature numeric input schema.

---

## 6. What to look for in the benchmark

- **Naive Bayes vs SVM:** on clean, low-noise, well-separated data like Breast Cancer, even Gaussian NB reaches ~0.98 ROC-AUC, while RBF/Linear SVM reach ~0.995+. The gap widens on correlated, noisy features.
- **Calibration:** Gaussian NB is typically overconfident; SVM probabilities come from internal Platt scaling. Use the reliability diagram and Brier score (or module 10) when probabilities drive decisions.
- **Kernel choice:** Linear and RBF SVMs are close here; Polynomial degree 3 is the slowest and most sensitive to scaling.
- **Gaussian process classifier:** it performs close to the SVMs (~0.99 ROC-AUC) and adds explicit Bayesian uncertainty, but its cubic fit time and full-training-set prediction cost make it a small-data specialist, not a large-scale production default.
- **Speed:** Naive Bayes fits in milliseconds; RBF SVM fitting grows super-linearly with $n$ and stores support vectors for inference.

---

## 7. Notebook

`notebook.ipynb` covers EDA (feature correlations, class balance), the two preprocessing branches (standard vs min–max), the full seven-model benchmark, ROC/PR curves, reliability diagrams, and a confusion-matrix/error discussion for the default RBF SVM.
