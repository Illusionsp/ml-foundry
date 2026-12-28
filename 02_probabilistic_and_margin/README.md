# 02 · Probabilistic & Margin-Based Classifiers

> **Book coverage:** this module keeps the strict book-core algorithms only. Production status tags: `[Production Workhorse]` RBF SVM, `[Specialized]` Linear SVM, Polynomial SVM, LinearSVR, SVR (RBF), `[Foundational]` Linear Discriminant Analysis.

## Overview

Generative linear discriminant analysis and discriminative maximum-margin machines. The classification task is Wisconsin Diagnostic Breast Cancer (positive class = benign); regression benchmarks LinearSVR and RBF SVR on California Housing. All preprocessing (median imputation and `StandardScaler`) is fit inside each Pipeline on training data only.

## Algorithms and objectives

### Linear Discriminant Analysis

Fits class-conditional Gaussians with a shared covariance and predicts via Bayes' rule; the decision boundary is linear and probabilities come from the Gaussian posterior.

### Linear SVM

Maximizes the margin $2/\lVert w\rVert$ with slack variables $\xi_i$: $\min \tfrac12\lVert w\rVert^2 + C\sum_i \xi_i$ under $y_i(w^\top x_i + b) \ge 1 - \xi_i$.

### RBF SVM

Applies the kernel $K(x,z)=\exp(-\gamma\lVert x-z\rVert^2)$ to learn smooth non-linear boundaries; `gamma='scale'` adapts to feature variance.

### Polynomial SVM

Uses $K(x,z)=(\gamma x^\top z + c_0)^d$ with degree 3 to capture interactions without explicit feature expansion.

### LinearSVR / SVR (RBF)

Fit an $\epsilon$-insensitive tube around the regression function; the RBF kernel models non-linear housing-price relationships.

## Experimental protocol

- **Breast Cancer Wisconsin (Diagnostic)** (569 x 30): stratified 80/20 split (`RANDOM_STATE = 42`), positive class = benign; accuracy, precision, recall, F1, specificity, ROC-AUC, PR-AUC, log-loss and Brier score.
- **California Housing**: deterministic 4,000-row subsample for SVM regression (kernel SVM training scales super-linearly with $n$); RMSE, MAE, MAPE, $R^2$.
- SVMs use `probability=True` for probability-based metrics; LDA probabilities are analytic.

## Benchmark snapshot

Results from the reproducible pipeline run on this machine (`RANDOM_STATE = 42`); exact values depend on library versions and hardware.

| algorithm | task | dataset | production_status | accuracy | f1 | roc_auc | rmse | r2 | fit_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Linear Discriminant Analysis | classification | Breast Cancer Wisconsin | [Foundational] | 0.9561 | 0.9660 | 0.9924 | — | — | 0.0222 |
| Linear SVM | classification | Breast Cancer Wisconsin | [Specialized] | 0.9825 | 0.9861 | 0.9964 | — | — | 0.0309 |
| RBF SVM | classification | Breast Cancer Wisconsin | [Production Workhorse] | 0.9825 | 0.9861 | 0.9950 | — | — | 0.0393 |
| Polynomial SVM | classification | Breast Cancer Wisconsin | [Specialized] | 0.9649 | 0.9730 | 0.9954 | — | — | 0.0400 |
| LinearSVR | regression | California Housing (4,000-row subsample) | [Specialized] | — | — | — | 1.0384 | 0.1385 | 0.2064 |
| SVR (RBF) | regression | California Housing (4,000-row subsample) | [Specialized] | — | — | — | 0.5877 | 0.7240 | 1.3933 |

## Production trade-offs

| algorithm | production_status | training_speed | inference_latency | scalability | missing_values | interpretability | key_hyperparameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Linear Discriminant Analysis | [Foundational] | Extremely fast (closed-form class means / pooled covariance) | Microseconds | Excellent; linear decision boundary | No — impute first | High (class means, shared covariance, linear projections) | solver, shrinkage, priors |
| Linear SVM | [Specialized] | Fast to moderate (liblinear/libsvm) | Microseconds (sparse dot product) | Excellent for high-dimensional sparse data | No — impute first | Moderate–high (linear weights) | C, loss, dual |
| RBF SVM | [Production Workhorse] | Moderate O(n²–n³) on small/medium n | Low–moderate (support-vector kernel sum) | Limited to ~10⁴–10⁵ rows; use Nyström/SGD for larger data | No — impute first | Low–moderate (support vectors, PDP/permutation importance) | C, gamma, kernel |
| Polynomial SVM | [Specialized] | Moderate; slower for high degree | Moderate | Limited; kernel cache sensitive | No — impute first | Low–moderate | degree, C, gamma, coef0 |
| LinearSVR | [Specialized] | Fast; linear-time liblinear dual/coordinate descent | Microseconds (linear dot product) | Excellent for large n and sparse features | No — impute first | High (linear weights and epsilon-insensitive tube) | epsilon, C, loss, dual, max_iter |
| SVR (RBF) | [Specialized] | Moderate–slow; O(n²–n³) kernel optimisation on medium n | Moderate (support-vector kernel sum) | Limited to ~10⁴ rows; subsample or use Nyström for larger data | No — impute first | Low–moderate (kernel support vectors; PDP/permutation importance) | kernel, C, epsilon, gamma |

## Production notes and pitfalls

- The positive class follows scikit-learn's breast-cancer convention (1 = benign); inspect the confusion matrix before translating metrics into a clinical story.
- RBF and polynomial kernels model non-linear boundaries well on 569 rows; for larger datasets, `LinearSVC`/`SGDClassifier` or Nyström approximations are cheaper.
- SVR RBF dramatically improves California Housing RMSE over LinearSVR because the target has strong non-linear spatial effects.

## Reproducing this module

```bash
.venv/bin/python 02_probabilistic_and_margin/pipeline.py
jupyter nbconvert --to notebook --execute 02_probabilistic_and_margin/notebook.ipynb --output /tmp/02_probabilistic_and_margin.ipynb
```

Artifacts under `artifacts/02_probabilistic_and_margin/`:

- `benchmark.csv`
- `models.joblib`
- `metadata.json`
- `predictions.csv` and `regression_predictions.csv`
- `plots/roc_pr.png`, `plots/calibration.png`, `plots/confusion_rbf_svm.png`, `plots/svr_diagnostics.png`

## Notebook walkthrough

The notebook validates data shapes, reruns the benchmark, plots primary/secondary metrics and speed, and displays the saved ROC/PR, calibration, confusion and regression diagnostics.

Every artifact is regenerated by `pipeline.py`, and the Streamlit workbench (`streamlit run app.py`) can load the module, show trade-offs and benchmark tables, and score live inputs when a live schema exists.
