# 01 · Linear & Generalized Linear Models

> **Book coverage:** this module keeps the strict book-core algorithms only. Production status tags: `[Production Workhorse]` Ridge, ElasticNet, Logistic Regression, `[Specialized]` SGD Regressor, Lasso, SGD Classifier, `[Foundational]` OLS, Polynomial Regression, Softmax Regression.

## Overview

Transparent linear baselines for regression and classification. Every model is a scikit-learn `Pipeline` so imputers, scalers, one-hot encoders and polynomial features are fit on training data only. This module covers the ordinary, polynomial, penalized and stochastic-gradient linear models plus logistic, softmax and SGD classification from the book's linear-model chapter.

## Algorithms and objectives

### OLS

Minimizes $\sum_i (y_i - x_i^\top w)^2$. Closed-form solution, no regularization, sensitive to collinearity.

### Polynomial Regression

Expands numeric features to degree 2 before OLS, capturing curvature and interactions at the cost of more parameters.

### Ridge

Minimizes squared error plus $\alpha\lVert w\rVert_2^2$; shrinks coefficients smoothly and stabilizes collinear features.

### Lasso

Uses an $\ell_1$ penalty $\alpha\lVert w\rVert_1$; drives some coefficients exactly to zero for sparse feature selection.

### ElasticNet

Combines $\ell_1$ and $\ell_2$ penalties ($\alpha\rho\lVert w\rVert_1 + \tfrac{1}{2}\alpha(1-\rho)\lVert w\rVert_2^2$); useful with correlated features.

### SGD Regressor

Online/streaming linear regression optimizing squared-error loss with stochastic gradient descent; sensitive to feature scaling and learning-rate schedule.

### Logistic / SGD Classifier

Linear log-odds model minimizing (regularized) log loss; class weights address the ~8% credit-default imbalance.

### Softmax Regression

Multinomial logistic regression on Iris; optimizes cross-entropy over three species and reports macro-averaged metrics plus OVR ROC-AUC.

## Experimental protocol

- **California Housing** (20,640 rows) for OLS, Polynomial, Ridge, Lasso, ElasticNet and SGD Regressor; median imputation + `StandardScaler` inside each Pipeline.
- **Synthetic Credit Default** (6,000 rows, mixed numeric/categorical) for Logistic Regression and SGD Classifier; median/mode imputation, scaling, one-hot encoding and balanced class weights.
- **Iris** (150 rows, 3 classes) for Softmax Regression.
- Stratified 80/20 hold-out with `RANDOM_STATE = 42`; regression metrics are RMSE/MAE/$R^2$, classification metrics are accuracy/F1/ROC-AUC/PR-AUC/Brier/log-loss.

## Benchmark snapshot

Results from the reproducible pipeline run on this machine (`RANDOM_STATE = 42`); exact values depend on library versions and hardware.

| algorithm | task | dataset | production_status | rmse | r2 | roc_auc | f1 | accuracy | fit_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLS | regression | California Housing | [Foundational] | 0.7456 | 0.5758 | — | — | — | 0.0774 |
| Polynomial Regression | regression | California Housing | [Foundational] | 0.6814 | 0.6457 | — | — | — | 0.1133 |
| Ridge | regression | California Housing | [Production Workhorse] | 0.7456 | 0.5758 | — | — | — | 0.0394 |
| Lasso | regression | California Housing | [Specialized] | 0.7404 | 0.5816 | — | — | — | 0.0443 |
| ElasticNet | regression | California Housing | [Production Workhorse] | 0.7416 | 0.5803 | — | — | — | 0.0522 |
| SGD Regressor | regression | California Housing | [Specialized] | 0.7352 | 0.5875 | — | — | — | 0.0948 |
| Logistic Regression | classification | Synthetic Credit Default | [Production Workhorse] | — | — | 0.8058 | 0.2954 | 0.7217 | 0.0589 |
| SGD Classifier | classification | Synthetic Credit Default | [Specialized] | — | — | 0.7608 | 0.2774 | 0.7308 | 0.1893 |
| Softmax Regression | multiclass_classification | Iris | [Foundational] | — | — | 0.9967 | 0.9333 | 0.9333 | 0.0402 |

## Production trade-offs

| algorithm | production_status | training_speed | inference_latency | scalability | missing_values | interpretability | key_hyperparameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLS | [Foundational] | Very fast (closed form / SVD) | Microseconds | High for n >> p; O(p^2 n) memory | No — impute first | High (coefficients, inference) | fit_intercept |
| Polynomial Regression | [Foundational] | Fast; closed-form least squares on engineered interaction features | Microseconds (degree-2 feature expansion + dot product) | Moderate; feature count grows combinatorially with degree | No — impute before expanding features | Moderate (curved/interaction effects, less direct than linear coefficients) | degree, interaction_only, include_bias |
| SGD Regressor | [Specialized] | Fast; O(n · p) online stochastic updates | Microseconds | Excellent; supports online / out-of-core learning with partial_fit | No — impute first | High (linear coefficients, learning rate diagnostics) | loss, penalty, alpha, learning_rate, eta0, early_stopping |
| Ridge | [Production Workhorse] | Very fast | Microseconds | High; stable with correlated features | No — impute first | High (L2-shrunk coefficients) | alpha |
| Lasso | [Specialized] | Fast (coordinate descent) | Microseconds, sparse dot product | High; great when p is large | No — impute first | Very high (sparse feature selection) | alpha, max_iter, selection |
| ElasticNet | [Production Workhorse] | Fast (coordinate descent) | Microseconds | High; handles grouped correlated features | No — impute first | High (sparse, grouped selection) | alpha, l1_ratio |
| Logistic Regression | [Production Workhorse] | Fast (lbfgs / saga) | Microseconds | High; millions of rows with SGD/saga | No — impute first | High (log-odds coefficients) | C, penalty, class_weight, solver |
| SGD Classifier | [Specialized] | Fast; stochastic gradient updates with early stopping | Microseconds | Excellent; streaming and large-scale linear classification | No — impute first | High (linear log-odds weights; loss selectable) | loss, penalty, alpha, learning_rate, eta0, early_stopping |
| Softmax Regression | [Foundational] | Fast (L-BFGS / multinomial logistic regression) | Microseconds | High; probabilistic multiclass linear baseline | No — impute first | High (per-class coefficients on log-odds scale) | C, solver, max_iter, class_weight |

## Production notes and pitfalls

- Regularization strength matters more than the solver choice: Ridge/Lasso/ElasticNet trade a small bias for lower variance on correlated housing features.
- Polynomial expansion improves housing RMSE but increases variance and inference cost; validate degree and regularization jointly.
- SGD models are fast online baselines but require scaled features and careful learning-rate tuning.
- Calibrate threshold-dependent decisions on a held-out validation split; the 0.5 threshold is not optimal for imbalanced credit default.

## Reproducing this module

```bash
.venv/bin/python 01_linear_and_glm_models/pipeline.py
jupyter nbconvert --to notebook --execute 01_linear_and_glm_models/notebook.ipynb --output /tmp/01_linear_and_glm_models.ipynb
```

Artifacts under `artifacts/01_linear_and_glm_models/`:

- `benchmark.csv` — all metrics per model
- `models.joblib` — fitted sklearn Pipelines
- `metadata.json` — dataset schema, trade-offs and benchmark snapshot
- `predictions.csv` — credit-default test predictions
- `plots/roc_pr.png`, `plots/calibration.png`, `plots/ridge_diagnostics.png`

## Notebook walkthrough

The notebook loads all three datasets, verifies shapes and class balance, executes the pipeline, compares the benchmark metrics and inspections the saved ROC/calibration/regression diagnostic plots.

Every artifact is regenerated by `pipeline.py`, and the Streamlit workbench (`streamlit run app.py`) can load the module, show trade-offs and benchmark tables, and score live inputs when a live schema exists.
