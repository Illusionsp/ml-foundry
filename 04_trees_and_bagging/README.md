# 04 · Decision Trees & Bagging Ensembles

> **Book coverage:** this module keeps the strict book-core algorithms only. Production status tags: `[Production Workhorse]` Bagging Classifier, Random Forest, Extra Trees, `[Foundational]` Decision Tree (CART, Gini).

## Overview

From an interpretable single CART tree to variance-reducing bootstrap ensembles: Decision Tree (Gini), Bagging Classifier, Random Forest and Extra Trees on the imbalanced synthetic credit-default dataset. Trees need no feature scaling, but imputation and one-hot encoding still live inside leakage-safe Pipelines.

## Algorithms and objectives

### Decision Tree (CART, Gini)

Recursively chooses the split minimizing Gini impurity $1-\sum_k p_k^2$. Deep trees have low bias and high variance; `class_weight='balanced'` handles the ~8% default rate.

### Bagging Classifier

Fits shallow CART trees on bootstrap samples and averages predictions; bagging reduces variance without increasing bias much.

### Random Forest

Bagging with random feature subsets at every split, further decorrelating trees; strong general-purpose tabular baseline.

### Extra Trees

Randomizes split thresholds in addition to feature subsets, producing even lower-variance trees at the cost of slightly higher bias.

## Experimental protocol

- **Synthetic Credit Default** (6,000 rows, 12 mixed features, ~8% positives, missing values).
- Stratified 80/20 train/test split (`RANDOM_STATE = 42`); ROC-AUC is the headline metric, with PR-AUC/F1/Brier/log-loss also reported.
- Median/mode imputation and `OneHotEncoder(handle_unknown='ignore')` are fit inside each Pipeline; no scaling is needed for trees.
- Bagging, Random Forest and Extra Trees use 150–300 shallow-to-medium trees with balanced class weights.

## Benchmark snapshot

Results from the reproducible pipeline run on this machine (`RANDOM_STATE = 42`); exact values depend on library versions and hardware.

| algorithm | production_status | accuracy | precision | recall | f1 | roc_auc | pr_auc | brier_score | fit_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decision Tree (CART, Gini) | [Foundational] | 0.6892 | 0.1667 | 0.7113 | 0.2701 | 0.7352 | 0.2567 | 0.1876 | 0.0740 |
| Bagging Classifier | [Production Workhorse] | 0.8542 | 0.2651 | 0.4536 | 0.3346 | 0.7867 | 0.2652 | 0.1116 | 1.9781 |
| Random Forest | [Production Workhorse] | 0.8975 | 0.3088 | 0.2165 | 0.2545 | 0.7973 | 0.2623 | 0.0808 | 3.3909 |
| Extra Trees | [Production Workhorse] | 0.8567 | 0.2611 | 0.4227 | 0.3228 | 0.7818 | 0.2450 | 0.1219 | 1.5928 |

## Production trade-offs

| algorithm | production_status | training_speed | inference_latency | scalability | missing_values | interpretability | key_hyperparameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Decision Tree (CART, Gini) | [Foundational] | Fast; O(n_features · n log n) | Microseconds (depth-bounded traversal) | Good; depth and leaf size control memory | No (sklearn CART) — impute first | Very high (human-readable rules) | max_depth, min_samples_leaf, ccp_alpha, class_weight |
| Bagging Classifier | [Production Workhorse] | Fast; parallelisable across bootstrap trees | Low–moderate; averages n_estimators trees | High; embarrassing parallelism with out-of-bag evaluation | No — impute first | Moderate (ensemble of base trees; OOB and feature importance) | estimator, n_estimators, max_samples, max_features, bootstrap, oob_score |
| Random Forest | [Production Workhorse] | Moderate (parallelisable across trees) | Low–moderate; averages n_estimators trees | High; embarrasingly parallel, memory O(n_estimators · nodes) | No — impute first | Moderate (impurity / permutation importance) | n_estimators, max_depth, max_features, min_samples_leaf, class_weight |
| Extra Trees | [Production Workhorse] | Fast (random split thresholds, no sorting) | Low–moderate | High; lower variance than a single tree | No — impute first | Moderate | n_estimators, max_features, min_samples_leaf, class_weight |

## Production notes and pitfalls

- Single CART overfits and has much lower ROC-AUC than ensembles; Random Forest is the strongest overall on this split.
- Impurity feature importance is biased toward high-cardinality features; use permutation importance for production decisions.
- Tree ensembles are robust to monotone feature transforms and outliers, but they extrapolate poorly outside the training target range.

## Reproducing this module

```bash
.venv/bin/python 04_trees_and_bagging/pipeline.py
jupyter nbconvert --to notebook --execute 04_trees_and_bagging/notebook.ipynb --output /tmp/04_trees_and_bagging.ipynb
```

Artifacts under `artifacts/04_trees_and_bagging/`:

- `benchmark.csv`
- `models.joblib`
- `metadata.json`
- `predictions.csv` and `feature_importance.csv`
- `plots/roc_pr.png`, `plots/calibration.png`, `plots/confusion_random_forest.png`, `plots/feature_importance.png`

## Notebook walkthrough

The notebook reruns the four-model benchmark, plots primary/secondary metrics and speed, and displays the ROC/PR, calibration, confusion and feature-importance plots.

Every artifact is regenerated by `pipeline.py`, and the Streamlit workbench (`streamlit run app.py`) can load the module, show trade-offs and benchmark tables, and score live inputs when a live schema exists.
