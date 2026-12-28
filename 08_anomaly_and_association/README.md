# 08 · Anomaly Detection & Association Rules

> **Book coverage:** this module keeps the strict book-core algorithms only. Production status tags: `[Production Workhorse]` Isolation Forest, `[Specialized]` One-Class SVM, Local Outlier Factor (novelty), Elliptic Envelope, `[Foundational]` Apriori.

## Overview

Unsupervised outlier detection alongside frequent-itemset mining: Isolation Forest, One-Class SVM, Local Outlier Factor (novelty mode) and Elliptic Envelope on synthetic transaction anomalies, plus Apriori association-rule mining on a synthetic market basket.

## Algorithms and objectives

### Isolation Forest

Scores points using average path length in an ensemble of random isolation trees; anomalies are isolated by fewer splits.

### One-Class SVM

Learns a boundary around the normal data in an RBF feature space; points outside the learned region are flagged as anomalies.

### Local Outlier Factor (novelty)

Compares local reachability density of a point to its neighbours; in novelty mode, the model is fit on normal training data and scores new points.

### Elliptic Envelope

Fits a robust Gaussian covariance under the assumption that normal data are elliptically distributed; flags low Mahalanobis-distance-density points.

### Apriori

Mines frequent itemsets by level-wise candidate generation and computes association rules ranked by support, confidence and lift.

## Experimental protocol

- **Synthetic Transaction Anomalies** (2,000 rows, 5% outliers) for anomaly detectors; labels are used only for evaluation, never for fitting.
- **Synthetic Market Basket** (600 transactions, 18 items) for Apriori; frequent itemsets require minimum support, and association rules are filtered/ranked by confidence and lift.
- Anomaly preprocessing is fit on the training split only; ROC-AUC/PR-AUC/f1/Brier/log-loss evaluate ranking and decisions.
- Apriori reports itemset count, rule count, average confidence and average lift in the benchmark table.

## Benchmark snapshot

Results from the reproducible pipeline run on this machine (`RANDOM_STATE = 42`); exact values depend on library versions and hardware.

| algorithm | task | production_status | accuracy | precision | recall | f1 | roc_auc | pr_auc | n_itemsets | n_rules | avg_lift | fit_time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Isolation Forest | anomaly_detection | [Production Workhorse] | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | — | — | — | 2.0639 |
| One-Class SVM | anomaly_detection | [Specialized] | 0.9800 | 0.7273 | 0.9600 | 0.8276 | 0.9950 | 0.9444 | — | — | — | 0.0804 |
| Local Outlier Factor | anomaly_detection | [Specialized] | 0.9440 | 0.4483 | 0.5200 | 0.4815 | 0.8400 | 0.5162 | — | — | — | 0.4434 |
| Elliptic Envelope | anomaly_detection | [Specialized] | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | — | — | — | 5.5114 |
| Apriori | association_rules | [Foundational] | — | — | — | — | — | — | 84.0000 | 34.0000 | 2.1249 | 0.0187 |

## Production trade-offs

| algorithm | production_status | training_speed | inference_latency | scalability | missing_values | interpretability | key_hyperparameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Isolation Forest | [Production Workhorse] | Fast; O(n_estimators · n log n) | Very low (tree ensemble path length) | Excellent; subsampling and parallel trees | No (sklearn) — impute first | Moderate (path length, feature contribution) | n_estimators, max_samples, contamination, max_features |
| One-Class SVM | [Specialized] | Moderate–high; O(n²–n³) | Moderate (kernel sum over support vectors) | Small/medium n; not for very large datasets | No — impute first | Low–moderate | kernel, nu, gamma |
| Local Outlier Factor (novelty) | [Specialized] | Fast; KD-tree / ball-tree neighbour search | Moderate; k-NN query per point | Medium n; high-dimensional distances degrade | No — impute first | Moderate (local density ratio) | n_neighbors, contamination, metric, novelty |
| Elliptic Envelope | [Specialized] | Moderate; robust covariance (MCD) | Very low (Mahalanobis distance) | Low–medium; assumes elliptical unimodal inliers | No — impute first | High (covariance + Mahalanobis distance) | contamination, support_fraction, random_state |
| Apriori | [Foundational] | Slow on dense/long baskets; repeated candidate generation | Not applicable (offline mining) | Limited; candidate explosion | Not applicable | Very high (support, confidence, lift) | min_support, min_confidence, max_len |

## Production notes and pitfalls

- Anomaly labels are only for evaluation; production anomaly detection is unsupervised and thresholds must be chosen from business review capacity or contamination assumptions.
- Isolation Forest and Elliptic Envelope separate this synthetic data cleanly; LOF is more local and sensitive to neighbourhood density, One-Class SVM depends strongly on `nu` and `gamma`.
- Apriori's rule count grows quickly as minimum support decreases; filter by business-relevant antecedent/consequent pairs and validate lift stability on new baskets.

## Reproducing this module

```bash
.venv/bin/python 08_anomaly_and_association/pipeline.py
jupyter nbconvert --to notebook --execute 08_anomaly_and_association/notebook.ipynb --output /tmp/08_anomaly_and_association.ipynb
```

Artifacts under `artifacts/08_anomaly_and_association/`:

- `benchmark.csv`
- `models.joblib`
- `metadata.json`
- `predictions.csv`
- `rules_apriori.csv`
- `plots/roc_pr.png`, `plots/anomaly_scores.png`, `plots/association_rules.png`

## Notebook walkthrough

The notebook loads both datasets, reruns anomaly detection and Apriori, compares ROC-AUC/PR-AUC and rule counts, and displays the saved diagnostic plots.

Every artifact is regenerated by `pipeline.py`, and the Streamlit workbench (`streamlit run app.py`) can load the module, show trade-offs and benchmark tables, and score live inputs when a live schema exists.
