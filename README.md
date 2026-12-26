# ML-Foundry

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-006ACC)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.5%2B-9ACD32)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-FFCC00)](https://catboost.ai/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)

**A production-minded benchmark repository for classical statistical learning through modern tabular ML:** gradient boosting (XGBoost, LightGBM, CatBoost), SHAP explainability, probability calibration, conformal prediction, clustering, manifolds, anomaly detection, association rules and forecasting.

Every folder is a self-contained mini-project with a mathematical README, a typed and reproducible `pipeline.py`, and an executable `notebook.ipynb`. All ten modules share the same `utils/` layer and feed one interactive Streamlit workbench.

> **Companion repository:** the deep-learning sibling lives at [`dl-foundry`](../dl-foundry). ML-Foundry intentionally stays focused on tabular/statistical ML so the two repositories can be studied and deployed independently.

---

## Table of contents

- [Why ML-Foundry?](#why-ml-foundry)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Quickstart](#quickstart)
- [Running the Streamlit workbench](#running-the-streamlit-workbench)
- [Reproducibility & anti-leakage contract](#reproducibility--anti-leakage-contract)
- [Production status taxonomy](#production-status-taxonomy)
- [Master Algorithm Matrix](#master-algorithm-matrix)
- [Datasets](#datasets)
- [Benchmark snapshot](#benchmark-snapshot)
- [Testing & verification](#testing--verification)
- [Extending the foundry](#extending-the-foundry)
- [License](#license)

---

## Why ML-Foundry?

Most ML repositories stop at "fit a model and print accuracy". ML-Foundry is organized around the decisions a working ML engineer actually makes:

1. **Which algorithm family fits this problem?** A full matrix of 57 algorithm entries, each tagged by production role and task type.
2. **What is the objective, and what trade-off am I accepting?** Each README derives the loss/objective and compares training speed, inference latency, scalability, missing-value behavior, interpretability and key hyperparameters.
3. **Is the benchmark honest?** Imputers, scalers and encoders live inside `Pipeline` / `ColumnTransformer` objects fitted on training data only. Time-series splits are strictly chronological. Calibration and conformal sets use held-out calibration data.
4. **Can I inspect and run it?** Every module writes `benchmark.csv`, `models.joblib`, `metadata.json`, predictions and diagnostic plots. The Streamlit app reads those artifacts and offers a live prediction form for every module.

---

## Repository layout

```text
ml-foundry/
├── 01_linear_and_glm_models/          # OLS, Ridge, Lasso, ElasticNet, Logistic, Poisson & Tweedie GLM
├── 02_probabilistic_and_margin/       # Gaussian / Multinomial / Complement NB, Linear / RBF / Poly SVM
├── 03_instance_and_neighbor_models/   # KNN classification & regression, Radius Neighbors, KDE
├── 04_trees_and_bagging/              # CART (Gini / Entropy), Random Forest, Extra Trees
├── 05_gradient_boosting_production/   # [MODERN CORE] AdaBoost, HistGBM, XGBoost, LightGBM, CatBoost + SHAP
├── 06_clustering_and_segmentation/    # K-Means, MiniBatch K-Means, GMM, DBSCAN, HDBSCAN, Hierarchical, Fuzzy C-Means
├── 07_dimensionality_and_manifolds/   # PCA, Incremental / Kernel PCA, Truncated SVD, t-SNE, UMAP, Mutual Info
├── 08_anomaly_and_association/        # Isolation Forest, One-Class SVM, LOF, Elliptic Envelope, Apriori, FP-Growth
├── 09_time_series_forecasting/        # ARIMA, SARIMAX, Holt-Winters, Prophet, Lag-Feature LightGBM
├── 10_calibration_and_meta_ensembles/ # [MODERN CORE] Stacking, Voting, Platt / Isotonic, Conformal Prediction
├── utils/
│   ├── __init__.py
│   ├── clustering.py                  # Fuzzy C-Means estimator shared with module 06
│   ├── data_loader.py                 # Deterministic credit/fraud, housing, cancer, insurance, time-series, basket, clustering, anomaly loaders
│   ├── metrics.py                     # ROC-AUC, PR-AUC, F1, Brier, log-loss, RMSE, MAE, MAPE, R², silhouette, Davies-Bouldin
│   └── plotting.py                    # ROC/PR, reliability diagrams, SHAP summary, cluster, forecast, anomaly and residual visuals
├── app.py                             # Streamlit workbench: benchmarks, trade-offs, artifacts, live inference
├── requirements.txt
├── .gitignore
└── README.md
```

Every numbered folder contains exactly three files:

| File | Purpose |
|---|---|
| `README.md` | Mathematical intuition, objective/loss, production tags, trade-off table, run instructions |
| `pipeline.py` | `load_data()`, `preprocess()`, `train_and_benchmark()`, `save_artifacts()`, `predict_live()`, `run_pipeline()`, `main()`; `RANDOM_STATE = 42` |
| `notebook.ipynb` | Valid JSON notebook covering EDA, preprocessing, side-by-side benchmarking, and error/SHAP/feature analysis |

---

## Setup

**Requirements:** Python 3.11+ (tested on Python 3.12), 4 GB+ RAM. A GPU is optional; all benchmarks run on CPU.

```bash
git clone https://github.com/<your-org>/ml-foundry.git
cd ml-foundry

python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

Optional: register the notebook kernel so Jupyter can find the environment:

```bash
python -m ipykernel install --user --name ml-foundry --display-name "ML-Foundry (.venv)"
```

> **Note on CatBoost / Prophet / UMAP installation time:** the first install compiles/downloads native wheels and can take several minutes. Everything is declared in `requirements.txt`; no hidden extra steps are required.

---

## Quickstart

Run any module's benchmark directly:

```bash
python 01_linear_and_glm_models/pipeline.py
python 05_gradient_boosting_production/pipeline.py
python 10_calibration_and_meta_ensembles/pipeline.py
```

Each run prints a formatted comparison table and writes artifacts to:

```text
artifacts/<module_name>/
├── benchmark.csv
├── models.joblib
├── metadata.json
├── predictions.csv            # where applicable
├── feature_importance.csv     # 04, 05 (SHAP)
├── conformal_results.csv      # 10
├── rules_apriori.csv          # 08
├── rules_fpgrowth.csv         # 08
├── forecasts.csv              # 09
└── plots/*.png
```

`artifacts/` is git-ignored because model binaries are large and fully reproducible. The app regenerates missing artifacts on demand.

Run a notebook:

```bash
jupyter lab 05_gradient_boosting_production/notebook.ipynb
```

Or execute it headlessly:

```bash
jupyter nbconvert --to notebook --execute 05_gradient_boosting_production/notebook.ipynb --output /tmp/05_executed.ipynb
```

---

## Running the Streamlit workbench

```bash
streamlit run app.py
```

Open the URL printed by Streamlit (usually `http://localhost:8501`). The workbench lets you:

- **Select any of the 10 modules** from the sidebar.
- **View algorithm trade-offs** (training speed, latency, scalability, missing-value handling, interpretability, key hyperparameters).
- **Inspect benchmark metrics** as a sortable table and an interactive Plotly chart, with CSV/JSON downloads.
- **Explore diagnostics**: ROC/PR curves, calibration reliability diagrams, SHAP summary plots, cluster projections, forecast plots, conformal set charts.
- **Run live inference** using the module's default model or another compatible fitted model. Forms are generated from each pipeline's `input_schema`, and live predictions call the module's `predict_live()` function.
- **Rebuild** the selected module from scratch with one click.

If artifacts are absent, the app automatically runs that module's pipeline (first load can take a few seconds to a couple of minutes for the boosting and time-series modules).

---

## Reproducibility & anti-leakage contract

| Concern | How ML-Foundry handles it |
|---|---|
| Randomness | `RANDOM_STATE = 42` in `utils/data_loader.py`, imported by every pipeline; all splits, models, samplers and t-SNE/UMAP runs are seeded |
| Preprocessing leakage | Imputers, scalers, one-hot encoders and feature selectors live inside `Pipeline` / `ColumnTransformer`; the pipeline is fitted on training data only |
| Imbalanced classification | `class_weight="balanced"` / `balanced_subsample`, XGBoost `scale_pos_weight`, CatBoost `auto_class_weights="Balanced"`; PR-AUC is the primary fraud metric |
| Time leakage | Module 09 uses a chronological 640/90-day split; recursive LightGBM forecasts use only past values at each step |
| Calibration & conformal honesty | Calibrators use cross-validation on train; conformal sets/intervals use a separate calibration split and finite-sample quantile `ceil((n+1)(1-alpha))/n` |
| Transductive methods | t-SNE has no out-of-sample `transform`; its downstream score is 5-fold CV on the training embedding and this limitation is stated in metadata/README |
| Reproducible outputs | `save_artifacts()` writes machine-readable `benchmark.csv` and `metadata.json` alongside fitted models |
| Library versions | `requirements.txt` pins minimum versions; benchmark tables include measured fit/predict times for the current machine |

---

## Production status taxonomy

| Tag | Meaning | Typical examples |
|---|---|---|
| **[Production Workhorse]** | Default candidate for real systems: strong accuracy/latency/scalability balance, supported tooling, mature operational patterns | Ridge, ElasticNet, Logistic Regression, Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost, HistGradientBoosting, K-Means, GMM, Isolation Forest, FP-Growth, Prophet, Stacking |
| **[Specialized]** | Excellent when its assumptions or constraints match the problem, but not a universal default | Lasso (sparsity), Poisson/Tweedie GLM (counts/severity), Linear/Poly SVM, Complement NB, KDE, DBSCAN, HDBSCAN, Fuzzy C-Means, Kernel PCA, t-SNE, UMAP, One-Class SVM, LOF, Elliptic Envelope, Apriori, Isotonic calibration, Conformal prediction |
| **[Foundational]** | Conceptual and statistical building block; often a baseline, a component of a larger method, or a transparency/teaching tool | OLS, Gaussian/Multinomial NB, KNN, Decision Trees, AdaBoost, Hierarchical clustering, ARIMA |

> These tags are engineering guidance, not claims that a method is "obsolete". A [Foundational] model is frequently the right choice for interpretability, auditing, tiny data or as a baseline.

---

## Master Algorithm Matrix

57 algorithm entries across ten modules. "Task Type" uses the primary task benchmarked in this repository; many methods support additional tasks.

| # | Algorithm | Folder | Production Status | Task Type | Best Real-World Use Case |
|---:|---|---|---|---|---|
| 1 | OLS Linear Regression | 01 | [Foundational] | Regression | Auditable baselines, effect estimation, econometrics, small/medium tabular regression |
| 2 | Ridge Regression (L2) | 01 | [Production Workhorse] | Regression | Correlated numeric features, high-dimensional regression, stable production baseline |
| 3 | Lasso Regression (L1) | 01 | [Specialized] | Regression | Sparse feature selection, interpretable signatures, wide but sparse feature sets |
| 4 | ElasticNet | 01 | [Production Workhorse] | Regression | Correlated feature groups where pure Lasso is unstable; omics, pricing, risk models |
| 5 | Logistic Regression | 01 | [Production Workhorse] | Binary Classification | Credit default, churn, clinical risk scores, regulated models needing log-odds explanations |
| 6 | Poisson GLM | 01 | [Specialized] | Count Regression | Insurance claim counts, web visits, demand counts, rate modelling with exposure |
| 7 | Tweedie GLM | 01 | [Specialized] | Non-negative Regression | Insurance claim severity / pure premium, zero-inflated spend, revenue modelling |
| 8 | Gaussian Naive Bayes | 02 | [Foundational] | Classification | Fast probabilistic baseline, text/tabular triage, streaming classification |
| 9 | Multinomial Naive Bayes | 02 | [Foundational] | Classification | Document/spam classification, bag-of-words and non-negative count features |
| 10 | Complement Naive Bayes | 02 | [Specialized] | Classification | Imbalanced text/count classification where Multinomial NB is biased |
| 11 | Linear SVM | 02 | [Specialized] | Classification | High-dimensional sparse classification (text, TF-IDF), large feature spaces |
| 12 | RBF SVM | 02 | [Production Workhorse] | Classification | Small/medium non-linear tabular classification, anomaly boundaries, medical diagnosis |
| 13 | Polynomial SVM | 02 | [Specialized] | Classification | Explicit feature-interaction boundaries in low/medium-dimensional data |
| 14 | KNN Classifier | 03 | [Foundational] | Classification | Small-data similarity search, recommendation-style lookups, interpretable neighbour explanations |
| 15 | KNN Regressor | 03 | [Foundational] | Regression | Local imputation, spatial/temporal interpolation, small/medium non-parametric regression |
| 16 | Radius Neighbors | 03 | [Specialized] | Classification | Density-varying local classification, novelty rejection, spatial neighbourhoods |
| 17 | Kernel Density Estimation (KDE) | 03 | [Specialized] | Density Estimation | Novelty/outlier scoring, low-dimensional density visualization, bandwidth-controlled smoothing |
| 18 | Decision Tree (CART, Gini) | 04 | [Foundational] | Classification / Regression | Human-readable rule extraction, credit policy rules, model auditing |
| 19 | Decision Tree (CART, Entropy) | 04 | [Foundational] | Classification / Regression | Information-gain splitting for rule lists and probability-oriented trees |
| 20 | Random Forest | 04 | [Production Workhorse] | Classification / Regression | Strong low-tuning tabular baseline, credit/fraud screening, feature importance |
| 21 | Extra Trees | 04 | [Production Workhorse] | Classification / Regression | Fast, lower-variance forests on noisy tabular data; high-throughput training |
| 22 | AdaBoost | 05 | [Foundational] | Classification | Clean low-noise binary problems, shallow-stump ensembles, boosting pedagogy |
| 23 | HistGradientBoosting (GBM) | 05 | [Production Workhorse] | Classification / Regression | Scikit-learn-native large tabular datasets, missing values, low-latency CPU serving |
| 24 | XGBoost | 05 | [Production Workhorse] | Classification / Regression | Kaggle-grade tabular accuracy, fraud/risk, GPU and distributed production pipelines |
| 25 | LightGBM | 05 | [Production Workhorse] | Classification / Regression | Very large datasets, low-latency serving, global multi-series forecasting |
| 26 | CatBoost | 05 | [Production Workhorse] | Classification / Regression | Datasets rich in categorical features, calibrated-like probabilities, minimal tuning |
| 27 | SHAP / TreeSHAP | 05 | [Specialized] | Explainability | Global and local attribution for tree ensembles, model risk review, stakeholder explanations |
| 28 | K-Means | 06 | [Production Workhorse] | Clustering | Customer/market segmentation, vector quantization, centroid-based profiling |
| 29 | MiniBatch K-Means | 06 | [Production Workhorse] | Clustering | Streaming or million-row segmentation, online cluster updates |
| 30 | Gaussian Mixture Model (GMM) | 06 | [Production Workhorse] | Clustering / Density | Soft membership segmentation, density estimation, elliptical cluster modelling |
| 31 | DBSCAN | 06 | [Specialized] | Clustering | Arbitrary-shaped clusters with explicit noise, geospatial hotspots, fraud rings |
| 32 | HDBSCAN | 06 | [Specialized] | Clustering | Variable-density clusters without hand-tuning `eps`, exploratory analytics |
| 33 | Agglomerative (Hierarchical) | 06 | [Foundational] | Clustering | Taxonomy/dendrogram building, small/medium datasets needing multi-level structure |
| 34 | Fuzzy C-Means | 06 | [Specialized] | Clustering | Overlapping segments, soft customer memberships, medical image/tissue segmentation |
| 35 | PCA | 07 | [Production Workhorse] | Dimensionality Reduction | Compression, decorrelation, noise reduction, visualization and downstream linear models |
| 36 | Incremental PCA | 07 | [Production Workhorse] | Dimensionality Reduction | Out-of-core / streaming dimensionality reduction on datasets that do not fit in RAM |
| 37 | Kernel PCA | 07 | [Specialized] | Dimensionality Reduction | Non-linear structure in small/medium datasets where linear PCA underfits |
| 38 | Truncated SVD | 07 | [Production Workhorse] | Dimensionality Reduction | Sparse text/TF-IDF and recommendation matrices; latent semantic analysis |
| 39 | t-SNE | 07 | [Specialized] | Visualization / Manifold Learning | 2-D exploratory visualization of high-dimensional clusters (not a production feature transform) |
| 40 | UMAP | 07 | [Specialized] | Manifold Learning / Visualization | Fast 2-D visualization and neighbourhood-preserving features with out-of-sample `transform` |
| 41 | Mutual Information Selection | 07 | [Production Workhorse] | Feature Selection | Non-linear univariate feature screening before models or as an interpretable filter |
| 42 | Isolation Forest | 08 | [Production Workhorse] | Anomaly Detection | Fraud/abuse triage, telemetry and transaction anomalies at scale |
| 43 | One-Class SVM | 08 | [Specialized] | Anomaly Detection | Small/medium one-class boundaries, novelty detection with kernel flexibility |
| 44 | Local Outlier Factor (LOF) | 08 | [Specialized] | Anomaly Detection | Local-density anomalies where global thresholds fail; novelty scoring |
| 45 | Elliptic Envelope | 08 | [Specialized] | Anomaly Detection | Gaussian/elliptical inlier distributions, robust covariance and Mahalanobis auditing |
| 46 | Apriori | 08 | [Foundational] | Association Rule Mining | Basket analysis, cross-sell rules, small/medium transaction catalogues |
| 47 | FP-Growth | 08 | [Production Workhorse] | Association Rule Mining | Large sparse transaction baskets, scalable frequent-itemset and rule mining |
| 48 | ARIMA | 09 | [Foundational] | Time-Series Forecasting | Univariate stationary/trending series, baseline demand and econometric forecasts |
| 49 | SARIMAX | 09 | [Production Workhorse] | Time-Series Forecasting | Seasonal series with exogenous drivers (promotions, weather, price) |
| 50 | Holt-Winters Exponential Smoothing | 09 | [Production Workhorse] | Time-Series Forecasting | Many short/medium seasonal SKU or demand series needing fast, interpretable forecasts |
| 51 | Prophet | 09 | [Production Workhorse] | Time-Series Forecasting | Business series with holidays, changepoints, weekly/yearly seasonality and regressors |
| 52 | Lag-Feature LightGBM | 09 | [Production Workhorse] | Time-Series Forecasting | Global multi-series demand forecasting with lags, rolling statistics and exogenous features |
| 53 | Stacking Classifier | 10 | [Production Workhorse] | Meta-Ensemble Classification | Combining heterogeneous tabular models when accuracy matters most and latency budget allows |
| 54 | Soft Voting Classifier | 10 | [Production Workhorse] | Ensemble Classification | Robust ensemble baseline with independent, well-calibrated base learners |
| 55 | Platt Scaling (sigmoid calibration) | 10 | [Production Workhorse] | Probability Calibration | Making SVM/boosting scores usable as probabilities for pricing, risk and decision thresholds |
| 56 | Isotonic Calibration | 10 | [Specialized] | Probability Calibration | Large-calibration-set monotone recalibration when reliability diagrams are clearly non-sigmoidal |
| 57 | Conformal Prediction (split conformal) | 10 | [Specialized] | Uncertainty Quantification | Distribution-free prediction sets/intervals with finite-sample coverage for high-stakes decisions |

---

## Datasets

All loaders live in `utils/data_loader.py`. Real datasets are fetched through scikit-learn (with a deterministic offline fallback for California Housing). Synthetic datasets are generated with NumPy's `default_rng(RANDOM_STATE)`.

| Dataset | Used in | Size | Notes |
|---|---|---|---|
| Synthetic Credit Default | 01, 04, 10 | 6,000 × 12 | Mixed numeric/categorical, ~8% defaults, ~1.5% missing numeric values, realistic risk drivers |
| Synthetic Card Fraud | 05 | 12,000 × 12 | ~2.4% fraud, late-night/foreign/high-risk-category effects, missing device/distance values |
| California Housing | 01, 03, 10 | 20,640 × 8 | Regression target `MedHouseVal` ($100k); used for OLS/Ridge/Lasso/ElasticNet, KNN regression, conformal intervals |
| Breast Cancer Wisconsin | 02, 03, 07 | 569 × 30 | Binary benign/malignant target; NB, SVM, KNN/Radius and dimensionality methods |
| Synthetic Insurance Claims | 01 | 5,000 × 7 | Exposure, Poisson claim counts, zero-inflated Tweedie claim amounts |
| Synthetic Customer Segmentation | 06 | 1,600 × 2 | Five well-separated income/spending segments plus background noise |
| Synthetic Transaction Anomalies | 08 | 2,000 × 5 | 5% planted anomalies for unsupervised detection benchmarks |
| Synthetic Market Basket | 08 | 600 transactions × 18 items | Planted association rules (e.g., bread → milk, pasta → sauce) |
| Synthetic Daily Demand | 09 | 730 days | Trend, weekly/yearly seasonality, promo campaigns and temperature effect |

> **Label conventions:** Breast Cancer follows scikit-learn (`1 = benign`, `0 = malignant`); ROC/PR/F1 treat benign as the positive class. Credit/fraud targets use `1 = default/fraud`; anomaly targets use `1 = anomaly`.

---

## Benchmark snapshot

The numbers below are from a cached local verification run with `RANDOM_STATE = 42` and may vary slightly across library versions and hardware. They are regenerated automatically by each `pipeline.py` and by the Streamlit app.

| Module | Headline result (verification run) |
|---|---|
| 01 Linear & GLM | Logistic Regression ROC-AUC ≈ 0.806 on credit; Ridge/Lasso/ElasticNet R² ≈ 0.58 on California Housing |
| 02 Probabilistic & Margin | RBF SVM / Linear SVM ROC-AUC ≈ 0.995–0.996 on Breast Cancer; Gaussian NB ≈ 0.987 |
| 03 Instance & Neighbor | KNN Classifier ROC-AUC ≈ 0.993; Radius Neighbors ≈ 0.933; KNN Regressor R² ≈ 0.68 |
| 04 Trees & Bagging | Random Forest ROC-AUC ≈ 0.796; Extra Trees ≈ 0.782; single CART trees ≈ 0.735–0.746 |
| 05 Gradient Boosting | CatBoost / XGBoost / LightGBM / HistGBM all strong PR-AUC on ~2.4% fraud; best model explained with TreeSHAP |
| 06 Clustering | DBSCAN silhouette ≈ 0.824, HDBSCAN ≈ 0.820, K-Means/Fuzzy C-Means ≈ 0.778, GMM ≈ 0.735 |
| 07 Dimensionality | t-SNE ≈ 0.960 and Incremental / Kernel PCA ≈ 0.956 downstream accuracy; PCA / Truncated SVD / mutual-information selection ≈ 0.947; UMAP ≈ 0.921 |
| 08 Anomaly & Association | Isolation Forest / OCV / LOF / Elliptic Envelope ROC-AUC on planted anomalies; FP-Growth and Apriori produce matching rule sets |
| 09 Time Series | Prophet lowest RMSE ≈ 3.18 (R² ≈ 0.912) on the 90-day hold-out; ARIMA ≈ 11.9, LightGBM ≈ 13.3, SARIMAX ≈ 14.2, Holt-Winters ≈ 14.7 |
| 10 Calibration & Meta | Platt vs Isotonic Brier score comparison; conformal classification coverage near 90% (α=0.10); conformal regression coverage near 90% |

For exact numbers, run the pipelines or open the workbench.

---

## Testing & verification

This repository is designed to be verified end-to-end:

```bash
# 1. Compile-check every Python file
python -m compileall utils app.py 01_linear_and_glm_models ... 10_calibration_and_meta_ensembles

# 2. Run every benchmark (artifacts are written under artifacts/)
for d in [0-9][0-9]_*/; do echo "== $d"; python "$d/pipeline.py" || exit 1; done

# 3. Validate every notebook JSON
python - <<'PY'
import json, pathlib
for path in sorted(pathlib.Path('.').glob('[0-9][0-9]_*/notebook.ipynb')):
    nb = json.loads(path.read_text())
    assert nb['nbformat'] == 4
    print(path, len(nb['cells']), 'cells')
PY
```

Optional notebook execution (retrains each benchmark inside Jupyter):

```bash
for nb in [0-9][0-9]_*/notebook.ipynb; do jupyter nbconvert --to notebook --execute "$nb" --output /tmp/$(basename "$nb"); done
```

---

## Extending the foundry

1. Pick the next numbered folder, e.g. `11_survival_analysis/`.
2. Add `README.md`, `pipeline.py`, and `notebook.ipynb`.
3. Reuse `utils.data_loader`, `utils.metrics` and `utils.plotting`; define `load_data()`, `preprocess()`, `train_and_benchmark()`, `save_artifacts()`, `predict_live()` and `run_pipeline()`.
4. Write `metadata.json` with `benchmark`, `tradeoffs`, `default_model`, `primary_metric`, `input_schema` and `artifacts`.
5. Register the module in `MODULES` and `LIVE_MODELS` inside `app.py`.

If you add a loader or metric, export it in `utils/__init__.py` and document it in the matrix above.

---

## License

MIT. See [`LICENSE`](LICENSE). The repository is intended for educational and production-benchmarking use; validate every model and dataset choice against your own regulatory, security and fairness requirements.

---

<p align="center">
  <b>ML-Foundry</b> · classical statistics → modern tabular production ML<br>
  Companion deep-learning repository: <a href="../dl-foundry"><b>dl-foundry</b></a>
</p>
