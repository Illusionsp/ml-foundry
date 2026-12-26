# ML-Foundry

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-006ACC)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.5%2B-9ACD32)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-FFCC00)](https://catboost.ai/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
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
- [Benchmark methodology & caveats](#benchmark-methodology--caveats)
- [Testing & verification](#testing--verification)
- [Extending the foundry](#extending-the-foundry)
- [License](#license)

---

## Why ML-Foundry?

Most ML repositories stop at "fit a model and print accuracy". ML-Foundry is organized around the decisions a working ML engineer actually makes:

1. **Which algorithm family fits this problem?** A full matrix of 65 algorithm entries, each tagged by production role and task type.
2. **What is the objective, and what trade-off am I accepting?** Each README derives the loss/objective and compares training speed, inference latency, scalability, missing-value behavior, interpretability and key hyperparameters.
3. **Is the benchmark honest?** Imputers, scalers and encoders live inside `Pipeline` / `ColumnTransformer` objects fitted on training data only. Time-series splits are strictly chronological. Calibration and conformal sets use held-out calibration data.
4. **Can I inspect and run it?** Every module writes `benchmark.csv`, `models.joblib`, `metadata.json`, predictions and diagnostic plots. The Streamlit app reads those artifacts and offers a live prediction form for every module.

---

## Repository layout

```text
ml-foundry/
├── 01_linear_and_glm_models/          # OLS, Ridge, Lasso, ElasticNet, Huber, Logistic, Poisson & Tweedie GLM
├── 02_probabilistic_and_margin/       # Gaussian / Multinomial / Complement NB, Linear / RBF / Poly SVM, Gaussian Process
├── 03_instance_and_neighbor_models/   # KNN classification & regression, Radius Neighbors, KDE
├── 04_trees_and_bagging/              # CART (Gini / Entropy), Random Forest, Extra Trees
├── 05_gradient_boosting_production/   # [MODERN CORE] AdaBoost, GradientBoosting, HistGBM, XGBoost, LightGBM, CatBoost + SHAP
├── 06_clustering_and_segmentation/    # K-Means, MiniBatch, GMM, DBSCAN, HDBSCAN, Spectral, OPTICS, Hierarchical, Fuzzy C-Means
├── 07_dimensionality_and_manifolds/   # PCA, Incremental / Kernel PCA, Truncated SVD, FastICA, Factor Analysis, t-SNE, UMAP, Mutual Info
├── 08_anomaly_and_association/        # Isolation Forest, One-Class SVM, LOF, Elliptic Envelope, Apriori, FP-Growth
├── 09_time_series_forecasting/        # ARIMA, SARIMAX, Holt-Winters, Theta, Prophet, Lag-Feature LightGBM
├── 10_calibration_and_meta_ensembles/ # [MODERN CORE] Stacking, Voting, Platt / Isotonic, Conformal Prediction
├── utils/
│   ├── __init__.py
│   ├── clustering.py                  # Fuzzy C-Means estimator shared with module 06
│   ├── data_loader.py                 # Deterministic credit/fraud, housing, cancer, insurance, time-series, basket, clustering, anomaly loaders
│   ├── metrics.py                     # ROC-AUC, PR-AUC, F1, Brier, log-loss, RMSE, MAE, MAPE, R², silhouette, Davies-Bouldin
│   └── plotting.py                    # ROC/PR, reliability diagrams, SHAP summary, cluster, forecast, anomaly and residual visuals
├── app.py                             # Streamlit workbench: benchmarks, trade-offs, artifacts, live inference
├── tests/                             # pytest structure, utility, end-to-end and Streamlit AppTest suites
├── docs/screenshots/                  # Workbench screenshot embedded below
├── .github/workflows/ci.yml           # CI: compileall + pytest on Python 3.12
├── requirements.txt                   # Minimum runtime versions
├── requirements.lock.txt              # Exact verified environment freeze
├── requirements-dev.txt               # Runtime + pytest
├── pytest.ini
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
git clone https://github.com/Illusionsp/ml-foundry.git
cd ml-foundry

python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

For a **bit-for-bit reproducible environment**, install the exact versions from the verified lockfile instead:

```bash
pip install -r requirements.lock.txt
```

For tests and the Streamlit smoke test, install the developer extras:

```bash
pip install -r requirements-dev.txt
```

Optional: register the notebook kernel so Jupyter can find the environment:

```bash
python -m ipykernel install --user --name ml-foundry --display-name "ML-Foundry (.venv)"
```

> **Note on CatBoost / Prophet / UMAP installation time:** the first install compiles/downloads native wheels and can take several minutes. Everything is declared in `requirements.txt` and `requirements.lock.txt`; no hidden extra steps are required. The Streamlit workbench requires **Streamlit ≥ 1.69** (uses the current `width="stretch"` API instead of deprecated `use_container_width`).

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

![ML-Foundry Streamlit workbench](docs/screenshots/streamlit_workbench.png)

*The workbench showing a module's benchmark table, trade-off metadata and artifact downloads.*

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
| **[Specialized]** | Excellent when its assumptions or constraints match the problem, but not a universal default | Lasso (sparsity), Huber (outliers), Poisson/Tweedie GLM (counts/severity), Linear/Poly SVM, Complement NB, Gaussian Process, KDE, DBSCAN, HDBSCAN, Spectral clustering, OPTICS, Fuzzy C-Means, Kernel PCA, FastICA, Factor Analysis, t-SNE, UMAP, One-Class SVM, LOF, Elliptic Envelope, Apriori, Isotonic calibration, Conformal prediction |
| **[Foundational]** | Conceptual and statistical building block; often a baseline, a component of a larger method, or a transparency/teaching tool | OLS, Gaussian/Multinomial NB, KNN, Decision Trees, AdaBoost, classic GradientBoosting, Hierarchical clustering, ARIMA, Theta |

> These tags are engineering guidance, not claims that a method is "obsolete". A [Foundational] model is frequently the right choice for interpretability, auditing, tiny data or as a baseline.

---

## Master Algorithm Matrix

65 algorithm entries across ten modules. "Task Type" uses the primary task benchmarked in this repository; many methods support additional tasks.

| # | Algorithm | Folder | Production Status | Task Type | Best Real-World Use Case |
|---:|---|---|---|---|---|
| 1 | OLS Linear Regression | 01 | [Foundational] | Regression | Auditable baselines, effect estimation, econometrics, small/medium tabular regression |
| 2 | Ridge Regression (L2) | 01 | [Production Workhorse] | Regression | Correlated numeric features, high-dimensional regression, stable production baseline |
| 3 | Lasso Regression (L1) | 01 | [Specialized] | Regression | Sparse feature selection, interpretable signatures, wide but sparse feature sets |
| 4 | ElasticNet | 01 | [Production Workhorse] | Regression | Correlated feature groups where pure Lasso is unstable; omics, pricing, risk models |
| 5 | Huber Regression | 01 | [Specialized] | Robust Regression | Targets with outliers or heavy tails, corrupted labels, robust linear baselines |
| 6 | Logistic Regression | 01 | [Production Workhorse] | Binary Classification | Credit default, churn, clinical risk scores, regulated models needing log-odds explanations |
| 7 | Poisson GLM | 01 | [Specialized] | Count Regression | Insurance claim counts, web visits, demand counts, rate modelling with exposure |
| 8 | Tweedie GLM | 01 | [Specialized] | Non-negative Regression | Insurance claim severity / pure premium, zero-inflated spend, revenue modelling |
| 9 | Gaussian Naive Bayes | 02 | [Foundational] | Classification | Fast probabilistic baseline, text/tabular triage, streaming classification |
| 10 | Multinomial Naive Bayes | 02 | [Foundational] | Classification | Document/spam classification, bag-of-words and non-negative count features |
| 11 | Complement Naive Bayes | 02 | [Specialized] | Classification | Imbalanced text/count classification where Multinomial NB is biased |
| 12 | Linear SVM | 02 | [Specialized] | Classification | High-dimensional sparse classification (text, TF-IDF), large feature spaces |
| 13 | RBF SVM | 02 | [Production Workhorse] | Classification | Small/medium non-linear tabular classification, anomaly boundaries, medical diagnosis |
| 14 | Polynomial SVM | 02 | [Specialized] | Classification | Explicit feature-interaction boundaries in low/medium-dimensional data |
| 15 | Gaussian Process Classifier | 02 | [Specialized] | Probabilistic Classification | Small/medium data needing Bayesian uncertainty and learned kernel length-scales |
| 16 | KNN Classifier | 03 | [Foundational] | Classification | Small-data similarity search, recommendation-style lookups, interpretable neighbour explanations |
| 17 | KNN Regressor | 03 | [Foundational] | Regression | Local imputation, spatial/temporal interpolation, small/medium non-parametric regression |
| 18 | Radius Neighbors | 03 | [Specialized] | Classification | Density-varying local classification, novelty rejection, spatial neighbourhoods |
| 19 | Kernel Density Estimation (KDE) | 03 | [Specialized] | Density Estimation | Novelty/outlier scoring, low-dimensional density visualization, bandwidth-controlled smoothing |
| 20 | Decision Tree (CART, Gini) | 04 | [Foundational] | Classification / Regression | Human-readable rule extraction, credit policy rules, model auditing |
| 21 | Decision Tree (CART, Entropy) | 04 | [Foundational] | Classification / Regression | Information-gain splitting for rule lists and probability-oriented trees |
| 22 | Random Forest | 04 | [Production Workhorse] | Classification / Regression | Strong low-tuning tabular baseline, credit/fraud screening, feature importance |
| 23 | Extra Trees | 04 | [Production Workhorse] | Classification / Regression | Fast, lower-variance forests on noisy tabular data; high-throughput training |
| 24 | AdaBoost | 05 | [Foundational] | Classification | Clean low-noise binary problems, shallow-stump ensembles, boosting pedagogy |
| 25 | GradientBoosting (classic GBM) | 05 | [Foundational] | Classification / Regression | Textbook gradient-boosting baseline with exact splits, small/medium tabular datasets |
| 26 | HistGradientBoosting (GBM) | 05 | [Production Workhorse] | Classification / Regression | Scikit-learn-native large tabular datasets, missing values, low-latency CPU serving |
| 27 | XGBoost | 05 | [Production Workhorse] | Classification / Regression | Kaggle-grade tabular accuracy, fraud/risk, GPU and distributed production pipelines |
| 28 | LightGBM | 05 | [Production Workhorse] | Classification / Regression | Very large datasets, low-latency serving, global multi-series forecasting |
| 29 | CatBoost | 05 | [Production Workhorse] | Classification / Regression | Datasets rich in categorical features, calibrated-like probabilities, minimal tuning |
| 30 | SHAP / TreeSHAP | 05 | [Specialized] | Explainability | Global and local attribution for tree ensembles, model risk review, stakeholder explanations |
| 31 | K-Means | 06 | [Production Workhorse] | Clustering | Customer/market segmentation, vector quantization, centroid-based profiling |
| 32 | MiniBatch K-Means | 06 | [Production Workhorse] | Clustering | Streaming or million-row segmentation, online cluster updates |
| 33 | Gaussian Mixture Model (GMM) | 06 | [Production Workhorse] | Clustering / Density | Soft membership segmentation, density estimation, elliptical cluster modelling |
| 34 | DBSCAN | 06 | [Specialized] | Clustering | Arbitrary-shaped clusters with explicit noise, geospatial hotspots, fraud rings |
| 35 | HDBSCAN | 06 | [Specialized] | Clustering | Variable-density clusters without hand-tuning `eps`, exploratory analytics |
| 36 | Spectral Clustering | 06 | [Specialized] | Clustering | Non-convex graph-cut clusters, community detection, small/medium manifold-shaped groups |
| 37 | OPTICS | 06 | [Specialized] | Clustering | Variable-density clustering and reachability diagnostics without a fixed `eps` |
| 38 | Agglomerative (Hierarchical) | 06 | [Foundational] | Clustering | Taxonomy/dendrogram building, small/medium datasets needing multi-level structure |
| 39 | Fuzzy C-Means | 06 | [Specialized] | Clustering | Overlapping segments, soft customer memberships, medical image/tissue segmentation |
| 40 | PCA | 07 | [Production Workhorse] | Dimensionality Reduction | Compression, decorrelation, noise reduction, visualization and downstream linear models |
| 41 | Incremental PCA | 07 | [Production Workhorse] | Dimensionality Reduction | Out-of-core / streaming dimensionality reduction on datasets that do not fit in RAM |
| 42 | Kernel PCA | 07 | [Specialized] | Dimensionality Reduction | Non-linear structure in small/medium datasets where linear PCA underfits |
| 43 | Truncated SVD | 07 | [Production Workhorse] | Dimensionality Reduction | Sparse text/TF-IDF and recommendation matrices; latent semantic analysis |
| 44 | FastICA | 07 | [Specialized] | Latent Factor / ICA | Blind source separation, artifact removal, EEG/audio and mixed-signal decomposition |
| 45 | Factor Analysis | 07 | [Specialized] | Latent Factor Model | Shared latent traits plus feature-specific noise; psychometrics and correlated biomarker surveys |
| 46 | t-SNE | 07 | [Specialized] | Visualization / Manifold Learning | 2-D exploratory visualization of high-dimensional clusters (not a production feature transform) |
| 47 | UMAP | 07 | [Specialized] | Manifold Learning / Visualization | Fast 2-D visualization and neighbourhood-preserving features with out-of-sample `transform` |
| 48 | Mutual Information Selection | 07 | [Production Workhorse] | Feature Selection | Non-linear univariate feature screening before models or as an interpretable filter |
| 49 | Isolation Forest | 08 | [Production Workhorse] | Anomaly Detection | Fraud/abuse triage, telemetry and transaction anomalies at scale |
| 50 | One-Class SVM | 08 | [Specialized] | Anomaly Detection | Small/medium one-class boundaries, novelty detection with kernel flexibility |
| 51 | Local Outlier Factor (LOF) | 08 | [Specialized] | Anomaly Detection | Local-density anomalies where global thresholds fail; novelty scoring |
| 52 | Elliptic Envelope | 08 | [Specialized] | Anomaly Detection | Gaussian/elliptical inlier distributions, robust covariance and Mahalanobis auditing |
| 53 | Apriori | 08 | [Foundational] | Association Rule Mining | Basket analysis, cross-sell rules, small/medium transaction catalogues |
| 54 | FP-Growth | 08 | [Production Workhorse] | Association Rule Mining | Large sparse transaction baskets, scalable frequent-itemset and rule mining |
| 55 | ARIMA | 09 | [Foundational] | Time-Series Forecasting | Univariate stationary/trending series, baseline demand and econometric forecasts |
| 56 | SARIMAX | 09 | [Production Workhorse] | Time-Series Forecasting | Seasonal series with exogenous drivers (promotions, weather, price) |
| 57 | Holt-Winters Exponential Smoothing | 09 | [Production Workhorse] | Time-Series Forecasting | Many short/medium seasonal SKU or demand series needing fast, interpretable forecasts |
| 58 | Theta Method | 09 | [Foundational] | Time-Series Forecasting | Fast accuracy-per-compute baseline across many series without exogenous drivers |
| 59 | Prophet | 09 | [Production Workhorse] | Time-Series Forecasting | Business series with holidays, changepoints, weekly/yearly seasonality and regressors |
| 60 | Lag-Feature LightGBM | 09 | [Production Workhorse] | Time-Series Forecasting | Global multi-series demand forecasting with lags, rolling statistics and exogenous features |
| 61 | Stacking Classifier | 10 | [Production Workhorse] | Meta-Ensemble Classification | Combining heterogeneous tabular models when accuracy matters most and latency budget allows |
| 62 | Soft Voting Classifier | 10 | [Production Workhorse] | Ensemble Classification | Robust ensemble baseline with independent, well-calibrated base learners |
| 63 | Platt Scaling (sigmoid calibration) | 10 | [Production Workhorse] | Probability Calibration | Making SVM/boosting scores usable as probabilities for pricing, risk and decision thresholds |
| 64 | Isotonic Calibration | 10 | [Specialized] | Probability Calibration | Large-calibration-set monotone recalibration when reliability diagrams are clearly non-sigmoidal |
| 65 | Conformal Prediction (split conformal) | 10 | [Specialized] | Uncertainty Quantification | Distribution-free prediction sets/intervals with finite-sample coverage for high-stakes decisions |

---

## Datasets

All loaders live in `utils/data_loader.py`. Real datasets are fetched through scikit-learn (with a deterministic offline fallback for California Housing). Synthetic datasets are generated with NumPy's `default_rng(RANDOM_STATE)`.

| Dataset | Used in | Size | Notes |
|---|---|---|---|
| Synthetic Credit Default | 01, 04, 10 | 6,000 × 12 | Mixed numeric/categorical, ~8% defaults, ~1.5% missing numeric values, realistic risk drivers |
| Synthetic Card Fraud | 05 | 12,000 × 12 | ~2.4% fraud, late-night/foreign/high-risk-category effects, missing device/distance values |
| California Housing | 01, 03, 10 | 20,640 × 8 | Regression target `MedHouseVal` ($100k); used for OLS/Ridge/Lasso/ElasticNet/Huber, KNN regression, conformal intervals |
| Breast Cancer Wisconsin | 02, 03, 07 | 569 × 30 | Binary benign/malignant target; NB, SVM, Gaussian process, KNN/Radius and dimensionality methods |
| Synthetic Insurance Claims | 01 | 5,000 × 7 | Exposure, Poisson claim counts, zero-inflated Tweedie claim amounts |
| Synthetic Customer Segmentation | 06 | 1,600 × 2 | Five well-separated income/spending segments plus background noise |
| Synthetic Transaction Anomalies | 08 | 2,000 × 5 | 5% planted anomalies for unsupervised detection benchmarks |
| Synthetic Market Basket | 08 | 600 transactions × 18 items | Planted association rules (e.g., bread → milk, pasta → sauce) |
| Synthetic Daily Demand | 09 | 730 days | Trend, weekly/yearly seasonality, promo campaigns and temperature effect |

> **Label conventions:** Breast Cancer follows scikit-learn (`1 = benign`, `0 = malignant`); ROC/PR/F1 treat benign as the positive class. Credit/fraud targets use `1 = default/fraud`; anomaly targets use `1 = anomaly`.

---

## Benchmark snapshot

The numbers below are from a local verification run with `RANDOM_STATE = 42` and may vary slightly across library versions and hardware. They are regenerated automatically by each `pipeline.py` and by the Streamlit app.

| Module | Headline result (verification run) |
|---|---|
| 01 Linear & GLM | Logistic Regression ROC-AUC ≈ 0.806 and PR-AUC ≈ 0.304 on credit; Ridge/Lasso/ElasticNet R² ≈ 0.58 on California Housing, Huber R² ≈ 0.561 with lower MAE ≈ 0.516 |
| 02 Probabilistic & Margin | Linear SVM ROC-AUC ≈ 0.996, RBF SVM ≈ 0.995, Gaussian Process Classifier ≈ 0.993, Gaussian NB ≈ 0.987 on Breast Cancer |
| 03 Instance & Neighbor | KNN Classifier ROC-AUC ≈ 0.993; Radius Neighbors ≈ 0.933; KNN Regressor R² ≈ 0.68 |
| 04 Trees & Bagging | Random Forest ROC-AUC ≈ 0.796; Extra Trees ≈ 0.782; single CART trees ≈ 0.735–0.746 |
| 05 Gradient Boosting | CatBoost PR-AUC ≈ 0.999 / ROC-AUC ≈ 1.000; XGBoost/LightGBM/HistGBM/AdaBoost strong; classic unweighted GradientBoosting PR-AUC ≈ 0.983; best model explained with TreeSHAP |
| 06 Clustering | OPTICS silhouette ≈ 0.849 (with ~27% noise); DBSCAN ≈ 0.824, HDBSCAN ≈ 0.820; K-Means/Fuzzy C-Means ≈ 0.778, Spectral ≈ 0.773, Agglomerative ≈ 0.758, GMM ≈ 0.735 |
| 07 Dimensionality | FastICA and Factor Analysis ≈ 0.965 downstream accuracy; t-SNE ≈ 0.960; Incremental / Kernel PCA ≈ 0.956; PCA / Truncated SVD / mutual-information selection ≈ 0.947; UMAP ≈ 0.921 |
| 08 Anomaly & Association | Isolation Forest / OC-SVM / LOF / Elliptic Envelope ROC-AUC on planted anomalies; FP-Growth and Apriori produce matching rule sets |
| 09 Time Series | Prophet lowest RMSE ≈ 3.18 (R² ≈ 0.912) on the 90-day hold-out; Theta ≈ 10.9, ARIMA ≈ 11.9, LightGBM ≈ 13.3, SARIMAX ≈ 14.2, Holt-Winters ≈ 14.7 |
| 10 Calibration & Meta | Platt vs Isotonic Brier score comparison; conformal classification coverage near 90% (α=0.10); conformal regression coverage near 90% |

For exact numbers, run the pipelines or open the workbench.

---

## Benchmark methodology & caveats

Read these before quoting a table row in a slide or a model-selection memo:

- **Purpose and datasets.** Most datasets are deterministic synthetic generators designed to expose algorithmic behaviour (class imbalance, outliers, nonlinear boundaries, seasonality). They are not substitutes for external validation on real production data; California Housing and Breast Cancer are fetched through scikit-learn (with deterministic offline fallbacks where applicable).
- **Single held-out split.** Each module holds out one test split (stratified where classification, chronological for time series) with `RANDOM_STATE = 42`. There is no repeated nested cross-validation, so small differences between algorithms (especially with few positive cases) are within sampling noise.
- **No test-set tuning.** Preprocessing, imputation, encoding, calibration and conformal quantiles live inside pipelines and are fitted on training/calibration data only. Hyperparameters are fixed in code for comparability, not tuned per algorithm — a production bake-off should tune each family with identical CV budgets.
- **Metrics are task-specific.** PR-AUC is primary for the ~2.4% fraud data because ROC-AUC is optimistic at that base rate; RMSE is primary for forecasting; silhouette/Davies–Bouldin/Calinski–Harabasz are internal clustering criteria and do not measure business usefulness. Threshold-based metrics use 0.5 unless stated.
- **Class weighting distorts probability calibration.** Balanced XGBoost/LightGBM/CatBoost/Logistic outputs are ranking-oriented; use module 10 calibration before interpreting scores as real-world event probabilities.
- **Clustering metric caveats.** Silhouette ignores noise points, so OPTICS's high silhouette here coexists with ~27% of points labelled noise. Always read `noise_fraction`, cluster counts, and ground-truth ARI diagnostics together.
- **Transductive and approximate methods.** t-SNE has no out-of-sample transform and is scored via training-embedding CV; OPTICS/Spectral/HDBSCAN have no native `predict`; FastICA component sign/order is arbitrary; Factor Analysis is linear-Gaussian. These limitations matter more than tiny leaderboard gaps.
- **Timing is hardware- and thread-dependent.** `fit_time_s` and `predict_time_s` include differences from BLAS, LightGBM/XGBoost thread pools, and warm caches. Treat them as order-of-magnitude guidance, not SLA guarantees.
- **Dependency drift.** Exact results vary across scikit-learn, XGBoost, LightGBM, CatBoost, statsmodels, Prophet and UMAP versions. Use `requirements.lock.txt` and the CI workflow to reproduce the verification environment; regenerate benchmarks after dependency upgrades.

---

## Testing & verification

This repository is designed to be verified end-to-end locally and in CI:

```bash
# Install runtime + test dependencies
pip install -r requirements-dev.txt

# 1. Compile-check every Python source
python -m compileall -q utils app.py [0-9][0-9]_*/pipeline.py

# 2. Run the test suite (structure, metrics, data loaders, end-to-end
#    pipelines with artifact checks, and Streamlit AppTest smoke coverage)
pytest -q

# 3. Run every benchmark manually (artifacts written under artifacts/)
for d in [0-9][0-9]_*/; do echo "== $d"; python "$d/pipeline.py" || exit 1; done

# 4. Validate every notebook JSON
python - <<'PY'
import json, pathlib
for path in sorted(pathlib.Path('.').glob('[0-9][0-9]_*/notebook.ipynb')):
    nb = json.loads(path.read_text())
    assert nb['nbformat'] == 4
    print(path, len(nb['cells']), 'cells')
PY
```

The GitHub Actions workflow in `.github/workflows/ci.yml` runs `compileall` and `pytest` on Python 3.12 for every push to `main` and every pull request.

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
