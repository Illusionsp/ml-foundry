# ML-Foundry

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-006ACC)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.5%2B-9ACD32)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-FFCC00)](https://catboost.ai/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B%20(optional)-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)

**A production-minded benchmark repository for classical statistical learning through modern tabular ML and deep learning:** linear and generalized linear models, probabilistic and margin classifiers, instance-based learners, trees and bagging, gradient boosting with SHAP, clustering, dimensionality reduction, anomaly detection, association rules, forecasting, probability calibration, conformal prediction, neural networks, generative models and reinforcement learning.

Every folder is a self-contained mini-project with a mathematical README, a typed and reproducible `pipeline.py`, and an executable `notebook.ipynb`. All eleven modules share the same `utils/` layer and feed one interactive Streamlit workbench. TensorFlow/Keras is an optional dependency used only by module 11.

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
- [Hands-On Machine Learning coverage map](#hands-on-machine-learning-coverage-map)
- [Datasets](#datasets)
- [Benchmark snapshot](#benchmark-snapshot)
- [Benchmark methodology & caveats](#benchmark-methodology--caveats)
- [Testing & verification](#testing--verification)
- [Extending the foundry](#extending-the-foundry)
- [License](#license)

---

## Why ML-Foundry?

Most ML repositories stop at "fit a model and print accuracy". ML-Foundry is organized around the decisions a working ML engineer actually makes:

1. **Which algorithm family fits this problem?** A full matrix of **106 algorithm entries across 11 modules** (93 classical/statistical entries + 13 deep-learning/RL entries), each tagged by production role and task type. The coverage follows *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* and extends it with production-oriented tools such as SHAP, conformal prediction and meta-ensembles.
2. **What is the objective, and what trade-off am I accepting?** Each README derives the loss/objective and compares training speed, inference latency, scalability, missing-value behavior, interpretability and key hyperparameters.
3. **Is the benchmark honest?** Imputers, scalers and encoders live inside `Pipeline` / `ColumnTransformer` objects fitted on training data only. Time-series splits are strictly chronological. Calibration and conformal sets use held-out calibration data. Neural networks use fixed seeds and task-appropriate splits.
4. **Can I inspect and run it?** Every module writes `benchmark.csv`, `models.joblib`, `metadata.json`, predictions and diagnostic plots. The Streamlit app reads those artifacts and offers a live prediction form for every module with a live-capable model.

---

## Repository layout

```text
ml-foundry/
├── 01_linear_and_glm_models/          # OLS, Polynomial, Ridge, Lasso, ElasticNet, Huber, SGD, Bayesian Ridge, ARD, Quantile, Logistic, SGD Classifier, Softmax, Poisson, Tweedie
├── 02_probabilistic_and_margin/       # Gaussian / Multinomial / Complement NB, LDA / QDA, Linear / RBF / Poly SVM, Gaussian Process, LinearSVR, SVR-RBF
├── 03_instance_and_neighbor_models/   # KNN classification & regression, Radius Neighbors, KDE
├── 04_trees_and_bagging/              # CART (Gini), Bagging, Pasting, Random Patches, Random Subspaces, Random Forest, Extra Trees
├── 05_gradient_boosting_production/   # [MODERN CORE] AdaBoost, GradientBoosting, HistGBM, XGBoost, LightGBM, CatBoost + SHAP
├── 06_clustering_and_segmentation/    # K-Means, MiniBatch, GMM, Bayesian GMM, MeanShift, BIRCH, Affinity Propagation, DBSCAN, HDBSCAN, Spectral, OPTICS, Agglomerative, Fuzzy C-Means
├── 07_dimensionality_and_manifolds/   # PCA, Incremental / Kernel PCA, Truncated SVD, FastICA, Factor Analysis, NMF, PLS, Isomap, LLE, Classical MDS, Gaussian RP, t-SNE, UMAP, Mutual Info
├── 08_anomaly_and_association/        # Isolation Forest, One-Class SVM, LOF, Elliptic Envelope, Apriori, FP-Growth
├── 09_time_series_forecasting/        # ARIMA, SARIMAX, Holt-Winters, Theta, Croston, Prophet, Lag-Feature LightGBM
├── 10_calibration_and_meta_ensembles/ # [MODERN CORE] Stacking, Soft / Hard Voting, Platt / Isotonic / Beta, Conformal Prediction, CQR
├── 11_deep_learning_and_rl/           # [OPTIONAL TF/KERAS] MLP Classifier / Regressor, CNN, Residual CNN, SimpleRNN, LSTM, GRU, Transformer, Autoencoder, VAE, GAN, Q-Learning, DQN
├── utils/
│   ├── __init__.py
│   ├── clustering.py                  # Fuzzy C-Means estimator shared with module 06
│   ├── data_loader.py                 # Deterministic credit/fraud, housing, cancer, iris, digits, sequence, GAN, insurance, time-series, basket, clustering, anomaly loaders
│   ├── estimators.py                  # SMQuantileRegressor, PLSRegressionTransformer, BetaCalibratedClassifier
│   ├── metrics.py                     # Binary + multiclass ROC-AUC, PR-AUC, F1, Brier, log-loss, RMSE, MAE, MAPE, R², silhouette, Davies-Bouldin
│   └── plotting.py                    # ROC/PR, reliability diagrams, SHAP summary, cluster, forecast, anomaly and residual visuals
├── app.py                             # Streamlit workbench: benchmarks, trade-offs, artifacts, live inference
├── tests/                             # pytest structure, utility, end-to-end and Streamlit AppTest suites
├── docs/screenshots/                  # Workbench screenshot embedded below
├── .github/workflows/ci.yml           # CI: compileall + pytest on Python 3.12 (optional TF test skipped unless installed)
├── requirements.txt                   # Minimum runtime versions
├── requirements-dl.txt                # Optional TensorFlow/Keras stack for module 11
├── requirements.lock.txt              # Exact verified classical environment freeze
├── requirements-dev.txt               # Runtime + pytest
├── pytest.ini
├── .gitignore
└── README.md
```

Every numbered folder contains exactly three files:

| File | Purpose |
|---|---|
| `README.md` | Mathematical intuition, objective/loss, production tags, trade-off table, benchmark design, run instructions |
| `pipeline.py` | `load_data()`, `preprocess()` (where applicable), `train_and_benchmark()`, `save_artifacts()`, `predict_live()`, `run_pipeline()`, `main()`; `RANDOM_STATE = 42` |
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

Module 11 (deep learning & reinforcement learning) uses TensorFlow/Keras. It is **not** required for the other ten modules, the test suite structure, or importing/using the Streamlit workbench; TensorFlow imports are lazy. To run module 11, install the optional extra:

```bash
pip install -r requirements-dl.txt
```

Optional: register the notebook kernel so Jupyter can find the environment:

```bash
python -m ipykernel install --user --name ml-foundry --display-name "ML-Foundry (.venv)"
```

> **Note on CatBoost / Prophet / UMAP / TensorFlow installation time:** the first install compiles/downloads native wheels and can take several minutes; TensorFlow is a large optional package. Everything is declared in `requirements.txt`, `requirements-dl.txt` and `requirements.lock.txt`; no hidden extra steps are required. The Streamlit workbench requires **Streamlit ≥ 1.69** (uses the current `width="stretch"` API instead of deprecated `use_container_width`).

---

## Quickstart

Run any module's benchmark directly:

```bash
python 01_linear_and_glm_models/pipeline.py
python 05_gradient_boosting_production/pipeline.py
python 10_calibration_and_meta_ensembles/pipeline.py
# module 11 needs the optional TensorFlow stack:
python 11_deep_learning_and_rl/pipeline.py
```

Each run prints a formatted comparison table and writes artifacts to:

```text
artifacts/<module_name>/
├── benchmark.csv
├── models.joblib
├── metadata.json
├── predictions.csv            # where applicable
├── feature_importance.csv     # 04
├── shap_importance.csv        # 05
├── cluster_labels.csv         # 06
├── mutual_info_scores.csv     # 07
├── rules_apriori.csv          # 08
├── rules_fpgrowth.csv         # 08
├── forecasts.csv              # 09
├── conformal_results.csv      # 10
└── plots/*.png
```

`artifacts/` is git-ignored because model binaries are large and fully reproducible. The app regenerates missing artifacts on demand.

Run a notebook:

```bash
jupyter lab 11_deep_learning_and_rl/notebook.ipynb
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

- **Select any of the 11 modules** from the sidebar, including the optional deep-learning module.
- **View algorithm trade-offs** (training speed, latency, scalability, missing-value handling, interpretability, key hyperparameters).
- **Inspect benchmark metrics** as a sortable table and an interactive Plotly chart, with CSV/JSON downloads.
- **Explore diagnostics**: ROC/PR curves, calibration reliability diagrams, SHAP summary plots, cluster projections, forecast plots, conformal set charts, training curves, reconstructions and RL curves.
- **Run live inference** using the module's default model or another compatible fitted model. Forms are generated from each pipeline's `input_schema`, and live predictions call the module's `predict_live()` function.
- **Rebuild** the selected module from scratch with one click.

If artifacts are absent, the app automatically runs that module's pipeline (first load can take a few seconds to a couple of minutes for the boosting and time-series modules; module 11 also needs TensorFlow and takes roughly 100 seconds on CPU). Module 11 live inference is available only for the MLP Classifier and requires the optional TensorFlow stack on the machine serving the app.

---

## Reproducibility & anti-leakage contract

| Concern | How ML-Foundry handles it |
|---|---|
| Randomness | `RANDOM_STATE = 42` in `utils/data_loader.py`, imported by every pipeline; all splits, models, samplers and t-SNE/UMAP runs are seeded; TensorFlow/NumPy/Python seeds are set in module 11 |
| Preprocessing leakage | Imputers, scalers, one-hot encoders and feature selectors live inside `Pipeline` / `ColumnTransformer`; the pipeline is fitted on training data only |
| Imbalanced classification | `class_weight="balanced"` / `balanced_subsample`, XGBoost `scale_pos_weight`, CatBoost `auto_class_weights="Balanced"`; PR-AUC is the primary fraud metric |
| Time leakage | Module 09 uses a chronological 640/90-day split; recursive LightGBM forecasts use only past values at each step |
| Calibration & conformal honesty | Calibrators use cross-validation on train; conformal sets/intervals use a separate calibration split and finite-sample quantile `ceil((n+1)(1-alpha))/n` |
| Transductive methods | t-SNE and Classical MDS have no out-of-sample `transform`; their downstream score is 5-fold CV on the training embedding and this limitation is stated in metadata/README |
| Deep-learning isolation | TensorFlow/Keras is optional and imported lazily inside module 11 (`_import_tf`); all other modules, tests and app startup work without it |
| Deep-learning task honesty | Module 11 uses small CPU-friendly architectures and task-specific splits; its metrics are only comparable within the same task/dataset, and training is stochastic despite seeding |
| Reproducible outputs | `save_artifacts()` writes machine-readable `benchmark.csv` and `metadata.json` alongside fitted models |
| Library versions | `requirements.txt` pins minimum versions; benchmark tables include measured fit/predict times for the current machine |

---

## Production status taxonomy

| Tag | Meaning | Typical examples |
|---|---|---|
| **[Production Workhorse]** | Default candidate for real systems: strong accuracy/latency/scalability balance, supported tooling, mature operational patterns | Ridge, ElasticNet, Logistic Regression, Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost, HistGradientBoosting, K-Means, GMM, Isolation Forest, FP-Growth, Prophet, Stacking, MLP Classifier, CNN, LSTM, GRU, Transformer Encoder |
| **[Specialized]** | Excellent when its assumptions or constraints match the problem, but not a universal default | Lasso (sparsity), Huber (outliers), SGD models, Bayesian Ridge, ARD, Quantile regression, Poisson/Tweedie GLM (counts/severity), Linear/Poly SVM, Complement NB, Gaussian Process, LinearSVR/SVR, Bagging sampling variants, KDE, Bayesian GMM, MeanShift, BIRCH, Affinity Propagation, DBSCAN, HDBSCAN, Spectral clustering, OPTICS, Fuzzy C-Means, Kernel PCA, FastICA, Factor Analysis, NMF, PLS, Classical MDS, Gaussian Random Projection, Isomap, LLE, t-SNE, UMAP, One-Class SVM, LOF, Elliptic Envelope, Apriori, Isotonic/Beta calibration, Hard voting, Conformal prediction, CQR, MLP Regressor, Residual CNN, Autoencoder, VAE, GAN, DQN |
| **[Foundational]** | Conceptual and statistical building block; often a baseline, a component of a larger method, or a transparency/teaching tool | OLS, Polynomial/Softmax Regression, Gaussian/Multinomial NB, LDA/QDA, KNN, Decision Tree, AdaBoost, classic GradientBoosting, Hierarchical clustering, ARIMA, Theta, SimpleRNN, Tabular Q-Learning |

> These tags are engineering guidance, not claims that a method is "obsolete". A [Foundational] model is frequently the right choice for interpretability, auditing, tiny data or as a baseline.

---

## Master Algorithm Matrix

**106 algorithm entries across eleven modules** (93 classical/statistical entries in modules 01–10 + 13 deep-learning/RL entries in module 11). "Task Type" uses the primary task benchmarked in this repository; many methods support additional tasks.

| # | Algorithm | Folder | Production Status | Task Type | Best Real-World Use Case |
|---:|---|---|---|---|---|
| 1 | OLS Linear Regression | 01 | [Foundational] | Regression | Auditable baselines, effect estimation, econometrics, small/medium tabular regression |
| 2 | Polynomial Regression | 01 | [Foundational] | Regression | Low-cost non-linear feature expansion with interactions and curvature for tabular regression |
| 3 | Ridge Regression (L2) | 01 | [Production Workhorse] | Regression | Correlated numeric features, high-dimensional regression, stable production baseline |
| 4 | Lasso Regression (L1) | 01 | [Specialized] | Regression | Sparse feature selection, interpretable signatures, wide but sparse feature sets |
| 5 | ElasticNet | 01 | [Production Workhorse] | Regression | Correlated feature groups where pure Lasso is unstable; omics, pricing, risk models |
| 6 | Huber Regression | 01 | [Specialized] | Robust Regression | Targets with outliers or heavy tails, corrupted labels, robust linear baselines |
| 7 | SGD Regressor | 01 | [Specialized] | Regression / Online Learning | Streaming or out-of-core regression with `partial_fit`, very large datasets |
| 8 | Bayesian Ridge Regression | 01 | [Specialized] | Regression | Probabilistic linear regression with evidence-tuned regularisation and predictive uncertainty |
| 9 | ARD Regression | 01 | [Specialized] | Regression / Feature Selection | Automatic relevance determination (sparse Bayesian linear model) for correlated high-dimensional features |
| 10 | Quantile Regression | 01 | [Specialized] | Conditional Quantile Regression | Median/tail conditional quantiles, robust linear regression and linear prediction intervals |
| 11 | Logistic Regression | 01 | [Production Workhorse] | Binary Classification | Credit default, churn, clinical risk scores, regulated models needing log-odds explanations |
| 12 | SGD Classifier | 01 | [Specialized] | Binary Classification / Online Learning | Streaming large-scale linear classification and online model updates |
| 13 | Softmax Regression | 01 | [Foundational] | Multiclass Classification | Transparent multiclass baseline, mutually exclusive classes with interpretable per-class weights |
| 14 | Poisson GLM | 01 | [Specialized] | Count Regression | Insurance claim counts, web visits, demand counts, rate modelling with exposure |
| 15 | Tweedie GLM | 01 | [Specialized] | Non-negative Regression | Insurance claim severity / pure premium, zero-inflated spend, revenue modelling |
| 16 | Gaussian Naive Bayes | 02 | [Foundational] | Classification | Fast probabilistic baseline, text/tabular triage, streaming classification |
| 17 | Multinomial Naive Bayes | 02 | [Foundational] | Classification | Document/spam classification, bag-of-words and non-negative count features |
| 18 | Complement Naive Bayes | 02 | [Specialized] | Classification | Imbalanced text/count classification where Multinomial NB is biased |
| 19 | Linear Discriminant Analysis | 02 | [Foundational] | Classification | Fast closed-form linear classifier from class means and pooled covariance; also supervised dimensionality reduction |
| 20 | Quadratic Discriminant Analysis | 02 | [Foundational] | Classification | Class-specific covariance boundaries for low/medium-dimensional Gaussian classes |
| 21 | Linear SVM | 02 | [Specialized] | Classification | High-dimensional sparse classification (text, TF-IDF), large feature spaces |
| 22 | RBF SVM | 02 | [Production Workhorse] | Classification | Small/medium non-linear tabular classification, anomaly boundaries, medical diagnosis |
| 23 | Polynomial SVM | 02 | [Specialized] | Classification | Explicit feature-interaction boundaries in low/medium-dimensional data |
| 24 | Gaussian Process Classifier | 02 | [Specialized] | Probabilistic Classification | Small/medium data needing Bayesian uncertainty and learned kernel length-scales |
| 25 | LinearSVR | 02 | [Specialized] | Regression | Large sparse/high-dimensional regression with an ε-insensitive linear margin loss |
| 26 | SVR (RBF) | 02 | [Specialized] | Regression | Small/medium non-linear regression with kernel ε-tube robustness |
| 27 | KNN Classifier | 03 | [Foundational] | Classification | Small-data similarity search, recommendation-style lookups, interpretable neighbour explanations |
| 28 | KNN Regressor | 03 | [Foundational] | Regression | Local imputation, spatial/temporal interpolation, small/medium non-parametric regression |
| 29 | Radius Neighbors | 03 | [Specialized] | Classification | Density-varying local classification, novelty rejection, spatial neighbourhoods |
| 30 | Kernel Density Estimation (KDE) | 03 | [Specialized] | Density Estimation | Novelty/outlier scoring, low-dimensional density visualization, bandwidth-controlled smoothing |
| 31 | Decision Tree (CART, Gini) | 04 | [Foundational] | Classification / Regression | Human-readable rule extraction, credit policy rules, model auditing |
| 32 | Bagging Classifier | 04 | [Production Workhorse] | Ensemble Classification | Variance reduction by bootstrap aggregating high-variance base learners |
| 33 | Pasting Classifier | 04 | [Specialized] | Ensemble Classification | Bagging without replacement for large datasets or when duplicates are undesirable |
| 34 | Random Patches (Bagging) | 04 | [Specialized] | Ensemble Classification | Sampling both rows and features to decorrelate ensembles on wide datasets |
| 35 | Random Subspaces (Bagging) | 04 | [Specialized] | Ensemble Classification | Sampling features only, useful for very wide or correlated feature spaces |
| 36 | Random Forest | 04 | [Production Workhorse] | Classification / Regression | Strong low-tuning tabular baseline, credit/fraud screening, feature importance |
| 37 | Extra Trees | 04 | [Production Workhorse] | Classification / Regression | Fast, lower-variance forests on noisy tabular data; high-throughput training |
| 38 | AdaBoost | 05 | [Foundational] | Classification | Clean low-noise binary problems, shallow-stump ensembles, boosting pedagogy |
| 39 | GradientBoosting (classic GBM) | 05 | [Foundational] | Classification / Regression | Textbook gradient-boosting baseline with exact splits, small/medium tabular datasets |
| 40 | HistGradientBoosting (GBM) | 05 | [Production Workhorse] | Classification / Regression | Scikit-learn-native large tabular datasets, missing values, low-latency CPU serving |
| 41 | XGBoost | 05 | [Production Workhorse] | Classification / Regression | Kaggle-grade tabular accuracy, fraud/risk, GPU and distributed production pipelines |
| 42 | LightGBM | 05 | [Production Workhorse] | Classification / Regression | Very large datasets, low-latency serving, global multi-series forecasting |
| 43 | CatBoost | 05 | [Production Workhorse] | Classification / Regression | Datasets rich in categorical features, calibrated-like probabilities, minimal tuning |
| 44 | SHAP / TreeSHAP | 05 | [Specialized] | Explainability | Global and local attribution for tree ensembles, model risk review, stakeholder explanations |
| 45 | K-Means | 06 | [Production Workhorse] | Clustering | Customer/market segmentation, vector quantization, centroid-based profiling |
| 46 | MiniBatch K-Means | 06 | [Production Workhorse] | Clustering | Streaming or million-row segmentation, online cluster updates |
| 47 | Gaussian Mixture Model (GMM) | 06 | [Production Workhorse] | Clustering / Density | Soft membership segmentation, density estimation, elliptical cluster modelling |
| 48 | Bayesian Gaussian Mixture | 06 | [Specialized] | Clustering / Density | Automatic component pruning and soft responsibilities with a Dirichlet-process prior |
| 49 | MeanShift | 06 | [Specialized] | Clustering | Mode-seeking clustering without a fixed K; bandwidth controls neighbourhood scale |
| 50 | BIRCH | 06 | [Specialized] | Clustering | Single-pass CF-tree clustering for large/streaming datasets with bounded memory |
| 51 | Affinity Propagation | 06 | [Specialized] | Clustering | Exemplar-based clustering that selects real data points as centres without a fixed K |
| 52 | DBSCAN | 06 | [Specialized] | Clustering | Arbitrary-shaped clusters with explicit noise, geospatial hotspots, fraud rings |
| 53 | HDBSCAN | 06 | [Specialized] | Clustering | Variable-density clusters without hand-tuning `eps`, exploratory analytics |
| 54 | Spectral Clustering | 06 | [Specialized] | Clustering | Non-convex graph-cut clusters, community detection, small/medium manifold-shaped groups |
| 55 | OPTICS | 06 | [Specialized] | Clustering | Variable-density clustering and reachability diagnostics without a fixed `eps` |
| 56 | Agglomerative (Hierarchical) | 06 | [Foundational] | Clustering | Taxonomy/dendrogram building, small/medium datasets needing multi-level structure |
| 57 | Fuzzy C-Means | 06 | [Specialized] | Clustering | Overlapping segments, soft customer memberships, medical image/tissue segmentation |
| 58 | PCA | 07 | [Production Workhorse] | Dimensionality Reduction | Compression, decorrelation, noise reduction, visualization and downstream linear models |
| 59 | Incremental PCA | 07 | [Production Workhorse] | Dimensionality Reduction | Out-of-core / streaming dimensionality reduction on datasets that do not fit in RAM |
| 60 | Kernel PCA | 07 | [Specialized] | Dimensionality Reduction | Non-linear structure in small/medium datasets where linear PCA underfits |
| 61 | Truncated SVD | 07 | [Production Workhorse] | Dimensionality Reduction | Sparse text/TF-IDF and recommendation matrices; latent semantic analysis |
| 62 | FastICA | 07 | [Specialized] | Latent Factor / ICA | Blind source separation, artifact removal, EEG/audio and mixed-signal decomposition |
| 63 | Factor Analysis | 07 | [Specialized] | Latent Factor Model | Shared latent traits plus feature-specific noise; psychometrics and correlated biomarker surveys |
| 64 | Non-negative Matrix Factorization (NMF) | 07 | [Specialized] | Dimensionality Reduction | Parts-based additive decomposition of non-negative features (text counts, spectra, images, user-item data) |
| 65 | PLS Regression | 07 | [Specialized] | Supervised Dimensionality Reduction | Latent factors maximizing covariance with a target for p >> n and correlated feature blocks |
| 66 | Isomap | 07 | [Specialized] | Manifold Learning | Geodesic-distance unfolding of a global non-linear manifold on small/medium datasets |
| 67 | Locally Linear Embedding (LLE) | 07 | [Specialized] | Manifold Learning | Local neighbourhood reconstruction for non-linear manifold visualization and feature discovery |
| 68 | Classical MDS | 07 | [Specialized] | Dimensionality Reduction / Manifold Learning | Distance-matrix-preserving embeddings for arbitrary dissimilarities on small/medium datasets |
| 69 | Gaussian Random Projection | 07 | [Specialized] | Dimensionality Reduction | Very fast data-independent Johnson–Lindenstrauss projection for wide streaming features |
| 70 | t-SNE | 07 | [Specialized] | Visualization / Manifold Learning | 2-D exploratory visualization of high-dimensional clusters (not a production feature transform) |
| 71 | UMAP | 07 | [Specialized] | Manifold Learning / Visualization | Fast 2-D visualization and neighbourhood-preserving features with out-of-sample `transform` |
| 72 | Mutual Information Selection | 07 | [Production Workhorse] | Feature Selection | Non-linear univariate feature screening before models or as an interpretable filter |
| 73 | Isolation Forest | 08 | [Production Workhorse] | Anomaly Detection | Fraud/abuse triage, telemetry and transaction anomalies at scale |
| 74 | One-Class SVM | 08 | [Specialized] | Anomaly Detection | Small/medium one-class boundaries, novelty detection with kernel flexibility |
| 75 | Local Outlier Factor (LOF) | 08 | [Specialized] | Anomaly Detection | Local-density anomalies where global thresholds fail; novelty scoring |
| 76 | Elliptic Envelope | 08 | [Specialized] | Anomaly Detection | Gaussian/elliptical inlier distributions, robust covariance and Mahalanobis auditing |
| 77 | Apriori | 08 | [Foundational] | Association Rule Mining | Basket analysis, cross-sell rules, small/medium transaction catalogues |
| 78 | FP-Growth | 08 | [Production Workhorse] | Association Rule Mining | Large sparse transaction baskets, scalable frequent-itemset and rule mining |
| 79 | ARIMA | 09 | [Foundational] | Time-Series Forecasting | Univariate stationary/trending series, baseline demand and econometric forecasts |
| 80 | SARIMAX | 09 | [Production Workhorse] | Time-Series Forecasting | Seasonal series with exogenous drivers (promotions, weather, price) |
| 81 | Holt-Winters Exponential Smoothing | 09 | [Production Workhorse] | Time-Series Forecasting | Many short/medium seasonal SKU or demand series needing fast, interpretable forecasts |
| 82 | Theta Method | 09 | [Foundational] | Time-Series Forecasting | Fast accuracy-per-compute baseline across many series without exogenous drivers |
| 83 | Croston Method | 09 | [Specialized] | Intermittent-Demand Forecasting | Slow-moving spare-parts/SKU demand with many zeros, using separate demand-size and interval smoothing |
| 84 | Prophet | 09 | [Production Workhorse] | Time-Series Forecasting | Business series with holidays, changepoints, weekly/yearly seasonality and regressors |
| 85 | Lag-Feature LightGBM | 09 | [Production Workhorse] | Time-Series Forecasting | Global multi-series demand forecasting with lags, rolling statistics and exogenous features |
| 86 | Stacking Classifier | 10 | [Production Workhorse] | Meta-Ensemble Classification | Combining heterogeneous tabular models when accuracy matters most and latency budget allows |
| 87 | Soft Voting Classifier | 10 | [Production Workhorse] | Ensemble Classification | Robust ensemble baseline with independent, well-calibrated base learners |
| 88 | Hard Voting Classifier | 10 | [Specialized] | Ensemble Classification | Majority-vote combination of heterogeneous classifiers when only hard labels can be combined |
| 89 | Platt Scaling (sigmoid calibration) | 10 | [Production Workhorse] | Probability Calibration | Making SVM/boosting scores usable as probabilities for pricing, risk and decision thresholds |
| 90 | Isotonic Calibration | 10 | [Specialized] | Probability Calibration | Large-calibration-set monotone recalibration when reliability diagrams are clearly non-sigmoidal |
| 91 | Beta Calibration | 10 | [Specialized] | Probability Calibration | Flexible calibration from log-probability and log-complement features for miscalibrated scores |
| 92 | Conformal Prediction (split conformal) | 10 | [Specialized] | Uncertainty Quantification | Distribution-free prediction sets/intervals with finite-sample coverage for high-stakes decisions |
| 93 | CQR (Conformalized Quantile Regression) | 10 | [Specialized] | Uncertainty Quantification | Adaptive-width distribution-free regression intervals using conformalized lower/upper quantile models |
| 94 | MLP Classifier | 11 | [Production Workhorse] | Classification | Non-linear tabular/neural baseline when features are scaled and data is abundant |
| 95 | MLP Regressor | 11 | [Specialized] | Regression | Smooth non-linear regression on larger numeric datasets with standardized targets |
| 96 | Convolutional Neural Network (CNN) | 11 | [Production Workhorse] | Image Classification | Images, spectrograms and local spatial patterns with parameter-sharing convolutions |
| 97 | Residual CNN (ResNet-style) | 11 | [Specialized] | Image Classification | Deeper vision networks using skip connections to ease optimization |
| 98 | SimpleRNN | 11 | [Foundational] | Sequence Classification | Teaching baseline for sequential state recurrence and short-memory sequences |
| 99 | LSTM | 11 | [Production Workhorse] | Sequence Classification | Long-range sequence modelling with gated memory cells |
| 100 | GRU | 11 | [Production Workhorse] | Sequence Classification | Lighter gated sequence model with LSTM-like accuracy and fewer parameters |
| 101 | Transformer Encoder | 11 | [Production Workhorse] | Sequence Classification | Parallel self-attention for text/sequence tasks with positional encoding |
| 102 | Autoencoder | 11 | [Specialized] | Representation Learning | Compression, denoising, latent features and reconstruction-error anomaly detection |
| 103 | Variational Autoencoder (VAE) | 11 | [Specialized] | Generative Representation Learning | Smooth latent-variable generation, interpolation and probabilistic encoders |
| 104 | Generative Adversarial Network (GAN) | 11 | [Specialized] | Generative Modeling | Sharp sample generation via adversarial training when stable training can be managed |
| 105 | Tabular Q-Learning | 11 | [Foundational] | Reinforcement Learning | Exact interpretable control in small discrete state/action environments |
| 106 | Deep Q-Network (DQN) | 11 | [Specialized] | Reinforcement Learning | Neural Q-learning for high-dimensional/continuous-state control with replay and target networks |

---

## Hands-On Machine Learning coverage map

This repository is aligned with *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (Aurélien Géron), while adding production-oriented extensions (SHAP, conformal prediction, beta calibration, extra clustering/manifold methods, UMAP, and RL baselines).

| Book chapter | Where it is covered in ML-Foundry |
|---|---|
| Ch 1 — The Machine Learning Landscape | Repository structure, benchmark matrix, production-status taxonomy, reproducibility and leakage contract |
| Ch 2 — End-to-End Machine Learning Project | California Housing leak-free `Pipeline` workflows in 01/03/10/11, reusable loaders, `joblib` artifacts and the Streamlit workbench |
| Ch 3 — Classification | Logistic/Softmax (01), Naive Bayes/LDA/QDA/SVM/GP (02), KNN/Radius (03), MLP Classifier (11), ROC/PR/confusion/error analysis across modules |
| Ch 4 — Training Models | OLS, Polynomial, Ridge, Lasso, ElasticNet, SGD, Logistic and Softmax Regression (01), plus LDA/QDA and SVM formulations (02) |
| Ch 5 — Support Vector Machines | Linear/Poly/RBF SVM and LinearSVR/SVR-RBF (02), including kernel, margin and ε-insensitive derivations |
| Ch 6 — Decision Trees | CART (Gini) in 04 with impurity math, tree visualization, feature importance and pruning/regularization discussion (the regression tree variant uses the same CART implementation rather than a duplicate matrix row) |
| Ch 7 — Ensemble Learning and Random Forests | Bagging, Pasting, Random Patches, Random Subspaces, Random Forest, Extra Trees (04); AdaBoost, GradientBoosting, HistGBM, XGBoost, LightGBM, CatBoost (05); Stacking/Soft/Hard Voting (10) |
| Ch 8 — Dimensionality Reduction | PCA, Incremental/Kernel PCA, Truncated SVD, FastICA, Factor Analysis, NMF, PLS, Isomap, LLE, Classical MDS, Gaussian Random Projection, t-SNE (07); UMAP added as a modern extension |
| Ch 9 — Unsupervised Learning | K-Means, MiniBatch K-Means, GMM, Bayesian GMM, MeanShift, BIRCH, Affinity Propagation, DBSCAN, HDBSCAN, Spectral, OPTICS, Agglomerative, Fuzzy C-Means (06); Isolation Forest, One-Class SVM, LOF, Elliptic Envelope (08); Apriori/FP-Growth are practical association-rule extras |
| Ch 10 — Introduction to Artificial Neural Networks with Keras | MLP Classifier and MLP Regressor in 11 (scaling, dense layers, ReLU, dropout, Adam, early stopping, Keras callbacks) |
| Ch 11 — Training Deep Neural Networks | CNN and Residual CNN in 11 plus MLP experiments: ReLU, dropout, Adam, early stopping, callbacks and residual skip connections; advanced large-scale recipes (BatchNorm/LR schedules/transfer learning) are intentionally outside the CPU benchmark scope |
| Ch 12 — Custom Models and Training with TensorFlow | Module 11 custom `Sampling` layer, `@tf.function` training steps and `tf.GradientTape` custom loops (VAE, GAN, DQN) |
| Ch 13 — Loading and Preprocessing Data with TensorFlow | `tf.data.Dataset` pipelines inside module 11 and shared NumPy/pandas preprocessing/loaders under `utils/` |
| Ch 14 — Deep Computer Vision Using Convolutional Neural Networks | CNN and ResNet-style residual CNN on 8×8 digits (11), with reconstruction and confusion-matrix diagnostics; large-scale image augmentation/pretrained backbones are not included |

**Beyond the early-release PDF:** the 2nd-edition early-release PDF available for checking covers Chapters 1–14 and ends at CNNs. Later book editions add sequence modelling, attention/Transformers, autoencoders/GANs and reinforcement learning. Module 11 includes those topics as **extensions** beyond that PDF: SimpleRNN, LSTM, GRU, Transformer Encoder, Autoencoder, Variational Autoencoder, GAN, Tabular Q-Learning and Deep Q-Network. We do not claim that those algorithms appear in the 2019 early-release PDF.

---

## Datasets

All loaders live in `utils/data_loader.py`. Real datasets are fetched through scikit-learn (with a deterministic offline fallback for California Housing). Synthetic datasets are generated with NumPy's `default_rng(RANDOM_STATE)`.

| Dataset | Used in | Size | Notes |
|---|---|---|---|
| Synthetic Credit Default | 01, 04, 10 | 6,000 × 12 | Mixed numeric/categorical, ~8% defaults, ~1.5% missing numeric values, realistic risk drivers |
| Synthetic Card Fraud | 05 | 12,000 × 12 | ~2.4% fraud, late-night/foreign/high-risk-category effects, missing device/distance values |
| California Housing | 01, 02, 03, 10, 11 | 20,640 × 8 | Regression target `MedHouseVal` ($100k); modules 02 and 11 use a 4,000-row subsample for kernel/NN regression |
| Breast Cancer Wisconsin | 02, 03, 07, 11 | 569 × 30 | Binary benign/malignant target; NB, SVM, Gaussian process, KNN/Radius, dimensionality methods, MLP Classifier |
| Fisher's Iris | 01 | 150 × 4 | Three species; multiclass Softmax Regression benchmark |
| Synthetic Insurance Claims | 01 | 5,000 × 7 | Exposure, Poisson claim counts, zero-inflated Tweedie claim amounts |
| 8×8 Digits | 11 | 1,797 × 64 | 10 handwritten-digit classes; CNN, Residual CNN, Autoencoder and VAE |
| Synthetic Sinusoidal Waveforms | 11 | 750 × 24 × 1 | Three noisy frequencies (0.12, 0.24, 0.36 cycles/step); SimpleRNN, LSTM, GRU, Transformer |
| Synthetic Eight-Gaussians Ring | 11 | 2,000 × 2 | Two-dimensional mixture of eight Gaussian modes for the GAN benchmark |
| 4×4 GridWorld | 11 | 16 states × 4 actions | Deterministic RL environment: +1 at goal, −0.04 per step, 40-step cap; Q-Learning and DQN |
| Synthetic Customer Segmentation | 06 | 1,600 × 2 | Five well-separated income/spending segments plus background noise |
| Synthetic Transaction Anomalies | 08 | 2,000 × 5 | 5% planted anomalies for unsupervised detection benchmarks |
| Synthetic Market Basket | 08 | 600 transactions × 18 items | Planted association rules (e.g., bread → milk, pasta → sauce) |
| Synthetic Daily Demand | 09 | 730 days | Trend, weekly/yearly seasonality, promo campaigns and temperature effect |
| Synthetic Intermittent Demand | 09 | 730 days | Spare-parts demand with ~12–22% nonzero order days, seasonal occurrence rate and occasional bulk orders |

> **Label conventions:** Breast Cancer follows scikit-learn (`1 = benign`, `0 = malignant`); ROC/PR/F1 treat benign as the positive class. Credit/fraud targets use `1 = default/fraud`; anomaly targets use `1 = anomaly`.

---

## Benchmark snapshot

The numbers below are from a local verification run with `RANDOM_STATE = 42` and may vary slightly across library versions and hardware. They are regenerated automatically by each `pipeline.py` and by the Streamlit app. Module 11 metrics are task-specific (as labeled) and are not comparable across different tasks.

| Module | Headline result (verification run) |
|---|---|
| 01 Linear & GLM | Polynomial Regression R² ≈ 0.646; SGD Regressor R² ≈ 0.587; Lasso/ElasticNet/Ridge/Bayesian Ridge/ARD/OLS R² ≈ 0.576–0.582; Huber R² ≈ 0.561 with lower MAE ≈ 0.516; median Quantile Regression R² ≈ 0.555 with MAE ≈ 0.512; Logistic Regression ROC-AUC ≈ 0.806 / PR-AUC ≈ 0.304 on credit and SGD Classifier ROC-AUC ≈ 0.761 / PR-AUC ≈ 0.263; Softmax Regression accuracy ≈ 0.933 on Iris; Poisson RMSE ≈ 0.468, Tweedie GLM R² ≈ 0.181 on zero-inflated claims |
| 02 Probabilistic & Margin | QDA accuracy ≈ 0.965 / ROC-AUC ≈ 0.997; Linear SVM ≈ 0.982 / 0.996; RBF SVM ≈ 0.982 / 0.995; Gaussian Process Classifier ≈ 0.974 / 0.993; Polynomial SVM ≈ 0.965 / 0.995; LDA ≈ 0.956 / 0.992; Gaussian NB ≈ 0.930 / 0.987; Multinomial NB ≈ 0.860 and Complement NB ≈ 0.825 (both ROC-AUC ≈ 0.938) on Breast Cancer; SVR (RBF) RMSE ≈ 0.588 / R² ≈ 0.724 on the 4,000-row housing subsample, LinearSVR RMSE ≈ 1.038 / R² ≈ 0.139 |
| 03 Instance & Neighbor | KNN Classifier ROC-AUC ≈ 0.993 / accuracy ≈ 0.974; Radius Neighbors ROC-AUC ≈ 0.933; KNN Regressor R² ≈ 0.680 on California Housing; KDE provides a density baseline |
| 04 Trees & Bagging | Random Patches ROC-AUC ≈ 0.805; Random Forest ≈ 0.797; Bagging ≈ 0.787; Extra Trees ≈ 0.782; Pasting ≈ 0.775; Random Subspaces ≈ 0.775; single CART (Gini) tree ≈ 0.735 |
| 05 Gradient Boosting | CatBoost PR-AUC ≈ 0.999 / ROC-AUC ≈ 1.000; LightGBM/HistGBM/XGBoost/AdaBoost ≈ 0.998–0.999 PR-AUC; classic unweighted GradientBoosting PR-AUC ≈ 0.983; best model explained with TreeSHAP |
| 06 Clustering | OPTICS silhouette ≈ 0.849 (with ~27% noise); DBSCAN ≈ 0.824, HDBSCAN ≈ 0.820; MiniBatch K-Means/MeanShift/Fuzzy C-Means/Affinity Propagation/K-Means ≈ 0.778; Spectral ≈ 0.773; Bayesian GMM ≈ 0.764; Agglomerative ≈ 0.758; GMM ≈ 0.735; BIRCH ≈ 0.661 |
| 07 Dimensionality | Classical MDS downstream accuracy ≈ 0.976; Gaussian Random Projection ≈ 0.974; FastICA and Factor Analysis ≈ 0.965; t-SNE ≈ 0.960; Incremental/Kernel PCA and PLS ≈ 0.956; PCA/Truncated SVD/MI Selection/Isomap ≈ 0.947; LLE ≈ 0.939; NMF and UMAP ≈ 0.921 |
| 08 Anomaly & Association | Isolation Forest / Elliptic Envelope ROC-AUC ≈ 1.000, One-Class SVM ≈ 0.995, LOF ≈ 0.840 on planted transaction anomalies; FP-Growth and Apriori produce matching rule sets |
| 09 Time Series | Prophet lowest RMSE ≈ 3.18 (R² ≈ 0.912) on the 90-day dense-demand hold-out; Theta ≈ 10.9, ARIMA ≈ 11.9, LightGBM ≈ 13.3, SARIMAX ≈ 14.2, Holt-Winters ≈ 14.7; Croston is evaluated separately on intermittent demand (RMSE ≈ 214, MAE ≈ 175) |
| 10 Calibration & Meta | Platt Brier ≈ 0.0679, Isotonic ≈ 0.0686, Beta ≈ 0.0681; Stacking ROC-AUC ≈ 0.807 / Soft Voting ≈ 0.805 / Hard Voting ≈ 0.632; conformal classification coverage ≈ 88.0% (target 90%), conformal regression coverage ≈ 91.0% with avg width ≈ 1.45, CQR coverage ≈ 90.4% with avg width ≈ 1.49 at α = 0.10 |
| 11 Deep Learning & RL | MLP Classifier accuracy ≈ 0.9649 / ROC-AUC ≈ 0.9937; MLP Regressor RMSE ≈ 0.5817 / R² ≈ 0.7296; CNN accuracy ≈ 0.9583; Residual CNN ≈ 0.8778; SimpleRNN ≈ 0.9800, LSTM ≈ 0.9200, GRU ≈ 0.9867, Transformer encoder ≈ 0.9933 on waveforms; Autoencoder reconstruction MSE ≈ 0.0376, VAE ≈ 0.0303; GAN energy distance ≈ 0.3857 (lower is better); Tabular Q-Learning and DQN both reach 1.000 success and mean return 0.8000 on the 4×4 GridWorld |

For exact numbers, run the pipelines or open the workbench.

---

## Benchmark methodology & caveats

Read these before quoting a table row in a slide or a model-selection memo:

- **Purpose and datasets.** Most datasets are deterministic synthetic generators designed to expose algorithmic behaviour (class imbalance, outliers, nonlinear boundaries, seasonality). They are not substitutes for external validation on real production data; California Housing, Breast Cancer, Iris and Digits are fetched through scikit-learn (with deterministic offline fallbacks where applicable).
- **Not every row is a like-for-like probability model.** Hard Voting emits hard labels only, so its probability-derived Brier/log-loss columns reflect binary decisions rather than calibration. Croston is reported on a separate intermittent-demand dataset because it targets zero-inflated spare-parts demand rather than the dense daily-demand series. Module 11 rows span classification, regression, image/sequence classification, reconstruction, generation and RL — compare rows only within the same task/dataset.
- **Single held-out split.** Each module holds out one test split (stratified where classification, chronological for time series) with `RANDOM_STATE = 42`. There is no repeated nested cross-validation, so small differences between algorithms (especially with few positive cases) are within sampling noise.
- **No test-set tuning.** Preprocessing, imputation, encoding, calibration and conformal quantiles live inside pipelines and are fitted on training/calibration data only. Hyperparameters are fixed in code for comparability, not tuned per algorithm — a production bake-off should tune each family with identical CV budgets.
- **Metrics are task-specific.** PR-AUC is primary for the ~2.4% fraud data because ROC-AUC is optimistic at that base rate; RMSE is primary for forecasting; silhouette/Davies–Bouldin/Calinski–Harabasz are internal clustering criteria and do not measure business usefulness; energy distance (lower is better) is used for GAN sample quality. Threshold-based metrics use 0.5 unless stated.
- **Class weighting distorts probability calibration.** Balanced XGBoost/LightGBM/CatBoost/Logistic outputs are ranking-oriented; use module 10 calibration before interpreting scores as real-world event probabilities.
- **Clustering metric caveats.** Silhouette ignores noise points, so OPTICS's high silhouette here coexists with ~27% of points labelled noise. Always read `noise_fraction`, cluster counts, and ground-truth ARI diagnostics together.
- **Transductive and approximate methods.** t-SNE and Classical MDS have no out-of-sample transform and are scored via training-embedding CV; OPTICS/Spectral/HDBSCAN have no native `predict`; FastICA component sign/order is arbitrary; Factor Analysis is linear-Gaussian. These limitations matter more than tiny leaderboard gaps.
- **Deep-learning caveats.** Module 11 uses deliberately small CPU architectures and epoch budgets with stochastic mini-batch training, so exact numbers vary across runs and hardware. The residual CNN scoring below the plain CNN here reflects the tiny 8×8 image size and short schedule without batch normalization/LR scheduling; residual connections aid optimization at realistic depth/scale but do not guarantee a tiny-budget win. The GAN energy distance checks mode coverage on a toy 2-D dataset, not image fidelity; the GridWorld is a deterministic RL smoke test, not a production control environment.
- **Timing is hardware- and thread-dependent.** `fit_time_s` and `predict_time_s` include differences from BLAS, LightGBM/XGBoost thread pools, TensorFlow CPU threading and warm caches. Treat them as order-of-magnitude guidance, not SLA guarantees.
- **Dependency drift.** Exact results vary across scikit-learn, XGBoost, LightGBM, CatBoost, statsmodels, Prophet, UMAP, TensorFlow and Keras versions. Use `requirements.lock.txt` for classical modules and `requirements-dl.txt` for module 11; regenerate benchmarks after dependency upgrades.

---

## Testing & verification

This repository is designed to be verified end-to-end locally and in CI:

```bash
# Install runtime + test dependencies (TensorFlow is optional)
pip install -r requirements-dev.txt
# Optional: enable module 11's full TensorFlow end-to-end test
pip install -r requirements-dl.txt

# 1. Compile-check every Python source
python -m compileall -q utils app.py [0-9][0-9]_*/pipeline.py

# 2. Run the test suite (structure, metrics, data loaders, end-to-end
#    pipelines with artifact checks, and Streamlit AppTest smoke coverage)
pytest -q

# 3. Run every classical benchmark manually (artifacts written under artifacts/)
for d in [0-9][0-9]_*/; do
  case "$d" in *11_deep_learning_and_rl*) continue ;; esac
  echo "== $d"; python "$d/pipeline.py" || exit 1
done

# 4. Module 11 separately (requires TensorFlow)
python 11_deep_learning_and_rl/pipeline.py

# 5. Validate every notebook JSON
python - <<'PY'
import json, pathlib
for path in sorted(pathlib.Path('.').glob('[0-9][0-9]_*/notebook.ipynb')):
    nb = json.loads(path.read_text())
    assert nb['nbformat'] == 4
    print(path, len(nb['cells']), 'cells')
PY
```

The GitHub Actions workflow in `.github/workflows/ci.yml` runs `compileall` and `pytest` on Python 3.12 for every push to `main` and pull request using `requirements.txt` + `requirements-dev.txt`. Module 11 structure and lazy-import tests run in CI without TensorFlow; its full training end-to-end test is skipped when TensorFlow is not installed. Install `requirements-dl.txt` locally to exercise it.

Optional notebook execution (retrains each benchmark inside Jupyter):

```bash
for nb in [0-9][0-9]_*/notebook.ipynb; do jupyter nbconvert --to notebook --execute "$nb" --output /tmp/$(basename "$nb"); done
```

---

## Extending the foundry

1. Pick the next numbered folder, e.g. `12_survival_analysis/`.
2. Add `README.md`, `pipeline.py`, and `notebook.ipynb` (keep TensorFlow or other heavy optional dependencies lazy-imported).
3. Reuse `utils.data_loader`, `utils.metrics` and `utils.plotting`; define `load_data()`, `preprocess()`, `train_and_benchmark()`, `save_artifacts()`, `predict_live()` and `run_pipeline()`.
4. Write `metadata.json` with `benchmark`, `tradeoffs`, `default_model`, `primary_metric`, `input_schema` and `artifacts`.
5. Register the module in `MODULES` and `LIVE_MODELS` inside `app.py`.
6. Update the root algorithm matrix, benchmark snapshot, tests and notebook contract.

If you add a loader, metric or estimator, export it in `utils/__init__.py` and document it in the matrix above.

---

## License

MIT. See [`LICENSE`](LICENSE). The repository is intended for educational and production-benchmarking use; validate every model and dataset choice against your own regulatory, security and fairness requirements.

---

<p align="center">
  <b>ML-Foundry</b> · classical statistics → modern tabular production ML → optional deep learning & RL<br>
  Built to accompany <i>Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow</i>
</p>
