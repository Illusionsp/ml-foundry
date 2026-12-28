# ML-Foundry

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-006600)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow optional](https://img.shields.io/badge/TensorFlow-optional-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

**A production-minded benchmark repository for the core algorithms of _Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow_ (Aurélien Géron), from classical statistical learning to deep learning and reinforcement learning.**

Every folder is a self-contained mini-project with a mathematical README, a typed and reproducible `pipeline.py`, and an executed `notebook.ipynb`. All ten modules share the same `utils/` layer and feed one interactive Streamlit workbench. TensorFlow/Keras is an optional dependency used only by module 11.

The repository is intentionally scoped to the **strict book core: 55 algorithm entries across 10 modules** (42 classical/statistical entries + 13 deep-learning/RL entries). Niche or beyond-book extras and the separate forecasting module were removed so that every entry maps cleanly to the book's main teaching path.

---

## Why this repository?

1. **Which algorithm family fits this problem?** The matrix below maps each of the 55 kept algorithms to its production role and primary use case.
2. **How do they compare under one fair protocol?** Each module uses one deterministic split (`RANDOM_STATE = 42`), leakage-safe preprocessing inside `Pipeline`/`ColumnTransformer`, shared metrics, and persisted benchmark artifacts.
3. **How do I understand the math and inspect the diagnostics?** Module READMEs derive objectives and trade-offs; executed notebooks reproduce the benchmark and plots.
4. **How do I try a model interactively?** `streamlit run app.py` loads saved artifacts, shows leaderboards, trade-offs, plots and live prediction forms (module 11 live inference requires TensorFlow).

---

## Repository layout

```text
ml-foundry/
├── README.md
├── app.py                              # Interactive Streamlit workbench
├── requirements.txt                    # Core classical/dashboard runtime dependencies
├── requirements-dev.txt                # Core + pytest
├── requirements-dl.txt                 # Optional TensorFlow/Keras extras (module 11)
├── requirements.lock.txt               # Pinned reference environment
├── 01_linear_and_glm_models/           # OLS, Polynomial, Ridge, Lasso, ElasticNet, SGD, Logistic, Softmax
├── 02_probabilistic_and_margin/        # LDA, Linear/RBF/Polynomial SVM, LinearSVR, SVR (RBF)
├── 03_instance_and_neighbor_models/    # KNN Classifier, KNN Regressor
├── 04_trees_and_bagging/               # CART (Gini), Bagging, Random Forest, Extra Trees
├── 05_gradient_boosting/               # AdaBoost, GradientBoosting, XGBoost
├── 06_clustering_and_segmentation/     # K-Means, Gaussian Mixture, DBSCAN, Agglomerative
├── 07_dimensionality_and_manifolds/    # PCA, Kernel PCA, Isomap, LLE, Classical MDS, t-SNE
├── 08_anomaly_and_association/         # Isolation Forest, LOF, One-Class SVM, Elliptic Envelope, Apriori
├── 10_meta_ensembles/                  # Stacking, Soft Voting, Hard Voting
├── 11_deep_learning_and_rl/            # [OPTIONAL TF/KERAS] MLPs, CNN/ResNet, RNN/LSTM/GRU, Transformer, AE, VAE, GAN, Q-Learning, DQN
├── utils/
│   ├── __init__.py
│   ├── data_loader.py                  # Deterministic loaders for every benchmark dataset
│   ├── metrics.py                      # Shared classification/regression/clustering metrics and JSON helpers
│   └── plotting.py                     # ROC/PR, reliability, importance, cluster, residual and anomaly plots
├── tests/
│   ├── conftest.py
│   ├── test_structure.py               # Module/file/notebook/README matrix contract
│   ├── test_pipelines.py               # End-to-end pipeline and artifact checks
│   ├── test_utils.py                   # Deterministic metrics, loaders and helpers
│   └── test_app.py                     # Streamlit AppTest smoke test
├── docs/screenshots/
└── artifacts/                          # Generated, git-ignored benchmark outputs
```

> Module numbering skips 09 as part of the strict book-core trim; folder numbers 01–08, 10 and 11 are preserved for stable references.

Each module folder contains:

| File | Purpose |
|---|---|
| `README.md` | Math, algorithm objective, experimental protocol, benchmark snapshot, trade-offs, artifacts and production caveats |
| `pipeline.py` | Typed, reusable implementation exposing `load_data`, `train_and_benchmark`, `save_artifacts`, `predict_live`, `run_pipeline` and `main` |
| `notebook.ipynb` | Executed exploratory walkthrough: data loading, model/objective explanation, benchmark, plots and artifact review |
| `artifacts/<module>/` | Generated on run: `benchmark.csv`, `models.joblib`, `metadata.json`, predictions/tables and diagnostic PNGs |

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# Run any module (trains, evaluates and writes artifacts/<module>/)
python 01_linear_and_glm_models/pipeline.py

# Optional: deep-learning module 11
pip install -r requirements-dl.txt
python 11_deep_learning_and_rl/pipeline.py

# Launch the interactive workbench
streamlit run app.py

# Run the test suite (module 11 end-to-end training test skips without TensorFlow)
pytest -q
```

`artifacts/` and `.venv/` are git-ignored. When an artifact is missing, the Streamlit app automatically runs that module's pipeline and caches the result locally.

---

## Algorithm matrix (55 entries across 10 modules)

Status tags: `[Production Workhorse]` = default candidate for real systems; `[Specialized]` = strong in a specific regime; `[Foundational]` = essential baseline or building block.

| # | Algorithm | Module | Production Status | Primary Task | Typical Use Cases |
|---:|---|---:|---|---|---|
| 1 | OLS | 01 | [Foundational] | Regression | Interpretable linear baselines, coefficient inference |
| 2 | Polynomial Regression | 01 | [Foundational] | Regression | Smooth non-linear trends and interactions via basis expansion |
| 3 | Ridge | 01 | [Production Workhorse] | Regression / Classification | Collinear features, regularized linear baseline |
| 4 | Lasso | 01 | [Specialized] | Regression / Classification | Sparse feature selection, compact models |
| 5 | ElasticNet | 01 | [Production Workhorse] | Regression / Classification | Correlated feature groups with sparsity |
| 6 | SGD Regressor | 01 | [Specialized] | Regression | Large-scale/streaming linear regression |
| 7 | Logistic Regression | 01 | [Production Workhorse] | Classification | Calibratable linear risk/propensity models |
| 8 | SGD Classifier | 01 | [Specialized] | Classification | Large-scale online linear classification |
| 9 | Softmax Regression | 01 | [Foundational] | Multiclass Classification | Multinomial linear classifier and neural-network head |
| 10 | Linear Discriminant Analysis | 02 | [Foundational] | Classification | Low-dimensional Gaussian class boundaries |
| 11 | Linear SVM | 02 | [Specialized] | Classification | High-dimensional sparse linear margins |
| 12 | RBF SVM | 02 | [Production Workhorse] | Classification | Small/medium non-linear decision boundaries |
| 13 | Polynomial SVM | 02 | [Specialized] | Classification | Low-degree interaction boundaries via kernels |
| 14 | LinearSVR | 02 | [Specialized] | Regression | Fast large-scale linear margin regression |
| 15 | SVR (RBF) | 02 | [Specialized] | Regression | Small/medium non-linear regression with robust loss |
| 16 | KNN Classifier | 03 | [Foundational] | Classification | Local similarity baselines, recommendation-like tasks |
| 17 | KNN Regressor | 03 | [Foundational] | Regression | Local interpolation and non-parametric baselines |
| 18 | Decision Tree (CART, Gini) | 04 | [Foundational] | Classification / Regression | Interpretable rule sets, feature interactions |
| 19 | Bagging Classifier | 04 | [Production Workhorse] | Classification / Regression | Variance reduction for unstable base learners |
| 20 | Random Forest | 04 | [Production Workhorse] | Classification / Regression | Strong general-purpose tabular baseline |
| 21 | Extra Trees | 04 | [Production Workhorse] | Classification / Regression | Faster, lower-variance randomized forests |
| 22 | AdaBoost | 05 | [Foundational] | Classification | Sequential reweighting baseline for boosting |
| 23 | GradientBoosting | 05 | [Foundational] | Classification / Regression | Additive stagewise gradient boosting |
| 24 | XGBoost | 05 | [Production Workhorse] | Classification / Regression | High-performance regularized boosting on tabular data |
| 25 | K-Means | 06 | [Production Workhorse] | Clustering | Spherical clusters, fast segmentation, vector quantization |
| 26 | Gaussian Mixture Model (GMM) | 06 | [Production Workhorse] | Clustering / Density | Soft assignments, elliptical clusters, anomaly density |
| 27 | DBSCAN | 06 | [Specialized] | Clustering | Arbitrary shapes, noise discovery, unknown cluster count |
| 28 | Agglomerative (Hierarchical) | 06 | [Foundational] | Clustering | Small/medium datasets needing nested cluster structure |
| 29 | PCA | 07 | [Production Workhorse] | Dimensionality Reduction | Compression, denoising, visualization, decorrelation |
| 30 | Kernel PCA | 07 | [Specialized] | Dimensionality Reduction | Non-linear compression for small/medium datasets |
| 31 | Isomap | 07 | [Specialized] | Manifold Learning | Geodesic-preserving embeddings of curved manifolds |
| 32 | Locally Linear Embedding (LLE) | 07 | [Specialized] | Manifold Learning | Local-geometry-preserving embeddings |
| 33 | Classical MDS | 07 | [Specialized] | Manifold Learning | Distance-preserving visualization and exploration |
| 34 | t-SNE | 07 | [Specialized] | Manifold Learning / Visualization | High-dimensional cluster visualization |
| 35 | Isolation Forest | 08 | [Production Workhorse] | Anomaly Detection | Fast unsupervised outlier detection on tabular data |
| 36 | Local Outlier Factor (LOF) | 08 | [Specialized] | Anomaly Detection | Local-density novelty and outlier detection |
| 37 | One-Class SVM | 08 | [Specialized] | Anomaly Detection | Learned boundary around normal observations |
| 38 | Elliptic Envelope | 08 | [Specialized] | Anomaly Detection | Robust Gaussian outlier detection |
| 39 | Apriori | 08 | [Foundational] | Association Rules | Frequent itemsets and interpretable basket rules |
| 40 | Stacking | 10 | [Production Workhorse] | Meta-Ensemble Classification | Combining heterogeneous base learners with out-of-fold meta-features |
| 41 | Soft Voting | 10 | [Production Workhorse] | Meta-Ensemble Classification | Averaging predicted probabilities across base learners |
| 42 | Hard Voting | 10 | [Specialized] | Meta-Ensemble Classification | Majority vote over predicted labels |
| 43 | MLP Classifier | 11 | [Production Workhorse] | Classification | Tabular and dense non-linear classification |
| 44 | MLP Regressor | 11 | [Production Workhorse] | Regression | Tabular and dense non-linear regression |
| 45 | Convolutional Neural Network (CNN) | 11 | [Production Workhorse] | Image Classification | Grid-structured image feature learning |
| 46 | Residual CNN (ResNet-style) | 11 | [Production Workhorse] | Image Classification | Deep CNNs stabilized with skip connections |
| 47 | SimpleRNN | 11 | [Foundational] | Sequence Classification | Short sequence baselines and vanishing-gradient illustration |
| 48 | LSTM | 11 | [Production Workhorse] | Sequence Classification | Longer-range sequence dependencies with gating |
| 49 | GRU | 11 | [Production Workhorse] | Sequence Classification | Efficient gated sequence models |
| 50 | Transformer Encoder | 11 | [Production Workhorse] | Sequence Classification | Self-attention over sequences without recurrence |
| 51 | Autoencoder | 11 | [Specialized] | Representation Learning / Reconstruction | Compression, denoising, anomaly detection |
| 52 | Variational Autoencoder (VAE) | 11 | [Specialized] | Generative Modeling | Latent-variable generation and smooth embeddings |
| 53 | Generative Adversarial Network (GAN) | 11 | [Specialized] | Generative Modeling | Adversarial generator/discriminator synthesis |
| 54 | Tabular Q-Learning | 11 | [Foundational] | Reinforcement Learning | Tabular stochastic-control baselines |
| 55 | Deep Q-Network (DQN) | 11 | [Specialized] | Reinforcement Learning | Neural value approximation with replay and target network |

---

## Datasets used

| Dataset | Size / shape | Used by |
|---|---|---|
| California Housing | 20,640 × 8, continuous target | 01, 02 (4,000-row SVM subsample), 03, 11 (MLP Regressor) |
| Synthetic Credit Default | 6,000 rows, 12 mixed numeric/categorical features, ~8% default | 01, 04, 10 |
| Iris | 150 × 4, 3 classes | 01 (Softmax Regression) |
| Breast Cancer Wisconsin (Diagnostic) | 569 × 30, binary diagnosis (positive = benign) | 02, 03, 07, 11 (MLP Classifier) |
| Synthetic Customer Segmentation | 1,600 × 2, five uneven clusters + noise | 06 |
| Synthetic Transaction Anomalies | 2,000 rows, 5% outliers | 08 |
| Synthetic Market Basket | 600 transactions, 18 items | 08 (Apriori) |
| Synthetic Card Fraud | 12,000 rows, ~2.4% positives, mixed features | 05 |
| Synthetic Digits (sklearn) | 1,797 × 64 (8×8 images), 10 classes | 11 (CNN, Residual CNN, Autoencoder, VAE) |
| Synthetic Sequences | 750 sequences × 24 steps × 1 feature, 3 classes | 11 (RNN, LSTM, GRU, Transformer) |
| Synthetic 2-D GAN data | 2,000 × 2 | 11 (GAN) |

All loaders in `utils/data_loader.py` are deterministic. Supervised preprocessing is always fit inside a Pipeline/ColumnTransformer on training data only; target labels are never used for fitting unsupervised models except as documented evaluation-only diagnostics.

---

## Book coverage map

The strict book core maps directly to the book's main classical and deep-learning chapters:

| Book chapter(s) | Algorithms in this repository |
|---|---|
| Ch 1–2 — ML landscape and end-to-end project | Shared train/test, leakage-safe preprocessing, pipelines, metrics |
| Ch 3 — Classification | Logistic Regression, Softmax Regression, KNN Classifier, LDA, SVM, Metrics |
| Ch 4 — Training models | OLS, Polynomial, Ridge, Lasso, ElasticNet, SGD Regressor/Classifier, SVM kernels, logistic regression |
| Ch 5 — Support vector machines | Linear/RBF/Polynomial SVM, LinearSVR, SVR (RBF) |
| Ch 6 — Decision trees | Decision Tree (CART, Gini) |
| Ch 7 — Ensemble learning and random forests | Bagging, Random Forest, Extra Trees, AdaBoost, GradientBoosting, XGBoost, Stacking, Soft Voting, Hard Voting |
| Ch 8 — Dimensionality reduction | PCA, Kernel PCA, Isomap, LLE, Classical MDS, t-SNE |
| Ch 9 — Unsupervised learning | K-Means, GMM, DBSCAN, Agglomerative, LOF, One-Class SVM, Isolation Forest, Elliptic Envelope, Apriori |
| Ch 10 — Neural networks with Keras | MLP Classifier, MLP Regressor |
| Ch 11 — Training deep neural networks | Residual CNN, Autoencoder, VAE |
| Ch 12 — Custom models / TensorFlow | Keras layers, losses and training loops in module 11 |
| Ch 13 — Loading and preprocessing data | Data loaders, standard scaling, leakage-safe pipelines |
| Ch 14 — Deep computer vision | CNN, Residual CNN |
| Ch 15 — Sequence processing with RNNs | SimpleRNN, LSTM, GRU |
| Ch 16 — NLP with RNNs and attention | Transformer Encoder |
| Ch 17–18 — Autoencoders and GANs | Autoencoder, VAE, GAN |
| Ch 19 — Reinforcement learning | Tabular Q-Learning, DQN |

> Note: the locally available PDF is a 2019 early-release edition covering Ch 1–14. The later second-edition chapters provide the book basis for sequences/attention, autoencoders/GANs and reinforcement learning in module 11. Strict book core includes the main body of each chapter; niche production extras from the earlier repository expansion were intentionally deleted rather than archived.

---

## Benchmark snapshot

Reproduced locally with `RANDOM_STATE = 42` on Python 3.12, scikit-learn 1.10, XGBoost 3.5 and NumPy 2.5. Exact numbers vary by library version, thread count and hardware.

| Module | Dataset / task | Headline result |
|---|---|---|
| 01 Linear & GLM | Housing / Credit / Iris | Softmax acc 0.933, ROC-AUC 0.997; Logistic ROC-AUC 0.806; Ridge housing $R^2=0.576$, RMSE 0.746; Polynomial $R^2=0.646$, RMSE 0.681 |
| 02 Probabilistic & Margin | Breast Cancer / Housing | Linear SVM ROC-AUC 0.996; RBF SVM 0.995; LDA 0.992; Polynomial SVM 0.995; SVR (RBF) housing $R^2=0.724$ vs LinearSVR 0.588 |
| 03 Instance-Based | Breast Cancer / Housing | KNN Classifier acc 0.974, ROC-AUC 0.993; KNN Regressor RMSE 0.648, $R^2=0.680$ |
| 04 Trees & Bagging | Credit default | Random Forest ROC-AUC 0.797 best; Bagging 0.787; Extra Trees 0.782; single CART 0.735 |
| 05 Gradient Boosting | Card fraud | AdaBoost PR-AUC 0.998 (default by PR-AUC); XGBoost 0.997; GradientBoosting 0.983; XGBoost fastest at 0.71 s fit |
| 06 Clustering | Customer segmentation | DBSCAN silhouette 0.824 (with 3.8% noise); K-Means 0.778; Agglomerative 0.758; GMM 0.735 |
| 07 Dimensionality Reduction | Breast Cancer | Classical MDS downstream acc 0.976 (CV); t-SNE 0.960; Kernel PCA 0.956; PCA 0.947 at trustworthiness 0.998 |
| 08 Anomaly & Association | Transaction anomalies / Basket | Isolation Forest and Elliptic Envelope ROC-AUC 1.000; One-Class SVM 0.995; LOF 0.840; Apriori 84 itemsets / 34 rules, avg lift 2.12 |
| 10 Meta-Ensembles | Credit default | Soft Voting ROC-AUC 0.810; Stacking 0.807; Hard Voting 0.593; Soft Voting is fastest strong option (3.5 s) |
| 11 Deep Learning & RL | Multiple tasks | Requires optional TensorFlow/Keras; see module README and generated artifacts for task-specific metrics |

---

## Reproducibility and anti-leakage patterns

- **Single deterministic protocol:** `RANDOM_STATE = 42` is shared by data generation, splits, model seeds and notebooks.
- **No preprocessing leakage:** every imputer, scaler, one-hot encoder and polynomial expansion lives inside a `Pipeline`/`ColumnTransformer` fit on training data only.
- **Imbalance-aware metrics:** PR-AUC, F1, Brier and log-loss are reported alongside ROC-AUC; class weights or `scale_pos_weight` are documented where used.
- **Evaluation-only labels:** anomaly ground-truth labels and clustering ground-truth structure are never used for fitting.
- **Transductive methods flagged:** Classical MDS and t-SNE are marked as unsuitable production feature transforms and evaluated with cross-validation on training embeddings.
- **Persisted artifacts:** every run writes `benchmark.csv`, `models.joblib`, `metadata.json`, predictions/tables and diagnostic PNGs; missing artifacts are regenerated automatically by the app.
- **Optional deep learning:** TensorFlow/Keras is lazy-imported only inside module 11 so classical tests, app structure, and Streamlit work without the deep-learning stack.

---

## Streamlit workbench

```bash
streamlit run app.py
```

The workbench provides:

- module selector with algorithm summary and production tags;
- overview metrics, trade-off table, benchmark snapshot, datasets and notes;
- benchmark bar chart and full sortable table with downloadable CSV/metadata/predictions;
- module-specific tables (e.g., top association rules) and diagnostic plots;
- live prediction form backed by saved sklearn Pipelines;
- artifact browser and module README viewer.

App structure is smoke-tested with Streamlit `AppTest` (`tests/test_app.py`).

---

## Testing and CI

```bash
# Compile all sources
python -m compileall -q utils app.py [0-9][0-9]_*/pipeline.py

# Core test suite (module 11 end-to-end test skips without TensorFlow)
pytest -q

# With optional TensorFlow installed (module 11 test runs as well)
pip install -r requirements-dl.txt
pytest -q

# Execute a notebook and check its contract
jupyter nbconvert --to notebook --execute 05_gradient_boosting/notebook.ipynb --output /tmp/05_executed.ipynb
```

CI (`.github/workflows/ci.yml`) installs `requirements.txt` + `requirements-dev.txt`, compiles Python sources and runs `pytest -q` on Python 3.12. TensorFlow is intentionally not installed in default CI; pull requests that need deep-learning end-to-end validation can install `requirements-dl.txt` locally or in a dedicated workflow.

The test suite enforces:

- all 10 module folders contain `pipeline.py`, `notebook.ipynb`, `README.md`;
- pipeline contract functions and `RANDOM_STATE = 42`;
- executed notebooks with ≥6 code cells, non-empty non-setup outputs, no errors and ≥5 embedded PNG plots;
- root README matrix contains exactly 55 rows numbered 1–55 with kept algorithms present and removed extras absent;
- representative pipeline end-to-end runs produce valid artifact bundles;
- shared loaders/metrics are deterministic;
- Streamlit app renders and performs a live prediction.

---

## Dependencies and setup notes

- Core dependencies: NumPy, pandas, SciPy, scikit-learn, matplotlib, seaborn, joblib, XGBoost, mlxtend, Streamlit, Plotly, nbformat, nbconvert, ipykernel.
- Optional deep learning: TensorFlow/Keras (`requirements-dl.txt`). Module 11 imports TensorFlow lazily; without it the end-to-end deep-learning test is skipped while all other tests and modules run normally.
- `requirements.lock.txt` is a pinned reference environment; regenerate with `pip freeze` after updating your environment.
- The Streamlit app requires Streamlit ≥1.69 for the current `width="stretch"` API.
- Removed extras no longer require installation; no hidden optional steps remain beyond the core stack and optional TensorFlow/Keras.

---

## Limitations and honest caveats

- **Single held-out split.** Each module holds out one test split (`RANDOM_STATE = 42`). There is no repeated nested cross-validation, so small metric differences may be within sampling noise.
- **Small or synthetic datasets.** Several modules (clustering, anomalies, fraud, credit, sequences, GAN/RL grids) use synthetic data to make runs fast and reproducible on CPU; absolute scores are not claims about real-world performance.
- **Synthetic class balance.** `class_weight="balanced"` and `scale_pos_weight` improve ranking metrics but distort absolute probabilities; calibrate thresholds on a validation set before operational use.
- **Transductive methods.** Classical MDS and t-SNE do not support out-of-sample transforms; use PCA, Kernel PCA, Isomap or LLE when live inference is needed.
- **Timing is hardware- and thread-dependent.** `fit_time_s`/`predict_time_s` reflect this environment, not SLA guarantees.
- **Dependency drift.** Exact metrics vary across scikit-learn, XGBoost, TensorFlow/Keras and NumPy versions; regenerate benchmarks and notebooks after dependency upgrades.
