"""ML-Foundry — interactive Streamlit workbench.

Run from the repository root:

    streamlit run app.py

The app loads benchmark artifacts from ``artifacts/<module>/``.  If an artifact
is missing (for example on a fresh clone), the selected module's pipeline is run
automatically and its results are cached on disk.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
ARTIFACT_ROOT = ROOT / "artifacts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="ML-Foundry | Workbench",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODULES: dict[str, dict[str, str]] = {
    "01_linear_and_glm_models": {
        "tag": "01",
        "icon": "📐",
        "title": "Linear & Generalized Linear Models",
        "short": "OLS · Polynomial · Ridge · Lasso · ElasticNet · SGD · Logistic · Softmax",
        "description": "Transparent linear, regularized and stochastic-gradient baselines for regression and classification.",
    },
    "02_probabilistic_and_margin": {
        "tag": "02",
        "icon": "🎯",
        "title": "Probabilistic & Margin-Based Classifiers",
        "short": "LDA · Linear / RBF / Poly SVM · LinearSVR / SVR",
        "description": "Linear discriminant analysis, maximum-margin kernel machines and SVM regression on breast-cancer diagnosis and California Housing.",
    },
    "03_instance_and_neighbor_models": {
        "tag": "03",
        "icon": "🧭",
        "title": "Instance-Based & Neighbourhood Models",
        "short": "KNN Classifier · KNN Regressor",
        "description": "Lazy local-similarity learners for classification and regression.",
    },
    "04_trees_and_bagging": {
        "tag": "04",
        "icon": "🌳",
        "title": "Decision Trees & Bagging Ensembles",
        "short": "CART (Gini) · Bagging · Random Forest · Extra Trees",
        "description": "From interpretable recursive partitioning to variance-reducing bootstrap aggregation on credit default.",
    },
    "05_gradient_boosting": {
        "tag": "05",
        "icon": "🚀",
        "title": "Gradient Boosting & AdaBoost",
        "short": "AdaBoost · GradientBoosting · XGBoost",
        "description": "The core boosting family on imbalanced card-fraud data, with feature importance diagnostics.",
    },
    "06_clustering_and_segmentation": {
        "tag": "06",
        "icon": "🔵",
        "title": "Clustering & Customer Segmentation",
        "short": "K-Means · Gaussian Mixture · DBSCAN · Agglomerative",
        "description": "Centroid, mixture, density and hierarchical partitions compared with internal validity metrics.",
    },
    "07_dimensionality_and_manifolds": {
        "tag": "07",
        "icon": "🧬",
        "title": "Dimensionality Reduction & Manifold Learning",
        "short": "PCA · Kernel PCA · Isomap · LLE · Classical MDS · t-SNE",
        "description": "Linear, kernel and neighbourhood projections of 30-dimensional cancer features.",
    },
    "08_anomaly_and_association": {
        "tag": "08",
        "icon": "🕵️",
        "title": "Anomaly Detection & Association Rules",
        "short": "Isolation Forest · One-Class SVM · LOF · Elliptic Envelope · Apriori",
        "description": "Unsupervised outlier detectors alongside frequent-itemset mining and association-rule ranking.",
    },
    "10_meta_ensembles": {
        "tag": "10",
        "icon": "⚖️",
        "title": "Meta-Ensembles: Stacking & Voting",
        "short": "Stacking · Soft Voting · Hard Voting",
        "description": "Combine heterogeneous base learners through out-of-fold stacking and probability/label voting.",
    },
    "11_deep_learning_and_rl": {
        "tag": "11",
        "icon": "🧠",
        "title": "Deep Learning & Reinforcement Learning",
        "short": "[OPTIONAL TF/KERAS] MLP Classifier / Regressor · CNN · Residual CNN · SimpleRNN / LSTM / GRU · Transformer Encoder · Autoencoder · VAE · GAN · Q-Learning · DQN",
        "description": "Keras/TensorFlow neural networks for tabular, image, sequence and generative tasks plus tabular Q-learning and a Deep Q-Network on a gridworld.",
    },
}
LIVE_MODELS: dict[str, list[str]] = {
    "01_linear_and_glm_models": ["Logistic Regression", "SGD Classifier"],
    "02_probabilistic_and_margin": [
        "RBF SVM",
        "Linear SVM",
        "Polynomial SVM",
        "Linear Discriminant Analysis",
    ],
    "03_instance_and_neighbor_models": ["KNN Classifier"],
    "04_trees_and_bagging": ["Random Forest", "Extra Trees", "Decision Tree (CART, Gini)", "Bagging Classifier"],
    "05_gradient_boosting": ["AdaBoost", "GradientBoosting", "XGBoost"],
    "06_clustering_and_segmentation": ["K-Means", "Gaussian Mixture"],
    "07_dimensionality_and_manifolds": [
        "PCA + Logistic Regression",
        "Kernel PCA + Logistic Regression",
        "Isomap + Logistic Regression",
        "Locally Linear Embedding (LLE) + Logistic Regression",
    ],
    "08_anomaly_and_association": ["Isolation Forest", "One-Class SVM", "Local Outlier Factor", "Elliptic Envelope"],
    "10_meta_ensembles": ["Stacking", "Soft Voting", "Hard Voting"],
    "11_deep_learning_and_rl": ["MLP Classifier"],
}
STATUS_COLORS = {
    "[Production Workhorse]": "#2563eb",
    "[Specialized]": "#7c3aed",
    "[Foundational]": "#64748b",
}

st.markdown(
    """
    <style>
      .main { background: #f8fafc; }
      .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }
      .hero {
        background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
        color: white; border-radius: 18px; padding: 26px 30px 22px 30px;
        box-shadow: 0 12px 30px rgba(15, 23, 42, .18); margin-bottom: 18px;
      }
      .hero h1 { margin: 0; font-size: 2.0rem; letter-spacing: -0.03em; }
      .hero p { margin: 8px 0 0 0; opacity: .88; max-width: 980px; }
      .pill {
        display: inline-block; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.22);
        color: white; border-radius: 999px; padding: 3px 11px; font-size: .78rem; margin: 8px 6px 0 0;
      }
      .section-title { font-size: 1.12rem; font-weight: 700; color: #0f172a; margin: 10px 0 6px 0; }
      .muted { color: #64748b; font-size: .9rem; }
      div[data-testid="stMetric"] {
        background: white; border: 1px solid #e2e8f0; border-radius: 14px; padding: 14px 16px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, .04);
      }
      div[data-testid="stMetricLabel"] { color: #64748b; }
      .stTabs [data-baseweb="tab-list"] { gap: 8px; }
      .stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: 8px 16px; }
      .result-card {
        background: white; border: 1px solid #dbeafe; border-left: 5px solid #2563eb;
        border-radius: 12px; padding: 16px 18px; margin-top: 10px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Artifact helpers
# ---------------------------------------------------------------------------
def load_pipeline_module(module_name: str):
    path = ROOT / module_name / "pipeline.py"
    spec = importlib.util.spec_from_file_location(f"ml_foundry_{module_name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load pipeline from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@st.cache_data(show_spinner=False)
def _read_metadata(module_name: str, mtime: float) -> dict[str, Any]:
    _ = mtime
    return json.loads((ARTIFACT_ROOT / module_name / "metadata.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _read_benchmark(module_name: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    return pd.read_csv(ARTIFACT_ROOT / module_name / "benchmark.csv")


@st.cache_resource(show_spinner=False)
def _read_models(module_name: str, mtime: float) -> dict[str, Any]:
    _ = mtime
    return joblib.load(ARTIFACT_ROOT / module_name / "models.joblib")


def artifact_paths(module_name: str) -> tuple[Path, Path, Path]:
    base = ARTIFACT_ROOT / module_name
    return base / "metadata.json", base / "benchmark.csv", base / "models.joblib"


def ensure_artifacts(module_name: str) -> None:
    meta_path, bench_path, models_path = artifact_paths(module_name)
    if meta_path.exists() and bench_path.exists() and models_path.exists():
        return
    with st.spinner(f"First run for {module_name}: training benchmark and writing artifacts…"):
        module = load_pipeline_module(module_name)
        module.run_pipeline(ARTIFACT_ROOT / module_name)
    st.cache_data.clear()
    st.cache_resource.clear()


def format_number(value: Any) -> str:
    if value is None:
        return "—"
    try:
        f = float(value)
        if pd.isna(f):
            return "—"
        if abs(f) >= 1000:
            return f"{f:,.1f}"
        if abs(f) >= 100:
            return f"{f:,.2f}"
        if abs(f) < 0.001 and f != 0:
            return f"{f:.2e}"
        return f"{f:.4f}"
    except Exception:
        return str(value)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧪 ML-Foundry")
    st.caption("Production-oriented benchmarks for classical → modern tabular ML.")
    module_name = st.selectbox(
        "Choose a module",
        options=list(MODULES),
        format_func=lambda m: f"{MODULES[m]['icon']}  {MODULES[m]['tag']} · {MODULES[m]['title']}",
        key="module_select",
    )
    info = MODULES[module_name]
    st.markdown(f"**{info['short']}**")
    st.divider()
    st.markdown("**Status legend**")
    for label, color in STATUS_COLORS.items():
        st.markdown(
            f"<span style='display:inline-block;width:9px;height:9px;border-radius:50%;background:{color};margin-right:7px'></span>{label}",
            unsafe_allow_html=True,
        )
    st.divider()
    if st.button("♻️ Rebuild selected module", width="stretch"):
        with st.spinner(f"Running {module_name}/pipeline.py …"):
            module = load_pipeline_module(module_name)
            module.run_pipeline(ARTIFACT_ROOT / module_name)
        st.cache_data.clear()
        st.cache_resource.clear()
        st.toast("Benchmark rebuilt.", icon="✅")
        st.rerun()
    st.caption("Artifacts live in `artifacts/` and are git-ignored; the app recreates them on demand.")
    st.divider()
    st.markdown("**Deep learning**")
    st.markdown("Module 11 is optional and requires `requirements-dl.txt`.")

ensure_artifacts(module_name)
meta_path, bench_path, models_path = artifact_paths(module_name)
mtime = meta_path.stat().st_mtime
metadata = _read_metadata(module_name, mtime)
benchmark = _read_benchmark(module_name, mtime)
models = _read_models(module_name, mtime)
pipeline_module = load_pipeline_module(module_name)

# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
      <h1>{info['icon']} ML-Foundry · {info['title']}</h1>
      <p>{info['description']}</p>
      <span class="pill">Module {info['tag']} / 10</span>
      <span class="pill">{metadata.get('task', 'machine learning')}</span>
      <span class="pill">{len(benchmark)} benchmark rows</span>
      <span class="pill">RANDOM_STATE = 42</span>
    </div>
    """,
    unsafe_allow_html=True,
)

primary_metric = metadata.get("primary_metric", "roc_auc")
higher_is_better = bool(metadata.get("higher_is_better", True))
metric_series = pd.to_numeric(benchmark.get(primary_metric), errors="coerce")
valid_metric = benchmark.loc[metric_series.notna()].copy()
if len(valid_metric):
    valid_metric["_metric"] = pd.to_numeric(valid_metric[primary_metric], errors="coerce")
    best_row = valid_metric.sort_values("_metric", ascending=not higher_is_better).iloc[0]
else:
    best_row = None

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_bench, tab_live, tab_artifacts = st.tabs(
    ["🧭 Overview & Trade-offs", "📊 Benchmarks & Diagnostics", "🔮 Live Inference", "📁 Artifacts"]
)

with tab_overview:
    cols = st.columns(4)
    cols[0].metric("Algorithms / variants", f"{len(benchmark)}")
    if best_row is not None:
        cols[1].metric(f"Best {primary_metric}", format_number(best_row[primary_metric]), help=f"Leading algorithm: {best_row['algorithm']}")
        cols[2].metric("Leading algorithm", str(best_row["algorithm"]))
    else:
        cols[1].metric(f"Best {primary_metric}", "—")
        cols[2].metric("Leading algorithm", "—")
    cols[3].metric("Live default model", str(metadata.get("default_model", "—")))

    st.markdown('<div class="section-title">Algorithm trade-offs</div>', unsafe_allow_html=True)
    tradeoffs = pd.DataFrame(metadata.get("tradeoffs", []))
    if len(tradeoffs):
        st.dataframe(tradeoffs, width="stretch", hide_index=True, height=min(560, 64 + 36 * len(tradeoffs)))
    st.caption("Speed, latency, scalability and interpretability are qualitative engineering guidance; benchmark runtimes below are measured on this machine.")

    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown('<div class="section-title">Benchmark snapshot</div>', unsafe_allow_html=True)
        display_cols = [c for c in ["algorithm", "production_status", primary_metric, "fit_time_s", "predict_time_s"] if c in benchmark.columns]
        snap = benchmark[display_cols].copy()
        if primary_metric in snap.columns:
            snap = snap.sort_values(primary_metric, ascending=not higher_is_better, na_position="last")
        st.dataframe(
            snap.style.format({c: "{:.4f}" for c in snap.columns if pd.api.types.is_numeric_dtype(snap[c])}, na_rep="—"),
            width="stretch",
            hide_index=True,
            height=min(500, 60 + 35 * len(snap)),
        )
    with c2:
        st.markdown('<div class="section-title">Datasets & notes</div>', unsafe_allow_html=True)
        for ds in metadata.get("datasets", []):
            st.markdown(f"- {ds}")
        st.markdown("")
        st.info(metadata.get("notes", "No notes provided."))


with tab_bench:
    if len(valid_metric):
        chart_df = valid_metric.sort_values("_metric", ascending=not higher_is_better).copy()
        fig = px.bar(
            chart_df.iloc[::-1],
            x=primary_metric,
            y="algorithm",
            orientation="h",
            color="production_status" if "production_status" in chart_df.columns else None,
            color_discrete_map=STATUS_COLORS,
            title=f"{primary_metric} by algorithm ({'higher' if higher_is_better else 'lower'} is better)",
            labels={"algorithm": "", primary_metric: primary_metric},
        )
        fig.update_layout(
            height=max(360, 44 * len(chart_df) + 130),
            margin=dict(l=10, r=10, t=55, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text="",
        )
        st.plotly_chart(fig, width="stretch")

    st.markdown('<div class="section-title">Full benchmark table</div>', unsafe_allow_html=True)
    numeric_cols = benchmark.select_dtypes(include="number").columns.tolist()
    st.dataframe(
        benchmark.style.format({c: "{:.4f}" for c in numeric_cols}, na_rep="—"),
        width="stretch",
        hide_index=True,
        height=min(620, 60 + 35 * len(benchmark)),
    )

    dl1, dl2, dl3 = st.columns(3)
    dl1.download_button("⬇️ benchmark.csv", bench_path.read_bytes(), file_name=f"{module_name}_benchmark.csv", mime="text/csv", width="stretch")
    dl2.download_button("⬇️ metadata.json", meta_path.read_bytes(), file_name=f"{module_name}_metadata.json", mime="application/json", width="stretch")
    if (ARTIFACT_ROOT / module_name / "predictions.csv").exists():
        dl3.download_button("⬇️ predictions.csv", (ARTIFACT_ROOT / module_name / "predictions.csv").read_bytes(), file_name=f"{module_name}_predictions.csv", mime="text/csv", width="stretch")

    extras_written = False
    if module_name == "08_anomaly_and_association":
        st.markdown('<div class="section-title">Top association rules</div>', unsafe_allow_html=True)
        for rule_name, rows in metadata.get("top_rules", {}).items():
            st.markdown(f"**{rule_name}**")
            rules = pd.DataFrame(rows)
            if len(rules):
                st.dataframe(rules.style.format({"support": "{:.4f}", "confidence": "{:.4f}", "lift": "{:.3f}"}), width="stretch", hide_index=True)
                extras_written = True
    st.markdown('<div class="section-title">Diagnostic plots</div>', unsafe_allow_html=True)
    plot_dir = ARTIFACT_ROOT / module_name / "plots"
    plot_files = sorted(plot_dir.glob("*.png")) if plot_dir.exists() else []
    if plot_files:
        for i in range(0, len(plot_files), 2):
            pair = plot_files[i : i + 2]
            cols = st.columns(2)
            for col, plot_file in zip(cols, pair):
                with col:
                    st.image(str(plot_file), caption=plot_file.stem.replace("_", " ").title(), width="stretch")
    else:
        st.caption("No diagnostic plots have been written for this module.")
    if not extras_written:
        st.caption("Additional module-specific tables appear here when available (for example association rules).")

with tab_live:
    st.markdown('<div class="section-title">Live prediction form</div>', unsafe_allow_html=True)
    st.caption("Inputs are validated by the form; the saved sklearn pipeline performs preprocessing exactly as during training.")
    live_options = [m for m in LIVE_MODELS.get(module_name, []) if m in models]
    default_model = metadata.get("default_model", live_options[0] if live_options else None)
    if live_options:
        default_idx = live_options.index(default_model) if default_model in live_options else 0
        selected_model = st.selectbox("Model", live_options, index=default_idx, key="live_model")
    else:
        selected_model = default_model

    schema = metadata.get("input_schema", {"fields": []})
    fields = schema.get("fields", [])
    with st.form(key=f"live_form_{module_name}"):
        inputs: dict[str, Any] = {}
        if not fields:
            st.warning("No input schema was found for this module.")
        else:
            cols = st.columns(3 if len(fields) > 8 else 2)
            for idx, field in enumerate(fields):
                col = cols[idx % len(cols)]
                ftype = field.get("type", "number")
                label = field.get("label", field["name"])
                default = field.get("default", 0)
                key = f"field_{module_name}_{field['name']}"
                with col:
                    if ftype == "select":
                        options = field.get("options", [])
                        try:
                            default_index = options.index(default)
                        except ValueError:
                            default_index = 0
                        inputs[field["name"]] = st.selectbox(label, options, index=default_index, key=key)
                    elif ftype == "int":
                        inputs[field["name"]] = st.number_input(
                            label,
                            min_value=int(field.get("min", 0)),
                            max_value=int(field.get("max", 1000)),
                            value=int(default),
                            step=int(field.get("step", 1)),
                            key=key,
                        )
                    else:
                        inputs[field["name"]] = st.number_input(
                            label,
                            min_value=float(field.get("min", 0.0)),
                            max_value=float(field.get("max", 1e9)),
                            value=float(default),
                            step=float(field.get("step", 0.01)),
                            format="%.4f",
                            key=key,
                        )
        submitted = st.form_submit_button("⚡ Run live prediction", type="primary", width="stretch")

    if submitted and fields:
        try:
            with st.spinner("Scoring…"):
                result = pipeline_module.predict_live(models, inputs, model_name=selected_model)
        except Exception as exc:
            st.error(f"Live inference failed: {type(exc).__name__}: {exc}")
        else:
            task = result.get("task", "prediction")
            prediction = result.get("prediction")
            probability = result.get("probability")
            label = result.get("label", str(prediction))
            details = result.get("details", {}) or {}

            st.markdown('<div class="section-title">Result</div>', unsafe_allow_html=True)
            metric_cols = st.columns(4)
            metric_cols[0].metric("Decision", label)
            if task == "clustering":
                metric_cols[1].metric("Cluster ID", str(prediction))
                if "distance_to_centroid" in details:
                    metric_cols[2].metric("Distance to centroid", format_number(details["distance_to_centroid"]))
                metric_cols[3].metric("Model", selected_model)
            elif probability is not None:
                metric_cols[1].metric("Probability / confidence", f"{float(probability):.2%}")
                metric_cols[1].progress(min(max(float(probability), 0.0), 1.0))
                metric_cols[2].metric("Score", format_number(result.get("score", probability)))
                metric_cols[3].metric("Model", selected_model)
            else:
                metric_cols[1].metric("Prediction", format_number(prediction))
                metric_cols[2].metric("Model", selected_model)

            if details.get("membership"):
                mem = pd.DataFrame([{"cluster": k, "membership": v} for k, v in details["membership"].items()])
                st.dataframe(mem.style.format({"membership": "{:.3f}"}), width="stretch", hide_index=True)

            with st.expander("Raw prediction details"):
                st.json(result)
    elif submitted:
        st.warning("This module has no live input schema.")

with tab_artifacts:
    st.markdown('<div class="section-title">Generated artifacts</div>', unsafe_allow_html=True)
    st.caption("Everything below is reproducible from the module's pipeline.py. Artifacts are ignored by git and regenerated on demand.")
    base = ARTIFACT_ROOT / module_name
    rows = []
    for path in sorted(base.rglob("*")):
        if path.is_file():
            rows.append({"file": str(path.relative_to(base)), "size_kb": round(path.stat().st_size / 1024, 1), "modified": pd.Timestamp(path.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M:%S")})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.markdown("**Re-run from a terminal**")
    st.code(f"python {module_name}/pipeline.py\n# or run everything:\nstreamlit run app.py", language="bash")
    st.markdown("**Module README**")
    readme = ROOT / module_name / "README.md"
    if readme.exists():
        with st.expander("Open README.md"):
            st.markdown(readme.read_text(encoding="utf-8"))

st.markdown(
    """
    <hr style="margin-top:2.2rem;border:none;border-top:1px solid #e2e8f0">
    <div class="muted">
      ML-Foundry · built for reproducible benchmarking and production-minded ML, from classical statistics to deep learning.
      Deep-learning module 11 requires the optional <code>requirements-dl.txt</code> extras.
    </div>
    """,
    unsafe_allow_html=True,
)
