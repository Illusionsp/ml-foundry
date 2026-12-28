"""Module 11 — Deep Learning and Reinforcement Learning.

Covers the neural-network part of *Hands-On Machine Learning with
Scikit-Learn, Keras, and TensorFlow* using Keras 3 / TensorFlow 2: a Dense
MLP classifier and regressor, a CNN and a ResNet-style residual CNN on digits,
sequence models (SimpleRNN, LSTM, GRU and a Transformer encoder with
multi-head self-attention), an Autoencoder and a Variational Autoencoder, a
small GAN, plus tabular Q-Learning and a Deep Q-Network on a gridworld.

TensorFlow/Keras is **optional** for the rest of the repository.  The imports
are deliberately lazy so structure/utility tests and the Streamlit workbench
continue to work without TensorFlow; install ``requirements-dl.txt`` and run
this module's pipeline when you want the deep-learning benchmark.

The implementation is intentionally small and CPU-friendly (a few seconds per
model on a laptop) so that the benchmark is reproducible inside CI-like
environments while still exercising the real Keras/TensorFlow APIs: Sequential,
Functional, subclassed layers, callbacks, ``tf.data.Dataset``, custom training
loops with ``tf.GradientTape`` and ``@tf.function``.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (
    RANDOM_STATE,
    classification_metrics,
    format_benchmark_table,
    load_breast_cancer_data,
    load_california_housing,
    load_digits_data,
    load_synthetic_gan_2d,
    load_synthetic_sequence_data,
    plot_confusion_matrix,
    plot_regression_diagnostics,
    plot_roc_pr_curves,
    regression_metrics,
    to_jsonable,
)

MODULE_NAME = "11_deep_learning_and_rl"
TITLE = "Deep Learning & Reinforcement Learning"
DESCRIPTION = (
    "Keras/TensorFlow neural networks (MLP, CNN, ResNet-style residual CNN, "
    "RNN/LSTM/GRU, Transformer attention, Autoencoder, VAE, GAN) plus tabular "
    "Q-learning and a Deep Q-Network on a gridworld."
)
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / MODULE_NAME

TRADEOFFS = [
    {
        "algorithm": "MLP Classifier",
        "production_status": "[Production Workhorse]",
        "training_speed": "Moderate on CPU; fast on GPU, vectorised matrix multiplies",
        "inference_latency": "Microseconds–milliseconds depending on width/depth",
        "scalability": "High; mini-batch training and GPU acceleration",
        "missing_values": "No — impute and scale first",
        "interpretability": "Low–moderate (weights/saliency/Integrated Gradients)",
        "key_hyperparameters": "hidden units, activation, dropout, learning rate, batch size, epochs",
    },
    {
        "algorithm": "MLP Regressor",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; small dense networks converge quickly on tabular data",
        "inference_latency": "Microseconds–milliseconds",
        "scalability": "High; benefits from GPU for very wide layers",
        "missing_values": "No — impute and standardise features/target",
        "interpretability": "Low–moderate (feature attribution, partial dependence)",
        "key_hyperparameters": "depth, width, activation, learning rate, target scaling, epochs",
    },
    {
        "algorithm": "Convolutional Neural Network (CNN)",
        "production_status": "[Production Workhorse]",
        "training_speed": "Moderate–slow on CPU; fast on GPU",
        "inference_latency": "Low–moderate; convolutions are highly optimised",
        "scalability": "High for images/spectrograms; parameter sharing reduces weights",
        "missing_values": "No — normalise pixels first",
        "interpretability": "Low (feature maps, saliency maps, Grad-CAM)",
        "key_hyperparameters": "filters, kernel size, pooling, stride, depth, dropout",
    },
    {
        "algorithm": "Residual CNN (ResNet-style)",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; skip connections add a small overhead",
        "inference_latency": "Low–moderate",
        "scalability": "High; enables training much deeper networks",
        "missing_values": "No — normalise inputs first",
        "interpretability": "Low–moderate (residual blocks, saliency)",
        "key_hyperparameters": "blocks, filters, kernel size, normalization, residual scaling",
    },
    {
        "algorithm": "SimpleRNN",
        "production_status": "[Foundational]",
        "training_speed": "Moderate; sequential dependency limits parallelism",
        "inference_latency": "Low–moderate (sequential steps)",
        "scalability": "Limited by vanishing/exploding gradients over long sequences",
        "missing_values": "No — impute/resample sequences first",
        "interpretability": "Low–moderate (hidden-state probing)",
        "key_hyperparameters": "units, sequence length, activation, return_sequences",
    },
    {
        "algorithm": "LSTM",
        "production_status": "[Production Workhorse]",
        "training_speed": "Slow–moderate; gated state updates are sequential",
        "inference_latency": "Moderate (step-by-step or cached state)",
        "scalability": "Good for long sequences; GPU helps but recurrence is less parallel",
        "missing_values": "No — handle explicitly in sequence preprocessing",
        "interpretability": "Low–moderate (gate diagnostics, attention)",
        "key_hyperparameters": "units, return_sequences, dropout, recurrent_dropout, sequence length",
    },
    {
        "algorithm": "GRU",
        "production_status": "[Production Workhorse]",
        "training_speed": "Moderate; fewer gates than LSTM, usually faster",
        "inference_latency": "Moderate (sequential steps)",
        "scalability": "Good for long sequences; lighter memory than LSTM",
        "missing_values": "No — handle explicitly in sequence preprocessing",
        "interpretability": "Low–moderate (update/reset gates)",
        "key_hyperparameters": "units, return_sequences, reset_after, dropout, sequence length",
    },
    {
        "algorithm": "Transformer Encoder",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast on GPU (parallel self-attention); moderate on CPU for short sequences",
        "inference_latency": "Low–moderate; quadratic attention cost in sequence length",
        "scalability": "Excellent with parallel hardware; O(n²) attention for long sequences",
        "missing_values": "No — pad/mask missing steps explicitly",
        "interpretability": "Moderate (attention weights), but not causal",
        "key_hyperparameters": "model dimension, attention heads, feed-forward width, layers, positional encoding",
    },
    {
        "algorithm": "Autoencoder",
        "production_status": "[Specialized]",
        "training_speed": "Fast for small dense input layers",
        "inference_latency": "Microseconds (encoder only)",
        "scalability": "High; bottleneck size controls compression",
        "missing_values": "No — impute or treat missingness as input mask",
        "interpretability": "Moderate (latent representation + reconstruction error)",
        "key_hyperparameters": "latent dimension, hidden layers, activation, reconstruction loss, epochs",
    },
    {
        "algorithm": "Variational Autoencoder (VAE)",
        "production_status": "[Specialized]",
        "training_speed": "Moderate; same cost as AE plus KL term and sampling",
        "inference_latency": "Microseconds for encode/decode",
        "scalability": "High; stochastic latent prior enables sampling",
        "missing_values": "No — impute first",
        "interpretability": "Moderate–low (latent factors/ELBO); posterior collapse caveat",
        "key_hyperparameters": "latent dimension, KL weight, hidden layers, learning rate, epochs",
    },
    {
        "algorithm": "Generative Adversarial Network (GAN)",
        "production_status": "[Specialized]",
        "training_speed": "Moderate–slow; adversarial inner loop is unstable",
        "inference_latency": "Microseconds from generator",
        "scalability": "Good with GPU; sensitive to architecture/batch/lr balance",
        "missing_values": "No — data must be complete for adversary training",
        "interpretability": "Low (latent space, discriminator scores)",
        "key_hyperparameters": "latent dim, generator/discriminator depth, lr, beta1, steps, batch size",
    },
    {
        "algorithm": "Tabular Q-Learning",
        "production_status": "[Foundational]",
        "training_speed": "Very fast for small discrete state/action spaces",
        "inference_latency": "Microseconds (table lookup)",
        "scalability": "Limited; state space grows combinatorially with state variables",
        "missing_values": "Not applicable for discrete tables",
        "interpretability": "High (Q-values per state/action)",
        "key_hyperparameters": "learning rate, discount, epsilon decay, episodes",
    },
    {
        "algorithm": "Deep Q-Network (DQN)",
        "production_status": "[Specialized]",
        "training_speed": "Slow–moderate; replay buffer and target-network updates",
        "inference_latency": "Low–moderate (single forward pass)",
        "scalability": "Good for continuous/high-dimensional state representations",
        "missing_values": "No — encode state features consistently",
        "interpretability": "Low–moderate (Q-value inspection, occupancy)",
        "key_hyperparameters": "replay size, batch size, epsilon schedule, target update, network size",
    },
]


def _import_tf() -> tuple[Any, Any]:
    """Import TensorFlow/Keras lazily with an actionable error message."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        import tensorflow as tf  # type: ignore
        import keras  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on optional install
        raise ImportError(
            "Module 11 needs TensorFlow (and its Keras API). "
            "Install it with: pip install -r requirements-dl.txt"
        ) from exc
    tf.get_logger().setLevel("ERROR")
    return tf, keras


def load_data() -> dict[str, Any]:
    """Load the datasets used by the deep-learning and RL experiments."""
    cancer_X, cancer_y = load_breast_cancer_data()
    digits_X, digits_y = load_digits_data()
    housing_X, housing_y = load_california_housing()
    seq_X, seq_y = load_synthetic_sequence_data()
    gan_real = load_synthetic_gan_2d()
    return {
        "cancer": (cancer_X, cancer_y),
        "digits": (digits_X, digits_y),
        "housing": (housing_X, housing_y),
        "sequences": (seq_X, seq_y),
        "gan_real": gan_real,
    }


def preprocess(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[StandardScaler, np.ndarray, np.ndarray]:
    """Median/standard scaling helper for tabular MLP features."""
    scaler = StandardScaler()
    return scaler, scaler.fit_transform(X_train.to_numpy(dtype=float)), scaler.transform(X_test.to_numpy(dtype=float))


def _numeric_schema(X: pd.DataFrame) -> dict[str, Any]:
    fields = []
    for col in X.columns:
        vals = X[col].astype(float)
        mean = float(vals.mean())
        std = float(vals.std()) or 1.0
        fields.append(
            {
                "name": col,
                "label": col.replace("_", " ").title(),
                "type": "number",
                "default": round(mean, 3),
                "min": round(float(vals.min()) * 0.5, 3),
                "max": round(float(vals.max()) * 1.5, 3),
                "step": round(max(std / 100.0, 0.001), 4),
            }
        )
    return {"fields": fields}


def _metrics_row(
    algorithm: str,
    task: str,
    dataset: str,
    status: str,
    fit_time: float,
    predict_time: float,
    **metrics: Any,
) -> dict[str, Any]:
    return {
        "algorithm": algorithm,
        "task": task,
        "dataset": dataset,
        "production_status": status,
        "accuracy": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "f1": np.nan,
        "roc_auc": np.nan,
        "pr_auc": np.nan,
        "log_loss": np.nan,
        "brier_score": np.nan,
        "rmse": np.nan,
        "mae": np.nan,
        "mape": np.nan,
        "r2": np.nan,
        "reconstruction_mse": np.nan,
        "distribution_distance": np.nan,
        "success_rate": np.nan,
        "mean_return": np.nan,
        "fit_time_s": fit_time,
        "predict_time_s": predict_time,
        **metrics,
    }


class _GridWorld:
    """Tiny deterministic 4×4 gridworld for Q-learning / DQN demos."""

    def __init__(self, size: int = 4) -> None:
        self.size = size
        self.n_states = size * size
        self.goal = (size - 1, size - 1)
        self.n_actions = 4
        self.pos = (0, 0)
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.pos = (0, 0)
        self.steps = 0
        return self.state()

    def state(self) -> np.ndarray:
        one_hot = np.zeros(self.n_states, dtype="float32")
        one_hot[self.pos[0] * self.size + self.pos[1]] = 1.0
        return one_hot

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        row, col = self.pos
        if action == 0:
            row = max(0, row - 1)
        elif action == 1:
            col = min(self.size - 1, col + 1)
        elif action == 2:
            row = min(self.size - 1, row + 1)
        else:
            col = max(0, col - 1)
        self.pos = (row, col)
        self.steps += 1
        if self.pos == self.goal:
            return self.state(), 1.0, True
        return self.state(), -0.04, self.steps >= 40


def _evaluate_rl(policy_act: Any, episodes: int = 50) -> tuple[float, float]:
    env = _GridWorld()
    successes = 0
    returns = []
    for _ in range(episodes):
        state = env.reset()
        done = False
        total = 0.0
        while not done:
            action = int(policy_act(state))
            state, reward, done = env.step(action)
            total += reward
        successes += int(env.pos == env.goal)
        returns.append(total)
    return successes / episodes, float(np.mean(returns))


def _seed_keras(tf: Any, keras: Any) -> None:
    _ = tf
    keras.utils.set_random_seed(RANDOM_STATE)


def train_and_benchmark(data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train and evaluate every deep-learning / RL algorithm."""
    tf, keras = _import_tf()
    data = data or load_data()
    _seed_keras(tf, keras)

    rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}
    histories: dict[str, Any] = {}
    predictions: dict[str, Any] = {}
    plots_data: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. MLP classifier — Breast Cancer Wisconsin
    # ------------------------------------------------------------------
    X_c, y_c = data["cancer"]
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        X_c, y_c, test_size=0.2, stratify=y_c, random_state=RANDOM_STATE
    )
    scaler_c, Xc_tr_s, Xc_te_s = preprocess(Xc_tr, Xc_te)
    _seed_keras(tf, keras)
    mlp_clf = keras.Sequential(
        [
            keras.Input(shape=(Xc_tr_s.shape[1],)),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    mlp_clf.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    t0 = time.perf_counter()
    hist = mlp_clf.fit(
        Xc_tr_s,
        yc_tr.to_numpy(),
        validation_split=0.1,
        epochs=25,
        batch_size=32,
        verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
    )
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    prob = mlp_clf.predict(Xc_te_s, verbose=0).ravel()
    pred = (prob >= 0.5).astype(int)
    predict_time = time.perf_counter() - t0
    metrics = classification_metrics(yc_te, pred, prob)
    models["MLP Classifier"] = {"model": mlp_clf, "scaler": scaler_c, "threshold": 0.5}
    predictions = {"y_true": np.asarray(yc_te), "y_prob": prob, "y_pred": pred}
    histories["MLP Classifier"] = hist.history
    rows.append(
        _metrics_row(
            "MLP Classifier",
            "classification",
            "Breast Cancer Wisconsin",
            "[Production Workhorse]",
            fit_time,
            predict_time,
            **metrics,
        )
    )

    # ------------------------------------------------------------------
    # 2. MLP regressor — California Housing subset
    # ------------------------------------------------------------------
    X_h, y_h = data["housing"]
    idx = X_h.sample(n=min(4000, len(X_h)), random_state=RANDOM_STATE).index
    X_h_sub = X_h.loc[idx].reset_index(drop=True)
    y_h_sub = y_h.loc[idx].reset_index(drop=True)
    Xh_tr, Xh_te, yh_tr, yh_te = train_test_split(
        X_h_sub, y_h_sub, test_size=0.2, random_state=RANDOM_STATE
    )
    sx = StandardScaler()
    sy = StandardScaler()
    Xh_tr_s = sx.fit_transform(Xh_tr.to_numpy(dtype=float))
    Xh_te_s = sx.transform(Xh_te.to_numpy(dtype=float))
    yh_tr_s = sy.fit_transform(yh_tr.to_numpy(dtype=float).reshape(-1, 1)).ravel()
    _seed_keras(tf, keras)
    mlp_reg = keras.Sequential(
        [
            keras.Input(shape=(Xh_tr_s.shape[1],)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(1),
        ]
    )
    mlp_reg.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    t0 = time.perf_counter()
    hist = mlp_reg.fit(
        Xh_tr_s,
        yh_tr_s,
        validation_split=0.1,
        epochs=40,
        batch_size=64,
        verbose=0,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)],
    )
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred_scaled = mlp_reg.predict(Xh_te_s, verbose=0).ravel()
    pred_h = sy.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
    predict_time = time.perf_counter() - t0
    metrics = regression_metrics(yh_te, pred_h)
    models["MLP Regressor"] = {"model": mlp_reg, "scaler_x": sx, "scaler_y": sy}
    histories["MLP Regressor"] = hist.history
    plots_data["housing_regression"] = {"y_true": np.asarray(yh_te), "y_pred": pred_h}
    rows.append(
        _metrics_row(
            "MLP Regressor",
            "regression",
            "California Housing (4,000-row subsample)",
            "[Specialized]",
            fit_time,
            predict_time,
            **metrics,
        )
    )

    # ------------------------------------------------------------------
    # 3. CNN on 8×8 digits
    # ------------------------------------------------------------------
    X_d, y_d = data["digits"]
    Xd_all = X_d.to_numpy(dtype="float32").reshape(-1, 8, 8, 1) / 16.0
    yd_all = y_d.to_numpy(dtype="int64")
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(
        Xd_all, yd_all, test_size=0.2, stratify=yd_all, random_state=RANDOM_STATE
    )
    _seed_keras(tf, keras)
    cnn = keras.Sequential(
        [
            keras.Input(shape=(8, 8, 1)),
            keras.layers.Conv2D(16, 3, activation="relu", padding="same"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
            keras.layers.MaxPooling2D(2),
            keras.layers.Flatten(),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(10, activation="softmax"),
        ]
    )
    cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.perf_counter()
    hist = cnn.fit(Xd_tr, yd_tr, validation_split=0.1, epochs=12, batch_size=64, verbose=0)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    proba_d = cnn.predict(Xd_te, verbose=0)
    pred_d = proba_d.argmax(axis=1)
    predict_time = time.perf_counter() - t0
    metrics = classification_metrics(yd_te, pred_d, proba_d)
    models["Convolutional Neural Network (CNN)"] = {"model": cnn, "input": "8x8x1"}
    histories["Convolutional Neural Network (CNN)"] = hist.history
    plots_data["digits_cnn"] = {"y_true": yd_te, "y_pred": pred_d}
    rows.append(
        _metrics_row(
            "Convolutional Neural Network (CNN)",
            "image_classification",
            "8×8 Digits (10 classes)",
            "[Production Workhorse]",
            fit_time,
            predict_time,
            **metrics,
        )
    )

    # ------------------------------------------------------------------
    # 4. ResNet-style residual CNN on digits
    # ------------------------------------------------------------------
    _seed_keras(tf, keras)
    res_in = keras.Input(shape=(8, 8, 1))
    rx = keras.layers.Conv2D(16, 3, activation="relu", padding="same")(res_in)
    for _ in range(2):
        shortcut = rx
        block = keras.layers.Conv2D(16, 3, activation="relu", padding="same")(rx)
        block = keras.layers.Conv2D(16, 3, padding="same")(block)
        rx = keras.layers.ReLU()(keras.layers.Add()([shortcut, block]))
    rx = keras.layers.GlobalAveragePooling2D()(rx)
    rx = keras.layers.Dense(64, activation="relu")(rx)
    res_out = keras.layers.Dense(10, activation="softmax")(rx)
    resnet = keras.Model(res_in, res_out, name="digits_residual_cnn")
    resnet.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.perf_counter()
    hist = resnet.fit(Xd_tr, yd_tr, validation_split=0.1, epochs=18, batch_size=64, verbose=0)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    proba_r = resnet.predict(Xd_te, verbose=0)
    pred_r = proba_r.argmax(axis=1)
    predict_time = time.perf_counter() - t0
    metrics = classification_metrics(yd_te, pred_r, proba_r)
    models["Residual CNN (ResNet-style)"] = {"model": resnet, "input": "8x8x1"}
    histories["Residual CNN (ResNet-style)"] = hist.history
    rows.append(
        _metrics_row(
            "Residual CNN (ResNet-style)",
            "image_classification",
            "8×8 Digits (10 classes)",
            "[Specialized]",
            fit_time,
            predict_time,
            **metrics,
        )
    )

    # ------------------------------------------------------------------
    # 5-8. Sequence models — synthetic waveform classification
    # ------------------------------------------------------------------
    X_seq, y_seq = data["sequences"]
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(
        X_seq, y_seq, test_size=0.2, stratify=y_seq, random_state=RANDOM_STATE
    )
    seq_len = Xs_tr.shape[1]
    for algo_name, layer_factory, status, epochs in [
        ("SimpleRNN", lambda: keras.layers.SimpleRNN(32), "[Foundational]", 20),
        ("LSTM", lambda: keras.layers.LSTM(32), "[Production Workhorse]", 20),
        ("GRU", lambda: keras.layers.GRU(32), "[Production Workhorse]", 20),
    ]:
        _seed_keras(tf, keras)
        seq_model = keras.Sequential(
            [
                keras.Input(shape=(seq_len, 1)),
                layer_factory(),
                keras.layers.Dense(3, activation="softmax"),
            ]
        )
        seq_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        t0 = time.perf_counter()
        hist = seq_model.fit(Xs_tr, ys_tr, validation_split=0.1, epochs=epochs, batch_size=32, verbose=0)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        proba_s = seq_model.predict(Xs_te, verbose=0)
        pred_s = proba_s.argmax(axis=1)
        predict_time = time.perf_counter() - t0
        metrics = classification_metrics(ys_te, pred_s, proba_s)
        models[algo_name] = {"model": seq_model, "input": f"{seq_len}x1"}
        histories[algo_name] = hist.history
        rows.append(
            _metrics_row(
                algo_name,
                "sequence_classification",
                "Synthetic sinusoidal waveforms (3 classes)",
                status,
                fit_time,
                predict_time,
                **metrics,
            )
        )
        if algo_name == "GRU":
            plots_data["sequence_predictions"] = {"y_true": ys_te, "y_pred": pred_s, "y_proba": proba_s}

    # Transformer encoder (self-attention) on the same sequences
    _seed_keras(tf, keras)
    trans_in = keras.Input(shape=(seq_len, 1))
    tx = keras.layers.Conv1D(16, 3, padding="same", activation="relu")(trans_in)
    pos = keras.layers.Embedding(seq_len, 16)(tf.range(seq_len))
    pos = keras.ops.expand_dims(pos, axis=0)
    tx = keras.layers.Add()([tx, pos])
    tx = keras.layers.LayerNormalization()(tx)
    attn = keras.layers.MultiHeadAttention(num_heads=2, key_dim=8)(tx, tx)
    tx = keras.layers.Add()([tx, attn])
    tx = keras.layers.LayerNormalization()(tx)
    ffn = keras.layers.Dense(32, activation="relu")(tx)
    ffn = keras.layers.Dense(16)(ffn)
    tx = keras.layers.Add()([tx, ffn])
    tx = keras.layers.LayerNormalization()(tx)
    tx = keras.layers.GlobalMaxPooling1D()(tx)
    trans_out = keras.layers.Dense(3, activation="softmax")(tx)
    transformer = keras.Model(trans_in, trans_out, name="sequence_transformer_encoder")
    transformer.compile(
        optimizer=keras.optimizers.Adam(2e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    t0 = time.perf_counter()
    hist = transformer.fit(Xs_tr, ys_tr, validation_split=0.1, epochs=22, batch_size=32, verbose=0)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    proba_t = transformer.predict(Xs_te, verbose=0)
    pred_t = proba_t.argmax(axis=1)
    predict_time = time.perf_counter() - t0
    metrics = classification_metrics(ys_te, pred_t, proba_t)
    models["Transformer Encoder"] = {"model": transformer, "input": f"{seq_len}x1"}
    histories["Transformer Encoder"] = hist.history
    rows.append(
        _metrics_row(
            "Transformer Encoder",
            "sequence_classification",
            "Synthetic sinusoidal waveforms (3 classes)",
            "[Production Workhorse]",
            fit_time,
            predict_time,
            **metrics,
        )
    )

    # ------------------------------------------------------------------
    # 9. Autoencoder on digits
    # ------------------------------------------------------------------
    Xd_dense = X_d.to_numpy(dtype="float32") / 16.0
    Xa_tr, Xa_te = train_test_split(Xd_dense, test_size=0.2, random_state=RANDOM_STATE)
    _seed_keras(tf, keras)
    ae_in = keras.Input(shape=(64,))
    ae_enc = keras.layers.Dense(32, activation="relu")(ae_in)
    ae_latent = keras.layers.Dense(8, activation="relu")(ae_enc)
    ae_dec = keras.layers.Dense(32, activation="relu")(ae_latent)
    ae_out = keras.layers.Dense(64, activation="sigmoid")(ae_dec)
    autoencoder = keras.Model(ae_in, ae_out, name="dense_autoencoder")
    encoder_ae = keras.Model(ae_in, ae_latent)
    autoencoder.compile(optimizer="adam", loss="mse")
    t0 = time.perf_counter()
    hist = autoencoder.fit(
        Xa_tr, Xa_tr, validation_split=0.1, epochs=15, batch_size=64, verbose=0
    )
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    ae_recon = autoencoder.predict(Xa_te, verbose=0)
    ae_mse = float(np.mean((ae_recon - Xa_te) ** 2))
    predict_time = time.perf_counter() - t0
    models["Autoencoder"] = {"encoder": encoder_ae, "latent_dim": 8}
    histories["Autoencoder"] = hist.history
    plots_data["digits_reconstruction"] = {
        "original": Xa_te[:8],
        "autoencoder": ae_recon[:8],
    }
    rows.append(
        _metrics_row(
            "Autoencoder",
            "representation_learning",
            "8×8 Digits (64 features)",
            "[Specialized]",
            fit_time,
            predict_time,
            reconstruction_mse=ae_mse,
            latent_dim=8,
        )
    )

    # ------------------------------------------------------------------
    # 10. Variational Autoencoder (custom layer + GradientTape loop)
    # ------------------------------------------------------------------
    class _Sampling(keras.layers.Layer):
        def call(self, inputs: Any) -> Any:
            z_mean, z_log_var = inputs
            epsilon = tf.random.normal(tf.shape(z_mean))
            return z_mean + tf.exp(0.5 * z_log_var) * epsilon

    _seed_keras(tf, keras)
    latent_dim = 8
    vae_in = keras.Input(shape=(64,))
    vh = keras.layers.Dense(32, activation="relu")(vae_in)
    z_mean = keras.layers.Dense(latent_dim, name="z_mean")(vh)
    z_log_var = keras.layers.Dense(latent_dim, name="z_log_var")(vh)
    z_sample = _Sampling()([z_mean, z_log_var])
    dec_in = keras.Input(shape=(latent_dim,))
    dh = keras.layers.Dense(32, activation="relu")(dec_in)
    dec_out = keras.layers.Dense(64, activation="sigmoid")(dh)
    vae_encoder = keras.Model(vae_in, [z_mean, z_log_var], name="vae_encoder")
    vae_decoder = keras.Model(dec_in, dec_out, name="vae_decoder")
    vae = keras.Model(vae_in, vae_decoder(z_sample), name="variational_autoencoder")
    vae_opt = keras.optimizers.Adam(1e-3)

    @tf.function
    def vae_train_step(batch: Any) -> Any:
        with tf.GradientTape() as tape:
            zm, zlv = vae_encoder(batch, training=True)
            z_s = zm + tf.exp(0.5 * zlv) * tf.random.normal(tf.shape(zm))
            recon = vae_decoder(z_s, training=True)
            rec_loss = tf.reduce_mean(tf.reduce_sum(tf.square(batch - recon), axis=1))
            kl_loss = 0.5 * tf.reduce_mean(
                tf.reduce_sum(tf.square(zm) + tf.exp(zlv) - 1.0 - zlv, axis=1)
            )
            loss = rec_loss + 0.01 * kl_loss
        grads = tape.gradient(loss, vae.trainable_weights)
        vae_opt.apply_gradients(zip(grads, vae.trainable_weights))
        return loss

    t0 = time.perf_counter()
    ds = (
        tf.data.Dataset.from_tensor_slices(tf.convert_to_tensor(Xa_tr))
        .shuffle(len(Xa_tr), seed=RANDOM_STATE)
        .batch(64)
    )
    vae_losses = []
    for _epoch in range(20):
        epoch_losses = []
        for batch in ds:
            epoch_losses.append(float(vae_train_step(batch)))
        vae_losses.append(float(np.mean(epoch_losses)))
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    vae_mean, _ = vae_encoder(Xa_te, training=False)
    vae_recon = vae_decoder(vae_mean, training=False).numpy()
    vae_mse = float(np.mean((vae_recon - Xa_te) ** 2))
    predict_time = time.perf_counter() - t0
    models["Variational Autoencoder (VAE)"] = {"latent_dim": latent_dim}
    histories["Variational Autoencoder (VAE)"] = {"loss": vae_losses}
    plots_data["digits_reconstruction"]["vae"] = vae_recon[:8]
    rows.append(
        _metrics_row(
            "Variational Autoencoder (VAE)",
            "generative_representation_learning",
            "8×8 Digits (64 features)",
            "[Specialized]",
            fit_time,
            predict_time,
            reconstruction_mse=vae_mse,
            latent_dim=latent_dim,
        )
    )

    # ------------------------------------------------------------------
    # 11. GAN on 2-D eight-Gaussians ring
    # ------------------------------------------------------------------
    real_2d = np.asarray(data["gan_real"], dtype="float32")
    _seed_keras(tf, keras)
    gan_latent = 8
    generator = keras.Sequential(
        [
            keras.Input(shape=(gan_latent,)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(2),
        ],
        name="gan_generator",
    )
    discriminator = keras.Sequential(
        [
            keras.Input(shape=(2,)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(1),
        ],
        name="gan_discriminator",
    )
    bce = keras.losses.BinaryCrossentropy(from_logits=True)
    g_opt = keras.optimizers.Adam(2e-4, beta_1=0.5)
    d_opt = keras.optimizers.Adam(2e-4, beta_1=0.5)

    @tf.function
    def gan_train_step(real_batch: Any) -> Any:
        z = tf.random.normal((64, gan_latent))
        with tf.GradientTape() as tape:
            fake = generator(z, training=True)
            real_logits = discriminator(real_batch, training=True)
            fake_logits = discriminator(fake, training=True)
            d_loss = bce(tf.ones_like(real_logits), real_logits) + bce(
                tf.zeros_like(fake_logits), fake_logits
            )
        d_grads = tape.gradient(d_loss, discriminator.trainable_weights)
        d_opt.apply_gradients(zip(d_grads, discriminator.trainable_weights))

        z = tf.random.normal((64, gan_latent))
        with tf.GradientTape() as tape:
            fake = generator(z, training=True)
            fake_logits = discriminator(fake, training=False)
            g_loss = bce(tf.ones_like(fake_logits), fake_logits)
        g_grads = tape.gradient(g_loss, generator.trainable_weights)
        g_opt.apply_gradients(zip(g_grads, generator.trainable_weights))
        return d_loss, g_loss

    t0 = time.perf_counter()
    rng = np.random.default_rng(RANDOM_STATE)
    gan_d_losses, gan_g_losses = [], []
    gan_steps = 2500
    for _step in range(gan_steps):
        idx = rng.integers(0, len(real_2d), size=64)
        d_loss, g_loss = gan_train_step(tf.convert_to_tensor(real_2d[idx]))
        if _step % 100 == 0:
            gan_d_losses.append(float(d_loss))
            gan_g_losses.append(float(g_loss))
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    generated = generator(tf.random.normal((500, gan_latent)), training=False).numpy()
    predict_time = time.perf_counter() - t0
    real_eval = real_2d[:500]
    try:
        from scipy.spatial.distance import cdist

        dist = (
            2.0 * cdist(real_eval, generated).mean()
            - cdist(real_eval, real_eval).mean()
            - cdist(generated, generated).mean()
        )
    except Exception:
        dist = float("nan")
    models["Generative Adversarial Network (GAN)"] = {
        "generator": generator,
        "discriminator": discriminator,
        "latent_dim": gan_latent,
    }
    histories["Generative Adversarial Network (GAN)"] = {
        "d_loss": gan_d_losses,
        "g_loss": gan_g_losses,
    }
    plots_data["gan"] = {"real": real_eval, "generated": generated}
    rows.append(
        _metrics_row(
            "Generative Adversarial Network (GAN)",
            "generative_modeling",
            "2-D eight-Gaussians ring",
            "[Specialized]",
            fit_time,
            predict_time,
            distribution_distance=float(dist),
        )
    )

    # ------------------------------------------------------------------
    # 12. Tabular Q-Learning
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    env_q = _GridWorld()
    q_table = np.zeros((env_q.n_states, env_q.n_actions), dtype=float)
    q_returns = []
    rng_q = np.random.default_rng(RANDOM_STATE)
    for _episode in range(200):
        state = env_q.reset()
        state_idx = int(np.argmax(state))
        done = False
        total = 0.0
        while not done:
            if rng_q.random() < 0.3:
                action = int(rng_q.integers(env_q.n_actions))
            else:
                action = int(np.argmax(q_table[state_idx]))
            next_state, reward, done = env_q.step(action)
            next_idx = int(np.argmax(next_state))
            target = reward if done else reward + 0.95 * float(np.max(q_table[next_idx]))
            q_table[state_idx, action] += 0.1 * (target - q_table[state_idx, action])
            state_idx = next_idx
            total += reward
        q_returns.append(total)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    success_q, mean_return_q = _evaluate_rl(
        lambda s: int(np.argmax(q_table[int(np.argmax(s))])), episodes=50
    )
    predict_time = time.perf_counter() - t0
    models["Tabular Q-Learning"] = {"q_table": q_table}
    histories["Tabular Q-Learning"] = {"episode_return": q_returns}
    rows.append(
        _metrics_row(
            "Tabular Q-Learning",
            "reinforcement_learning",
            "4×4 GridWorld (discrete states)",
            "[Foundational]",
            fit_time,
            predict_time,
            success_rate=success_q,
            mean_return=mean_return_q,
        )
    )

    # ------------------------------------------------------------------
    # 13. Deep Q-Network (DQN)
    # ------------------------------------------------------------------
    _seed_keras(tf, keras)
    n_states = 16
    n_actions = 4
    q_network = keras.Sequential(
        [
            keras.Input(shape=(n_states,)),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(n_actions),
        ]
    )
    target_network = keras.Sequential(
        [
            keras.Input(shape=(n_states,)),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(n_actions),
        ]
    )
    target_network.set_weights(q_network.get_weights())
    dqn_opt = keras.optimizers.Adam(1e-3)

    @tf.function
    def dqn_train_step(
        states: Any, actions: Any, rewards: Any, next_states: Any, dones: Any
    ) -> Any:
        with tf.GradientTape() as tape:
            q_values = q_network(states, training=True)
            idx = tf.stack([tf.range(tf.shape(actions)[0]), actions], axis=1)
            chosen = tf.gather_nd(q_values, idx)
            next_q = tf.reduce_max(target_network(next_states, training=False), axis=1)
            targets = rewards + 0.95 * (1.0 - dones) * next_q
            loss = tf.reduce_mean(tf.square(targets - chosen))
        grads = tape.gradient(loss, q_network.trainable_weights)
        dqn_opt.apply_gradients(zip(grads, q_network.trainable_weights))
        return loss

    env_dqn = _GridWorld()
    replay: list[tuple[np.ndarray, int, float, np.ndarray, float]] = []
    rng_dqn = np.random.default_rng(RANDOM_STATE)
    dqn_returns = []
    t0 = time.perf_counter()
    for episode in range(250):
        state = env_dqn.reset()
        done = False
        total = 0.0
        eps = max(0.05, 1.0 - episode / 220.0)
        while not done:
            if rng_dqn.random() < eps:
                action = int(rng_dqn.integers(n_actions))
            else:
                action = int(
                    q_network(state[None, :], training=False).numpy()[0].argmax()
                )
            next_state, reward, done = env_dqn.step(action)
            replay.append((state, action, reward, next_state, float(done)))
            if len(replay) > 5000:
                replay.pop(0)
            state = next_state
            total += reward
        dqn_returns.append(total)
        if len(replay) >= 32 and episode % 2 == 0:
            idx = rng_dqn.integers(0, len(replay), size=32)
            batch = [replay[i] for i in idx]
            dqn_train_step(
                tf.convert_to_tensor(np.asarray([b[0] for b in batch], dtype="float32")),
                tf.convert_to_tensor(np.asarray([b[1] for b in batch], dtype="int32")),
                tf.convert_to_tensor(np.asarray([b[2] for b in batch], dtype="float32")),
                tf.convert_to_tensor(np.asarray([b[3] for b in batch], dtype="float32")),
                tf.convert_to_tensor(np.asarray([b[4] for b in batch], dtype="float32")),
            )
        if episode % 10 == 0:
            target_network.set_weights(q_network.get_weights())
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    success_dqn, mean_return_dqn = _evaluate_rl(
        lambda s: int(q_network(s[None, :], training=False).numpy()[0].argmax()),
        episodes=50,
    )
    predict_time = time.perf_counter() - t0
    models["Deep Q-Network (DQN)"] = {"model": q_network}
    histories["Deep Q-Network (DQN)"] = {"episode_return": dqn_returns}
    rows.append(
        _metrics_row(
            "Deep Q-Network (DQN)",
            "reinforcement_learning",
            "4×4 GridWorld (one-hot states)",
            "[Specialized]",
            fit_time,
            predict_time,
            success_rate=success_dqn,
            mean_return=mean_return_dqn,
        )
    )

    benchmark = pd.DataFrame(rows)
    return {
        "benchmark": benchmark,
        "models": models,
        "predictions": predictions,
        "histories": histories,
        "plots_data": plots_data,
        "input_schema": _numeric_schema(X_c),
    }


def save_artifacts(results: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist benchmark metrics, models, metadata, history and diagnostic plots."""
    import matplotlib.pyplot as plt

    out = Path(output_dir) if output_dir is not None else ARTIFACT_DIR
    (out / "plots").mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"

    benchmark: pd.DataFrame = results["benchmark"]
    benchmark.to_csv(out / "benchmark.csv", index=False)
    joblib.dump(results["models"], out / "models.joblib")
    pd.DataFrame(results["predictions"]).to_csv(out / "predictions.csv", index=False)

    histories = results.get("histories", {})
    plots_data = results.get("plots_data", {})

    try:
        # Training curves: losses of supervised / generative models
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for name, hist in histories.items():
            if "loss" in hist:
                axes[0].plot(hist["loss"], label=name, lw=1.5)
            if "val_loss" in hist and name in {"MLP Classifier", "Convolutional Neural Network (CNN)"}:
                axes[1].plot(hist["val_loss"], label=name, lw=1.5)
        axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
        axes[0].legend(fontsize=7)
        axes[1].set(title="Validation loss (selected models)", xlabel="Epoch", ylabel="Loss")
        axes[1].legend(fontsize=7)
        fig.suptitle("Deep-learning training curves", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(plots_dir / "training_curves.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # MLP classifier ROC / PR
        pred = results["predictions"]
        plot_roc_pr_curves(
            pred["y_true"],
            {"MLP Classifier": pred["y_prob"]},
            plots_dir / "mlp_roc_pr.png",
            title="MLP Classifier — Breast Cancer",
        )

        # CNN confusion matrix
        if "digits_cnn" in plots_data:
            plot_confusion_matrix(
                plots_data["digits_cnn"]["y_true"],
                plots_data["digits_cnn"]["y_pred"],
                labels=range(10),
                output_path=plots_dir / "digits_confusion.png",
                title="CNN — 8×8 digits confusion matrix",
            )

        # Autoencoder / VAE reconstructions
        if "digits_reconstruction" in plots_data:
            rec = plots_data["digits_reconstruction"]
            fig, axes = plt.subplots(3, 8, figsize=(12, 5))
            for row_idx, (label, images) in enumerate(
                [
                    ("Original", rec["original"]),
                    ("Autoencoder", rec["autoencoder"]),
                    ("VAE", rec["vae"]),
                ]
            ):
                for col_idx in range(8):
                    ax = axes[row_idx, col_idx]
                    ax.imshow(images[col_idx].reshape(8, 8), cmap="gray", vmin=0, vmax=1)
                    ax.axis("off")
                    if col_idx == 0:
                        ax.set_title(label, fontsize=9, loc="left")
            fig.suptitle("Digits reconstruction: original / Autoencoder / VAE", fontsize=13, fontweight="bold")
            fig.tight_layout()
            fig.savefig(plots_dir / "reconstructions.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

        # GAN scatter
        if "gan" in plots_data:
            fig, ax = plt.subplots(figsize=(6.4, 5.6))
            ax.scatter(
                plots_data["gan"]["real"][:, 0],
                plots_data["gan"]["real"][:, 1],
                s=14,
                alpha=0.55,
                color="#2563eb",
                label="Real",
            )
            ax.scatter(
                plots_data["gan"]["generated"][:, 0],
                plots_data["gan"]["generated"][:, 1],
                s=14,
                alpha=0.55,
                color="#dc2626",
                label="Generated",
            )
            ax.set(title="GAN samples vs real 2-D mixture", xlabel="x1", ylabel="x2")
            ax.legend()
            fig.tight_layout()
            fig.savefig(plots_dir / "gan_samples.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

        # RL learning curves
        rl_histories = histories
        fig, ax = plt.subplots(figsize=(9, 4.6))
        for name in ["Tabular Q-Learning", "Deep Q-Network (DQN)"]:
            returns = rl_histories.get(name, {}).get("episode_return", [])
            if returns:
                window = max(1, min(20, len(returns) // 5))
                smooth = (
                    pd.Series(returns)
                    .rolling(window=window, min_periods=1)
                    .mean()
                    .to_numpy()
                )
                ax.plot(smooth, label=f"{name} (rolling {window})", lw=1.6)
        ax.set(title="RL gridworld learning curves", xlabel="Episode", ylabel="Return")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(plots_dir / "rl_learning_curves.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # MLP regressor diagnostics
        if "housing_regression" in plots_data:
            reg = plots_data["housing_regression"]
            plot_regression_diagnostics(
                reg["y_true"],
                reg["y_pred"],
                plots_dir / "mlp_regressor_diagnostics.png",
                title="MLP Regressor — California Housing",
                target_label="MedHouseVal",
            )
    except Exception as exc:  # pragma: no cover - plots must not break training
        print(f"[warn] diagnostic plotting skipped: {exc}")

    metadata = {
        "module": MODULE_NAME,
        "title": TITLE,
        "description": DESCRIPTION,
        "task": "deep_learning_and_reinforcement_learning",
        "primary_metric": "accuracy",
        "higher_is_better": True,
        "default_model": "MLP Classifier",
        "datasets": [
            "Breast Cancer Wisconsin",
            "California Housing (4,000-row subsample)",
            "8×8 Digits (10 classes)",
            "Synthetic sinusoidal waveforms (3 classes)",
            "2-D eight-Gaussians ring",
            "4×4 GridWorld",
        ],
        "input_schema": results["input_schema"],
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "artifacts": [
            "benchmark.csv",
            "models.joblib",
            "metadata.json",
            "predictions.csv",
            "plots/training_curves.png",
            "plots/mlp_roc_pr.png",
            "plots/digits_confusion.png",
            "plots/reconstructions.png",
            "plots/gan_samples.png",
            "plots/rl_learning_curves.png",
            "plots/mlp_regressor_diagnostics.png",
        ],
        "notes": (
            "TensorFlow/Keras is an optional dependency for the repository: install requirements-dl.txt before running this module. "
            "Different algorithms are evaluated on task-appropriate datasets and metrics, so accuracy is only comparable within the same task; "
            "reconstruction_mse (Autoencoder/VAE), distribution_distance (GAN, lower is better) and RL success_rate/mean_return are reported alongside. "
            "Epochs and architectures are deliberately small for CPU reproducibility; scale them up on GPU for production-grade results."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(
    models: dict[str, Any],
    inputs: dict[str, Any],
    model_name: str | None = None,
) -> dict[str, Any]:
    """Score a 30-feature breast-cancer record with the saved MLP classifier."""
    name = model_name or "MLP Classifier"
    if name not in models:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(models)}")
    if name != "MLP Classifier":
        raise ValueError(
            "Live prediction is available for 'MLP Classifier'; other module 11 models "
            "are benchmarked on task-specific inputs (images, sequences, 2-D latent data or RL states)."
        )
    payload = models[name]
    scaler = payload["scaler"]
    model = payload["model"]
    row = pd.DataFrame([inputs])
    x = scaler.transform(row.to_numpy(dtype=float))
    prob = float(model.predict(x, verbose=0).ravel()[0])
    pred = int(prob >= payload.get("threshold", 0.5))
    return {
        "task": "classification",
        "prediction": pred,
        "probability": prob,
        "score": prob,
        "label": "Benign (model positive class)" if pred == 1 else "Malignant (model negative class)",
        "details": {
            "model": name,
            "threshold": payload.get("threshold", 0.5),
            "probability_benign": prob,
            "probability_malignant": 1.0 - prob,
        },
    }


def run_pipeline(output_dir: str | Path | None = None) -> dict[str, Any]:
    results = train_and_benchmark()
    save_artifacts(results, output_dir)
    return results


def main() -> None:
    results = run_pipeline()
    benchmark = results["benchmark"]
    print(f"\n{TITLE} — benchmark\n" + "=" * 120)
    print(
        format_benchmark_table(
            benchmark[
                [
                    "algorithm",
                    "task",
                    "dataset",
                    "production_status",
                    "accuracy",
                    "f1",
                    "roc_auc",
                    "rmse",
                    "r2",
                    "reconstruction_mse",
                    "distribution_distance",
                    "success_rate",
                    "mean_return",
                    "fit_time_s",
                ]
            ]
        )
    )
    valid = benchmark.dropna(subset=["accuracy"]).sort_values("accuracy", ascending=False)
    if len(valid):
        print(f"\nBest classification accuracy: {valid.iloc[0]['algorithm']} ({valid.iloc[0]['accuracy']:.4f})")
    print(f"Artifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
