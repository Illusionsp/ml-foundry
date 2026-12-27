"""Reproducible synthetic and real-world dataset loaders for ml-foundry.

Every loader returns pandas objects with deterministic content for a given
``random_state``.  Synthetic datasets intentionally contain realistic warts
(missing values, class imbalance, mixed types, non-linear relationships) so
that the pipelines exercise production-grade preprocessing.
"""
from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, load_breast_cancer, load_digits, load_iris

RANDOM_STATE: Final[int] = 42


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _inject_missing(
    frame: pd.DataFrame, columns: list[str], rate: float, rng: np.random.Generator
) -> None:
    for col in columns:
        mask = rng.random(len(frame)) < rate
        frame.loc[mask, col] = np.nan


# ---------------------------------------------------------------------------
# Credit / fraud
# ---------------------------------------------------------------------------
def load_synthetic_credit(
    n_samples: int = 6000, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate an imbalanced consumer-credit default dataset.

    Target ``default`` is 1 for default.  It has mixed numeric/categorical
    features and ~1.5% missing values in selected numeric columns.
    """
    rng = np.random.default_rng(random_state)

    age = np.clip(rng.normal(38, 11, n_samples), 21, 75).round(0)
    income = np.clip(rng.lognormal(np.log(65000), 0.45, n_samples), 18_000, 260_000)
    employment_years = np.clip(age - 21 - rng.exponential(4, n_samples), 0, 45).round(1)
    credit_score = np.clip(
        rng.normal(690, 65, n_samples) + 0.0018 * (income - 60_000), 300, 850
    ).round(0)
    loan_amount = np.clip(rng.lognormal(np.log(18_000), 0.55, n_samples), 1_000, 80_000)
    debt_to_income = np.clip(rng.beta(2.2, 5.5, n_samples) + loan_amount / income * 0.18, 0.02, 0.95)
    utilization = np.clip(rng.beta(2.2, 3.0, n_samples), 0.0, 0.99)
    num_open_accounts = rng.poisson(5, n_samples) + 1
    delinquency_count = np.clip(rng.poisson(0.35, n_samples), 0, 8)
    late_payments_12m = rng.poisson(0.55, n_samples)
    home_ownership = rng.choice(
        ["RENT", "MORTGAGE", "OWN"], size=n_samples, p=[0.45, 0.40, 0.15]
    )
    purpose = rng.choice(
        ["debt_consolidation", "credit_card", "home_improvement", "small_business", "education"],
        size=n_samples,
        p=[0.38, 0.27, 0.15, 0.12, 0.08],
    )

    logit = (
        -3.35
        + 1.35 * debt_to_income
        + 1.55 * utilization
        - 0.0125 * (credit_score - 650)
        + 0.20 * delinquency_count
        + 0.14 * late_payments_12m
        - 0.000010 * (income - 60_000)
        + 0.000016 * (loan_amount - 18_000)
        + 0.48 * (home_ownership == "RENT")
        - 0.35 * (home_ownership == "MORTGAGE")
        + 0.34 * (purpose == "small_business")
        + 0.25 * (purpose == "debt_consolidation")
        - 0.06 * np.minimum(employment_years, 15)
        + rng.normal(0, 0.55, n_samples)
    )
    default = rng.binomial(1, _sigmoid(logit))

    frame = pd.DataFrame(
        {
            "age": age,
            "income": income.round(0),
            "employment_years": employment_years,
            "credit_score": credit_score,
            "loan_amount": loan_amount.round(0),
            "debt_to_income": debt_to_income.round(4),
            "utilization": utilization.round(4),
            "num_open_accounts": num_open_accounts,
            "delinquency_count": delinquency_count,
            "late_payments_12m": late_payments_12m,
            "home_ownership": home_ownership,
            "purpose": purpose,
        }
    )
    _inject_missing(
        frame,
        ["income", "employment_years", "credit_score", "debt_to_income", "utilization"],
        rate=0.015,
        rng=rng,
    )
    return frame, pd.Series(default, name="default")


def load_synthetic_fraud(
    n_samples: int = 12_000,
    fraud_rate: float = 0.025,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate a realistically imbalanced card-not-present fraud dataset."""
    rng = np.random.default_rng(random_state)
    is_fraud = (rng.random(n_samples) < fraud_rate).astype(int)

    amount = rng.lognormal(np.log(85), 0.85, n_samples) * np.where(is_fraud == 1, 2.4, 1.0)
    amount = np.clip(amount, 1.0, 15_000.0)
    hour = rng.integers(0, 24, n_samples)
    late_night = (hour < 6).astype(int)
    hour = np.where((is_fraud == 1) & (rng.random(n_samples) < 0.42), rng.integers(0, 6, n_samples), hour)
    day_of_week = rng.integers(0, 7, n_samples)
    merchant_category = rng.choice(
        ["grocery", "online", "travel", "electronics", "restaurant", "fuel", "crypto", "gambling"],
        size=n_samples,
        p=[0.24, 0.25, 0.11, 0.11, 0.15, 0.08, 0.035, 0.025],
    )
    high_risk_category = np.isin(merchant_category, ["crypto", "gambling", "electronics"]).astype(int)
    foreign_transaction = rng.binomial(1, np.clip(0.05 + 0.28 * is_fraud + 0.08 * high_risk_category, 0, 1))
    distance_from_home = rng.gamma(2.0, 10.0, n_samples) + is_fraud * rng.gamma(3.0, 35.0, n_samples)
    velocity_24h = rng.poisson(3.0 + 5.0 * is_fraud, n_samples) + 1
    card_present = rng.binomial(1, np.clip(0.90 - 0.55 * is_fraud - 0.20 * foreign_transaction, 0.02, 0.98))
    cvv_retry = rng.poisson(0.12 + 1.7 * is_fraud, n_samples)
    account_age_days = np.clip(rng.gamma(4.0, 220.0, n_samples) / np.where(is_fraud == 1, 2.2, 1.0), 1, 5000).round(0)
    ratio_to_median = np.clip(rng.lognormal(0.0, 0.55, n_samples) * np.where(is_fraud == 1, 1.7, 1.0), 0.05, 30.0)
    device_risk_score = np.clip(
        rng.beta(2.0, 5.0, n_samples) * 0.6 + is_fraud * rng.beta(4.0, 2.0, n_samples) * 0.65,
        0.0,
        1.0,
    )
    # A few transactions carry no device fingerprint.
    device_risk_score = np.where(rng.random(n_samples) < 0.02, np.nan, device_risk_score)
    distance_from_home = np.where(rng.random(n_samples) < 0.015, np.nan, distance_from_home)

    frame = pd.DataFrame(
        {
            "transaction_amount": amount.round(2),
            "hour": hour,
            "day_of_week": day_of_week,
            "merchant_category": merchant_category,
            "foreign_transaction": foreign_transaction,
            "distance_from_home": distance_from_home.round(2),
            "velocity_24h": velocity_24h,
            "card_present": card_present,
            "cvv_retry": cvv_retry,
            "account_age_days": account_age_days,
            "ratio_to_median": ratio_to_median.round(3),
            "device_risk_score": device_risk_score.round(4),
        }
    )
    # Preserve the engineered late-night flag implicitly through ``hour``; it is
    # intentionally not added as a feature to keep preprocessing honest.
    _ = late_night
    return frame, pd.Series(is_fraud, name="is_fraud")


# ---------------------------------------------------------------------------
# Real-world regression / classification
# ---------------------------------------------------------------------------
def _fallback_california_housing(
    n_samples: int = 20_640, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.Series]:
    """Offline deterministic stand-in with the same schema as California Housing."""
    rng = np.random.default_rng(random_state)
    med_inc = np.clip(rng.lognormal(np.log(3.9), 0.45, n_samples), 0.5, 15.0)
    house_age = np.clip(rng.gamma(4.0, 6.0, n_samples), 1, 52)
    ave_rooms = np.clip(rng.normal(5.4, 1.0, n_samples), 2, 10)
    ave_bedrms = np.clip(ave_rooms * rng.normal(0.20, 0.03, n_samples), 0.6, 2.5)
    population = np.clip(rng.lognormal(np.log(1400), 0.8, n_samples), 3, 35_000)
    ave_occup = np.clip(rng.normal(3.1, 0.8, n_samples), 1, 8)
    latitude = rng.uniform(32.5, 42.0, n_samples)
    longitude = rng.uniform(-124.3, -114.3, n_samples)
    target = (
        0.45 * med_inc
        + 0.04 * ave_rooms
        - 0.003 * house_age
        - 0.00004 * population
        + 0.02 * (37.8 - np.abs(latitude - 35.6) * 1.4)
        + rng.normal(0, 0.45, n_samples)
    )
    target = np.clip(target - 0.35, 0.15, 5.1)
    frame = pd.DataFrame(
        {
            "MedInc": med_inc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": latitude,
            "Longitude": longitude,
        }
    )
    return frame, pd.Series(target, name="MedHouseVal")


def load_california_housing(
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load California Housing (8 features, median house value in $100k)."""
    try:
        bunch = fetch_california_housing(as_frame=True, download_if_missing=True)
        frame = bunch.data.copy()
        target = bunch.target.copy().rename("MedHouseVal")
        return frame, target
    except Exception:
        return _fallback_california_housing(random_state=random_state)


def load_breast_cancer_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the Wisconsin Diagnostic Breast Cancer dataset (30 features)."""
    bunch = load_breast_cancer(as_frame=True)
    frame = bunch.data.copy()
    target = bunch.target.copy().rename("target")
    return frame, target


def load_iris_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load Fisher's Iris dataset (4 features, 3 classes) for softmax regression."""
    bunch = load_iris(as_frame=True)
    frame = bunch.data.copy()
    target = bunch.target.copy().rename("species")
    return frame, target


def load_digits_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the 8×8 handwritten-digits dataset (1,797 samples, 10 classes)."""
    bunch = load_digits(as_frame=True)
    frame = bunch.data.copy()
    frame.columns = [f"pixel_{i}" for i in range(frame.shape[1])]
    target = bunch.target.copy().rename("digit")
    return frame, target


def load_synthetic_sequence_data(
    n_samples: int = 750,
    sequence_length: int = 24,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 3-class noisy sinusoidal sequences for RNN/attention benchmarks.

    Returns ``(X, y)`` where ``X`` has shape ``(n_samples, sequence_length, 1)``
    and the three classes correspond to normalized frequencies 0.12, 0.24 and
    0.36 cycles per step.
    """
    rng = np.random.default_rng(random_state)
    y = rng.integers(0, 3, size=n_samples)
    frequencies = np.array([0.12, 0.24, 0.36])[y]
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n_samples)
    t = np.arange(sequence_length, dtype=float)[None, :]
    signal = np.sin(2.0 * np.pi * frequencies[:, None] * t + phase[:, None])
    harmonic = 0.3 * np.sin(4.0 * np.pi * frequencies[:, None] * t)
    noise = rng.normal(0.0, 0.45, size=(n_samples, sequence_length))
    X = (signal + harmonic + noise).astype("float32")[:, :, None]
    return X, y.astype("int64")


def load_synthetic_gan_2d(
    n_samples: int = 2000,
    n_modes: int = 8,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Generate a 2-D mixture-of-Gaussians ring for the GAN benchmark."""
    rng = np.random.default_rng(random_state)
    angles = np.linspace(0.0, 2.0 * np.pi, n_modes, endpoint=False)
    centers = np.column_stack([np.cos(angles), np.sin(angles)]) * 2.0
    modes = rng.integers(0, n_modes, size=n_samples)
    return (centers[modes] + rng.normal(0.0, 0.12, size=(n_samples, 2))).astype("float32")


# ---------------------------------------------------------------------------
# Insurance claims (count / Tweedie GLM)
# ---------------------------------------------------------------------------
def load_synthetic_insurance_claims(
    n_samples: int = 5000, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Generate insurance exposure, claim count and aggregate claim amount.

    Returns ``(X, claim_count, claim_amount)``.  ``claim_count`` is a Poisson
    count; ``claim_amount`` is zero-inflated, right-skewed, non-negative and a
    natural target for a Tweedie GLM.
    """
    rng = np.random.default_rng(random_state)
    age = np.clip(rng.normal(40, 12, n_samples), 18, 80).round(0)
    vehicle_age = np.clip(rng.gamma(2.5, 2.4, n_samples), 0, 20).round(1)
    annual_km = np.clip(rng.normal(15_000, 6_000, n_samples), 1_000, 45_000).round(0)
    driver_score = np.clip(rng.normal(72, 12, n_samples), 20, 100).round(0)
    exposure = np.clip(rng.beta(2.5, 2.0, n_samples), 0.15, 1.0).round(3)
    region = rng.choice(["north", "south", "east", "west"], n_samples, p=[0.27, 0.25, 0.23, 0.25])
    vehicle_type = rng.choice(["sedan", "suv", "truck", "motorcycle"], n_samples, p=[0.42, 0.30, 0.18, 0.10])

    region_effect = pd.Series(region).map({"north": 0.0, "south": 0.18, "east": 0.10, "west": -0.06}).to_numpy()
    vehicle_effect = (
        pd.Series(vehicle_type)
        .map({"sedan": 0.0, "suv": 0.10, "truck": 0.22, "motorcycle": 0.48})
        .to_numpy()
    )
    lam = exposure * np.exp(
        -1.65
        + 0.012 * (age - 40)
        + 0.055 * vehicle_age
        + 0.000035 * (annual_km - 15_000)
        - 0.025 * (driver_score - 72)
        + region_effect
        + vehicle_effect
    )
    claim_count = rng.poisson(lam).astype(int)

    severity_mean = np.exp(
        7.0
        + 0.006 * (age - 40)
        + 0.04 * vehicle_age
        + 0.00002 * (annual_km - 15_000)
        - 0.012 * (driver_score - 72)
        + vehicle_effect
    )
    claim_amount = np.where(
        claim_count > 0, rng.gamma(shape=1.7, scale=severity_mean / 1.7, size=n_samples) * claim_count, 0.0
    )
    claim_amount = np.round(claim_amount, 2)

    frame = pd.DataFrame(
        {
            "age": age,
            "vehicle_age": vehicle_age,
            "annual_km": annual_km,
            "driver_score": driver_score,
            "exposure": exposure,
            "region": region,
            "vehicle_type": vehicle_type,
        }
    )
    _inject_missing(frame, ["annual_km", "driver_score"], rate=0.01, rng=rng)
    return (
        frame,
        pd.Series(claim_count, name="claim_count"),
        pd.Series(claim_amount, name="claim_amount"),
    )


# ---------------------------------------------------------------------------
# Time series
# ---------------------------------------------------------------------------
def load_synthetic_time_series(
    n_periods: int = 730, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Generate daily demand with trend, weekly/yearly seasonality and promos."""
    rng = np.random.default_rng(random_state)
    dates = pd.date_range("2023-01-01", periods=n_periods, freq="D")
    t = np.arange(n_periods, dtype=float)
    trend = 100.0 + 0.055 * t
    weekly = 7.0 * np.sin(2 * np.pi * (t % 7) / 7.0) + 3.5 * (pd.Series(dates).dt.dayofweek.to_numpy() >= 5)
    yearly = 11.0 * np.sin(2 * np.pi * t / 365.25) + 4.0 * np.cos(2 * np.pi * t / 365.25 * 2.0)
    promo = rng.binomial(1, 0.08, n_periods)
    # Promotions cluster into 2-3 day campaigns and boost demand.
    for idx in np.where(promo == 1)[0]:
        if idx + 1 < n_periods and rng.random() < 0.45:
            promo[idx + 1] = 1
    temperature = 15.0 + 10.0 * np.sin(2 * np.pi * t / 365.25 - 1.1) + rng.normal(0, 2.0, n_periods)
    noise = rng.normal(0, 3.2, n_periods)
    value = trend + weekly + yearly + 17.0 * promo + 0.35 * temperature + noise
    frame = pd.DataFrame(
        {
            "date": dates,
            "value": np.maximum(value, 1.0).round(3),
            "promo": promo,
            "temperature": temperature.round(2),
        }
    )
    return frame




def load_synthetic_intermittent_demand(
    n_periods: int = 730, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Generate intermittent spare-parts demand for Croston-style forecasting.

    Daily demand is zero on most days, with sporadic positive orders whose
    occurrence rate has mild yearly seasonality.  The last 90 days are used as
    a chronological hold-out in module 09.
    """
    rng = np.random.default_rng(random_state)
    dates = pd.date_range("2023-01-01", periods=n_periods, freq="D")
    t = np.arange(n_periods, dtype=float)
    season = 0.5 + 0.5 * np.sin(2.0 * np.pi * t / 365.25 - 0.7)
    occurrence_prob = 0.12 + 0.10 * season
    occurs = rng.random(n_periods) < occurrence_prob
    order_size = rng.lognormal(mean=np.log(520.0), sigma=0.38, size=n_periods)
    bulk_order = rng.random(n_periods) < 0.06
    order_size = np.where(bulk_order, order_size * 1.8, order_size)
    value = np.where(occurs, np.round(order_size, 2), 0.0)
    return pd.DataFrame({"date": dates, "value": value})


# ---------------------------------------------------------------------------
# Market basket / association rules
# ---------------------------------------------------------------------------
def load_market_basket(
    n_transactions: int = 600, random_state: int = RANDOM_STATE
) -> list[list[str]]:
    """Generate grocery transactions with planted association rules."""
    rng = np.random.default_rng(random_state)
    items = [
        "bread", "milk", "eggs", "butter", "coffee", "sugar", "pasta", "sauce",
        "chips", "salsa", "shampoo", "conditioner", "apples", "bananas", "cereal",
        "yogurt", "cheese", "tea",
    ]
    anchors = ["bread", "milk", "coffee", "pasta", "chips", "shampoo", "cereal", "tea"]
    consequences: dict[str, list[str]] = {
        "bread": ["milk", "butter"],
        "milk": ["eggs", "cereal"],
        "coffee": ["sugar", "milk"],
        "pasta": ["sauce", "cheese"],
        "chips": ["salsa"],
        "shampoo": ["conditioner"],
        "cereal": ["milk", "bananas"],
        "tea": ["sugar", "milk"],
    }
    transactions: list[list[str]] = []
    for _ in range(n_transactions):
        basket: set[str] = set()
        for anchor in rng.choice(anchors, size=rng.integers(1, 3), replace=False):
            basket.add(str(anchor))
            if rng.random() < 0.68:
                for cons in consequences[str(anchor)]:
                    if rng.random() < 0.62:
                        basket.add(cons)
        # Chance background purchases.
        n_extra = int(rng.integers(0, 3))
        if n_extra:
            for extra in rng.choice(items, size=n_extra, replace=False):
                basket.add(str(extra))
        if basket:
            transactions.append(sorted(basket))
    return transactions


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
def load_synthetic_clustering(
    n_samples: int = 1600, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate customer-segmentation data with five uneven clusters + noise."""
    rng = np.random.default_rng(random_state)
    # Two-dimensional classic customer segmentation (income vs spending score):
    # five well-separated segments with different spreads plus background noise.
    centers = np.array(
        [
            [20.0, 20.0],
            [55.0, 50.0],
            [95.0, 85.0],
            [165.0, 20.0],
            [75.0, 105.0],
        ]
    )
    scales = np.array(
        [
            [4.0, 4.0],
            [3.6, 3.6],
            [4.5, 4.0],
            [4.0, 3.5],
            [3.8, 4.2],
        ]
    )
    counts = [260, 320, 320, 300, 320]
    parts = []
    labels = []
    for idx, (center, scale, count) in enumerate(zip(centers, scales, counts)):
        parts.append(rng.normal(center, scale, size=(count, 2)))
        labels.append(np.full(count, idx, dtype=int))
    # Add a small fraction of uniform background points labelled as noise (-1).
    n_noise = max(0, n_samples - sum(counts))
    noise = rng.uniform(centers.min(axis=0) - 10, centers.max(axis=0) + 10, size=(n_noise, 2))
    parts.append(noise)
    labels.append(np.full(n_noise, -1, dtype=int))
    data = np.vstack(parts)
    y_true = np.concatenate(labels)
    order = rng.permutation(len(data))
    data = data[order]
    y_true = y_true[order]
    frame = pd.DataFrame(
        np.round(data, 2),
        columns=["annual_income_k", "spending_score"],
    )
    frame["annual_income_k"] = frame["annual_income_k"].clip(8, 220)
    frame["spending_score"] = frame["spending_score"].clip(1, 100)
    return frame, y_true


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------
def load_synthetic_anomaly(
    n_samples: int = 2000,
    contamination: float = 0.05,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate genuine + anomalous transactions for unsupervised detectors."""
    rng = np.random.default_rng(random_state)
    n_anom = int(n_samples * contamination)
    n_normal = n_samples - n_anom

    normal = np.column_stack(
        [
            rng.normal(0.0, 1.0, n_normal),
            rng.gamma(4.0, 1.0, n_normal),
            rng.gamma(2.5, 1.6, n_normal),
            rng.beta(2.0, 5.0, n_normal) * 10.0,
            rng.poisson(0.5, n_normal),
        ]
    )
    anomalous = np.column_stack(
        [
            rng.normal(0.0, 2.8, n_anom) + rng.choice([-1, 1], n_anom) * 3.2,
            rng.gamma(9.0, 1.4, n_anom),
            rng.gamma(6.0, 3.2, n_anom),
            rng.beta(5.0, 2.0, n_anom) * 10.0,
            rng.poisson(4.5, n_anom),
        ]
    )
    data = np.vstack([normal, anomalous])
    labels = np.concatenate([np.zeros(n_normal, dtype=int), np.ones(n_anom, dtype=int)])
    order = rng.permutation(n_samples)
    frame = pd.DataFrame(
        np.round(data[order], 3),
        columns=[
            "amount_zscore",
            "velocity_24h",
            "distance_from_home",
            "device_risk_score",
            "failed_logins",
        ],
    )
    return frame, pd.Series(labels[order], name="is_anomaly")


__all__ = [
    "RANDOM_STATE",
    "load_synthetic_credit",
    "load_synthetic_fraud",
    "load_california_housing",
    "load_breast_cancer_data",
    "load_iris_data",
    "load_digits_data",
    "load_synthetic_sequence_data",
    "load_synthetic_gan_2d",
    "load_synthetic_insurance_claims",
    "load_synthetic_time_series",
    "load_synthetic_intermittent_demand",
    "load_market_basket",
    "load_synthetic_clustering",
    "load_synthetic_anomaly",
]
