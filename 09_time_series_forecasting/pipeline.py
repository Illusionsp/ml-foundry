"""Module 09 — Time-Series Forecasting.

Benchmarks classical statistical forecasters (ARIMA, SARIMAX, Holt-Winters
exponential smoothing, Theta, Croston), Prophet and a lag-feature LightGBM model
on a daily demand series with trend, weekly/yearly seasonality and promotions,
plus a Croston check on intermittent spare-parts demand.  The split
is strictly chronological: the last 90 days are held out and never used to fit
transformers, lags or scalers.
"""
from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (
    RANDOM_STATE,
    format_benchmark_table,
    load_synthetic_intermittent_demand,
    load_synthetic_time_series,
    plot_forecast,
    regression_metrics,
    to_jsonable,
)

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

MODULE_NAME = "09_time_series_forecasting"
TITLE = "Time-Series Forecasting"
DESCRIPTION = (
    "From classical ARIMA/state-space, exponential smoothing and Theta to Prophet "
    "and gradient-boosted lag features — compared on the same chronological hold-out."
)
ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / MODULE_NAME

TRADEOFFS = [
    {
        "algorithm": "ARIMA",
        "production_status": "[Foundational]",
        "training_speed": "Fast for short series / low orders",
        "inference_latency": "Very low (closed-form recursion)",
        "scalability": "Univariate; O(n) fit per candidate order",
        "missing_values": "No — interpolate / model missing states",
        "interpretability": "High (AR/MA terms, AIC, residual diagnostics)",
        "key_hyperparameters": "p, d, q, trend, seasonal_order",
    },
    {
        "algorithm": "SARIMAX",
        "production_status": "[Production Workhorse]",
        "training_speed": "Moderate; state-space MLE with seasonal terms",
        "inference_latency": "Low–moderate; filtering + exogenous regression",
        "scalability": "Univariate target; handles multiple exogenous regressors",
        "missing_values": "Partial (state-space handles some missing observations)",
        "interpretability": "High (coefficients, seasonal structure, diagnostics)",
        "key_hyperparameters": "order, seasonal_order, exog, trend",
    },
    {
        "algorithm": "Holt-Winters (Exponential Smoothing)",
        "production_status": "[Production Workhorse]",
        "training_speed": "Very fast",
        "inference_latency": "Very low (recursive smoothing equations)",
        "scalability": "Univariate; excellent for many SKUs/items in parallel",
        "missing_values": "No — interpolate first",
        "interpretability": "Very high (level/trend/seasonal components)",
        "key_hyperparameters": "trend, damped_trend, seasonal, seasonal_periods",
    },
    {
        "algorithm": "Theta Method",
        "production_status": "[Foundational]",
        "training_speed": "Very fast; closed-form theta-line / SES decomposition",
        "inference_latency": "Very low",
        "scalability": "Univariate; strong accuracy-per-compute baseline for many series",
        "missing_values": "No — interpolate / model missing states",
        "interpretability": "High (theta line, seasonal decomposition, drift)",
        "key_hyperparameters": "period, deseasonalize, difference, method",
    },
    {
        "algorithm": "Croston Method",
        "production_status": "[Specialized]",
        "training_speed": "Extremely fast; constant-time SES updates per demand event",
        "inference_latency": "Constant; one ratio per horizon step",
        "scalability": "Excellent; standard baseline for spare-parts/intermittent SKU demand",
        "missing_values": "No — zero demand is meaningful, not missing",
        "interpretability": "High (separate demand-size and inter-demand-interval smoothing)",
        "key_hyperparameters": "alpha, initialization, SBA variant",
    },
    {
        "algorithm": "Prophet",
        "production_status": "[Production Workhorse]",
        "training_speed": "Moderate; MAP/Stan optimisation per series",
        "inference_latency": "Low–moderate",
        "scalability": "Good for business series with holidays/multiple seasonalities",
        "missing_values": "Partial (handles gaps in dates)",
        "interpretability": "High (trend, seasonality, changepoints, regressors)",
        "key_hyperparameters": "yearly/weekly seasonality, changepoint_prior_scale, holidays, add_regressor",
    },
    {
        "algorithm": "Lag-Feature LightGBM",
        "production_status": "[Production Workhorse]",
        "training_speed": "Fast; histogram gradient boosting",
        "inference_latency": "Low for recursive/direct forecasting",
        "scalability": "Excellent for global multi-series models",
        "missing_values": "Native NaN handling (pipeline imputes for portability)",
        "interpretability": "Moderate–high (SHAP, gain importance)",
        "key_hyperparameters": "n_estimators, num_leaves, learning_rate, lags, rolling windows",
    },
]

FORECAST_SCHEMA: dict[str, Any] = {
    "fields": [
        {"name": "horizon", "label": "Forecast horizon (days)", "type": "int", "default": 14, "min": 1, "max": 30, "step": 1},
        {"name": "promo", "label": "Promotion active each day?", "type": "select", "options": [0, 1], "default": 0},
        {"name": "temperature", "label": "Average temperature (°C)", "type": "number", "default": 15.0, "min": -10.0, "max": 40.0, "step": 1.0},
    ]
}

LAGS: tuple[int, ...] = (1, 7, 14, 28)
ROLL_WINDOWS: tuple[int, ...] = (7, 14, 28)
TEST_DAYS = 90


def load_data() -> pd.DataFrame:
    """Load the daily demand time series."""
    return load_synthetic_time_series()


def preprocess(df: pd.DataFrame, test_days: int = TEST_DAYS) -> dict[str, Any]:
    """Chronological train/test split without shuffling."""
    data = df.sort_values("date").reset_index(drop=True).copy()
    data["date"] = pd.to_datetime(data["date"])
    split = len(data) - test_days
    train = data.iloc[:split].reset_index(drop=True)
    test = data.iloc[split:].reset_index(drop=True)
    return {"train": train, "test": test, "test_days": test_days}


def _calendar_features(dates: pd.Series | pd.DatetimeIndex) -> pd.DataFrame:
    idx = pd.DatetimeIndex(dates)
    return pd.DataFrame(
        {
            "dayofweek": idx.dayofweek.astype(float),
            "month": idx.month.astype(float),
            "day": idx.day.astype(float),
            "is_weekend": (idx.dayofweek >= 5).astype(float),
            "dayofyear": idx.dayofyear.astype(float),
        }
    )


def _feature_row(history: np.ndarray, date: pd.Timestamp, promo: float, temperature: float) -> dict[str, float]:
    row: dict[str, float] = {"promo": float(promo), "temperature": float(temperature)}
    for lag in LAGS:
        row[f"lag_{lag}"] = float(history[-lag])
    for window in ROLL_WINDOWS:
        seg = history[-window:]
        row[f"roll_mean_{window}"] = float(np.mean(seg))
        row[f"roll_std_{window}"] = float(np.std(seg))
    cal = _calendar_features(pd.DatetimeIndex([date])).iloc[0]
    for col in cal.index:
        row[col] = float(cal[col])
    return row


def _training_features(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    values = train["value"].to_numpy(dtype=float)
    rows: list[dict[str, float]] = []
    targets: list[float] = []
    for t in range(max(LAGS), len(train)):
        row = _feature_row(values[:t], pd.Timestamp(train["date"].iloc[t]), float(train["promo"].iloc[t]), float(train["temperature"].iloc[t]))
        rows.append(row)
        targets.append(float(values[t]))
    X = pd.DataFrame(rows)
    y = pd.Series(targets, name="value")
    return X, y, X.columns.tolist()


def _lightgbm_pipeline(feature_cols: list[str]) -> Pipeline:
    prep = ColumnTransformer(
        [("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), feature_cols)],
        remainder="drop",
    )
    model = LGBMRegressor(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=10,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )
    return Pipeline([("prep", prep), ("model", model)])


def _recursive_forecast(
    pipe: Pipeline, history: np.ndarray, dates: pd.Series, promo: np.ndarray, temperature: np.ndarray
) -> np.ndarray:
    hist = list(history.astype(float))
    preds: list[float] = []
    for i, date in enumerate(pd.to_datetime(dates)):
        row = _feature_row(np.asarray(hist), pd.Timestamp(date), float(promo[i]), float(temperature[i]))
        pred = float(pipe.predict(pd.DataFrame([row]))[0])
        preds.append(pred)
        hist.append(pred)
    return np.asarray(preds)


def _croston_forecast(values: np.ndarray, horizon: int, alpha: float = 0.1) -> np.ndarray:
    """Croston's method: SES on non-zero demand sizes and inter-demand intervals.

    When demand occurs at time t, update demand-size level z and interval level p
    with exponential smoothing and forecast z / p until the next event.  Zero
    demand periods do not update either level (they are captures by p).
    """
    y = np.asarray(values, dtype=float)
    positive_idx = np.flatnonzero(y > 0)
    if len(positive_idx) == 0:
        return np.zeros(int(horizon), dtype=float)
    z = float(y[positive_idx[0]])
    p = float(positive_idx[0] + 1)
    last = int(positive_idx[0])
    for idx in positive_idx[1:]:
        idx = int(idx)
        z = alpha * float(y[idx]) + (1.0 - alpha) * z
        p = alpha * float(idx - last) + (1.0 - alpha) * p
        last = idx
    rate = z / max(p, 1e-9)
    return np.full(int(horizon), rate, dtype=float)


def train_and_benchmark(data: pd.DataFrame | None = None) -> dict[str, Any]:
    """Fit and evaluate all forecasters on the same chronological hold-out."""
    from prophet import Prophet

    # Prophet's package import resets its logger level to INFO; keep its
    # short-history diagnostic out of benchmark logs after importing it.
    logging.getLogger("prophet").setLevel(logging.ERROR)

    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.forecasting.theta import ThetaModel
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    df = data if data is not None else load_data()
    split = preprocess(df)
    train, test = split["train"], split["test"]
    y_test = test["value"].to_numpy(dtype=float)
    dates_test = pd.to_datetime(test["date"])

    train_series = pd.Series(
        train["value"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(train["date"]),
        name="value",
    ).asfreq("D")
    train_exog = pd.DataFrame(
        train[["promo", "temperature"]].to_numpy(dtype=float),
        index=train_series.index,
        columns=["promo", "temperature"],
    )
    test_exog = pd.DataFrame(
        test[["promo", "temperature"]].to_numpy(dtype=float),
        index=pd.DatetimeIndex(test["date"]),
        columns=["promo", "temperature"],
    )

    rows: list[dict[str, Any]] = []
    forecasts: dict[str, np.ndarray] = {}
    models: dict[str, Any] = {}

    # ---- ARIMA -------------------------------------------------------------
    t0 = time.perf_counter()
    arima_fit = ARIMA(train_series, order=(2, 1, 2), trend="t").fit()
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    arima_pred = np.asarray(arima_fit.forecast(steps=len(test)), dtype=float)
    predict_time = time.perf_counter() - t0
    forecasts["ARIMA"] = arima_pred
    models["ARIMA"] = arima_fit
    rows.append({"algorithm": "ARIMA", "task": "forecasting", "dataset": "Synthetic Daily Demand", "production_status": "[Foundational]", **regression_metrics(y_test, arima_pred), "fit_time_s": fit_time, "predict_time_s": predict_time})

    # ---- SARIMAX -----------------------------------------------------------
    try:
        t0 = time.perf_counter()
        sarimax_fit = SARIMAX(
            train_series,
            exog=train_exog,
            order=(1, 1, 1),
            seasonal_order=(1, 0, 1, 7),
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=80)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        sarimax_pred = np.asarray(sarimax_fit.forecast(steps=len(test), exog=test_exog), dtype=float)
        predict_time = time.perf_counter() - t0
        forecasts["SARIMAX"] = sarimax_pred
        models["SARIMAX"] = sarimax_fit
        rows.append({"algorithm": "SARIMAX", "task": "forecasting", "dataset": "Synthetic Daily Demand", "production_status": "[Production Workhorse]", **regression_metrics(y_test, sarimax_pred), "fit_time_s": fit_time, "predict_time_s": predict_time})
    except Exception as exc:
        print(f"[warn] SARIMAX failed: {exc}")
        sarimax_fit = None

    # ---- Holt-Winters ------------------------------------------------------
    t0 = time.perf_counter()
    hw_fit = ExponentialSmoothing(
        train_series,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=7,
        initialization_method="estimated",
    ).fit(optimized=True)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    hw_pred = np.asarray(hw_fit.forecast(steps=len(test)), dtype=float)
    predict_time = time.perf_counter() - t0
    forecasts["Holt-Winters"] = hw_pred
    models["Holt-Winters"] = hw_fit
    rows.append({"algorithm": "Holt-Winters", "task": "forecasting", "dataset": "Synthetic Daily Demand", "production_status": "[Production Workhorse]", **regression_metrics(y_test, hw_pred), "fit_time_s": fit_time, "predict_time_s": predict_time})

    # ---- Theta Method ------------------------------------------------------
    t0 = time.perf_counter()
    theta_fit = ThetaModel(train_series, period=7, deseasonalize=True).fit()
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    theta_pred = np.asarray(theta_fit.forecast(steps=len(test)), dtype=float)
    predict_time = time.perf_counter() - t0
    forecasts["Theta Method"] = theta_pred
    models["Theta Method"] = theta_fit
    rows.append({"algorithm": "Theta Method", "task": "forecasting", "dataset": "Synthetic Daily Demand", "production_status": "[Foundational]", **regression_metrics(y_test, theta_pred), "fit_time_s": fit_time, "predict_time_s": predict_time})

    # ---- Prophet -----------------------------------------------------------
    try:
        prophet_train = pd.DataFrame({"ds": pd.to_datetime(train["date"]), "y": train["value"].astype(float), "promo": train["promo"].astype(float), "temperature": train["temperature"].astype(float)})
        model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False, interval_width=0.8)
        model.add_regressor("promo")
        model.add_regressor("temperature")
        t0 = time.perf_counter()
        model.fit(prophet_train)
        fit_time = time.perf_counter() - t0
        future = pd.DataFrame({"ds": pd.to_datetime(test["date"]), "promo": test["promo"].astype(float), "temperature": test["temperature"].astype(float)})
        t0 = time.perf_counter()
        prophet_forecast = model.predict(future)
        predict_time = time.perf_counter() - t0
        prophet_pred = prophet_forecast["yhat"].to_numpy(dtype=float)
        forecasts["Prophet"] = prophet_pred
        models["Prophet"] = model
        rows.append({"algorithm": "Prophet", "task": "forecasting", "dataset": "Synthetic Daily Demand", "production_status": "[Production Workhorse]", **regression_metrics(y_test, prophet_pred), "fit_time_s": fit_time, "predict_time_s": predict_time})
    except Exception as exc:
        print(f"[warn] Prophet failed: {exc}")

    # ---- Lag-feature LightGBM ---------------------------------------------
    X_train, y_train, feature_cols = _training_features(train)
    pipe = _lightgbm_pipeline(feature_cols)
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    lgbm_pred = _recursive_forecast(
        pipe,
        train["value"].to_numpy(dtype=float),
        test["date"],
        test["promo"].to_numpy(dtype=float),
        test["temperature"].to_numpy(dtype=float),
    )
    predict_time = time.perf_counter() - t0
    forecasts["LightGBM Forecaster"] = lgbm_pred
    full_history = np.concatenate([train["value"].to_numpy(dtype=float), y_test])
    models["LightGBM Forecaster"] = {
        "pipeline": pipe,
        "feature_cols": feature_cols,
        "history_values": full_history,
        "last_date": pd.Timestamp(df["date"].max()),
    }
    rows.append({"algorithm": "LightGBM Forecaster", "task": "forecasting", "dataset": "Synthetic Daily Demand", "production_status": "[Production Workhorse]", **regression_metrics(y_test, lgbm_pred), "fit_time_s": fit_time, "predict_time_s": predict_time})

    # ---- Croston on a separate intermittent-demand series ----------------
    intermittent_df = load_synthetic_intermittent_demand()
    intermittent_split = preprocess(intermittent_df, test_days=TEST_DAYS)
    intermittent_train = intermittent_split["train"]
    intermittent_test = intermittent_split["test"]
    intermittent_test_y = intermittent_test["value"].to_numpy(dtype=float)
    croston_alpha = 0.1
    t0 = time.perf_counter()
    croston_pred = _croston_forecast(
        intermittent_train["value"].to_numpy(dtype=float),
        horizon=len(intermittent_test),
        alpha=croston_alpha,
    )
    predict_time = time.perf_counter() - t0
    models["Croston Method"] = {
        "alpha": croston_alpha,
        "forecast": croston_pred,
        "test_dates": intermittent_test["date"].to_numpy(),
        "test_actual": intermittent_test_y,
    }
    rows.append(
        {
            "algorithm": "Croston Method",
            "task": "forecasting",
            "dataset": "Synthetic Intermittent Demand",
            "production_status": "[Specialized]",
            **regression_metrics(intermittent_test_y, croston_pred),
            "fit_time_s": 0.0,
            "predict_time_s": predict_time,
        }
    )

    benchmark = pd.DataFrame(rows)
    return {
        "benchmark": benchmark,
        "models": models,
        "forecasts": forecasts,
        "dates_test": dates_test,
        "y_test": y_test,
        "train": train,
        "test": test,
        "lgbm_features": feature_cols,
        "default_model": "LightGBM Forecaster",
        "intermittent": {
            "dates_test": intermittent_test["date"].to_numpy(),
            "y_test": intermittent_test_y,
            "forecast": croston_pred,
        },
    }


def save_artifacts(results: dict[str, Any], output_dir: str | Path | None = None) -> Path:
    """Persist benchmark, forecast series, models, metadata and forecast plot."""
    out = Path(output_dir) if output_dir is not None else ARTIFACT_DIR
    (out / "plots").mkdir(parents=True, exist_ok=True)
    plots_dir = out / "plots"

    benchmark: pd.DataFrame = results["benchmark"]
    benchmark.to_csv(out / "benchmark.csv", index=False)

    forecast_frame = pd.DataFrame({"date": pd.to_datetime(results["dates_test"]).dt.strftime("%Y-%m-%d"), "actual": results["y_test"]})
    for name, pred in results["forecasts"].items():
        forecast_frame[name] = np.asarray(pred, dtype=float)
    forecast_frame.to_csv(out / "forecasts.csv", index=False)

    # Keep the live forecast bundle and classical fitted models.  Prophet and
    # statsmodels objects are picklable; all are stored in one dict.
    joblib.dump(results["models"], out / "models.joblib")

    try:
        plot_forecast(
            results["dates_test"],
            results["y_test"],
            results["forecasts"],
            plots_dir / "forecast.png",
            title="Daily demand — 90-day hold-out forecast",
            ylabel="Demand",
        )
    except Exception as exc:  # pragma: no cover
        print(f"[warn] diagnostic plotting skipped: {exc}")

    metadata = {
        "module": MODULE_NAME,
        "title": TITLE,
        "description": DESCRIPTION,
        "task": "time_series",
        "primary_metric": "rmse",
        "higher_is_better": False,
        "default_model": "LightGBM Forecaster",
        "datasets": ["Synthetic Daily Demand (730 days, trend + weekly/yearly seasonality + promo + temperature)"],
        "input_schema": FORECAST_SCHEMA,
        "tradeoffs": TRADEOFFS,
        "benchmark": to_jsonable(benchmark.to_dict(orient="records")),
        "artifacts": ["benchmark.csv", "forecasts.csv", "models.joblib", "metadata.json", "plots/forecast.png"],
        "notes": (
            "The last 90 days are held out chronologically. ARIMA uses order (2,1,2); SARIMAX uses (1,1,1)(1,0,1,7) with promo and temperature exogenous regressors; Holt-Winters uses additive damped trend and weekly seasonality; Theta uses period-7 deseasonalisation; Prophet uses weekly/yearly seasonality plus both regressors (its informational short-history yearly-seasonality warning is suppressed in logs); LightGBM forecasts recursively with lags 1/7/14/28, rolling 7/14/28 statistics and calendar features. "
            "The LightGBM live bundle uses the full observed history to forecast future dates."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out


def predict_live(models: dict[str, Any], inputs: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """Forecast future days using the saved recursive LightGBM bundle."""
    bundle = models.get("LightGBM Forecaster")
    if bundle is None:
        raise KeyError("LightGBM Forecaster bundle is missing")
    horizon = int(np.clip(int(inputs.get("horizon", 14)), 1, 30))
    promo = float(inputs.get("promo", 0))
    temperature = float(inputs.get("temperature", 15.0))
    last_date = pd.Timestamp(bundle["last_date"])
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    hist = list(np.asarray(bundle["history_values"], dtype=float))
    pipe = bundle["pipeline"]
    rows: list[dict[str, Any]] = []
    for date in future_dates:
        row = _feature_row(np.asarray(hist), date, promo, temperature)
        pred = float(pipe.predict(pd.DataFrame([row]))[0])
        rows.append({"date": date.strftime("%Y-%m-%d"), "forecast": pred})
        hist.append(pred)
    values = [r["forecast"] for r in rows]
    return {
        "task": "time_series",
        "prediction": float(values[0]),
        "score": float(values[0]),
        "label": f"Next-day demand forecast (horizon {horizon} days)",
        "details": {"model": "LightGBM Forecaster", "horizon": horizon, "promo": promo, "temperature": temperature, "forecast": rows, "mean_forecast": float(np.mean(values)), "total_forecast": float(np.sum(values))},
    }


def run_pipeline(output_dir: str | Path | None = None) -> dict[str, Any]:
    results = train_and_benchmark()
    save_artifacts(results, output_dir)
    return results


def main() -> None:
    results = run_pipeline()
    benchmark = results["benchmark"]
    print(f"\n{TITLE} — benchmark\n" + "=" * 110)
    print(format_benchmark_table(benchmark.drop(columns=["task", "dataset"])))
    best = benchmark.sort_values("rmse").iloc[0]
    print(f"\nBest RMSE: {best['algorithm']} ({best['rmse']:.4f})")
    print(f"Artifacts: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
