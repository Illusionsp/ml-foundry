# 09 · Time-Series Forecasting

> **Production status tags:** `[Production Workhorse]` SARIMAX, Holt-Winters, Prophet, Lag-Feature LightGBM · `[Specialized]` Croston Method · `[Foundational]` ARIMA, Theta Method

Forecasting is regression where **time order is sacred**: observations are dependent, and using future information (shuffled CV, global scaling with future data, target leakage in lags) produces impressive offline scores and failed deployments. This module compares classical statistical forecasters — ARIMA, SARIMAX, Holt-Winters exponential smoothing, the Theta method and Croston's intermittent-demand method — with **Prophet** and a **recursive lag-feature LightGBM** model on the same chronological 90-day hold-out of a synthetic daily-demand series.

---

## 1. Mathematical intuition & objective functions

Let $y_t$ be the value at day $t$, with exogenous drivers $u_t$ (`promo`, `temperature`).

### 1.1 ARIMA($p,d,q$)

ARIMA combines **AutoRegressive** (AR) and **Moving-Average** (MA) components after differencing $d$ times to achieve stationarity. Let $y'_t = \Delta^d y_t$ (for $d=1$, $y'_t = y_t - y_{t-1}$). Then

$$
y'_t = c + \sum_{i=1}^{p}\phi_i y'_{t-i} + \varepsilon_t + \sum_{j=1}^{q}\theta_j \varepsilon_{t-j},
\qquad \varepsilon_t \sim \mathcal{N}(0,\sigma^2)
$$

- AR terms ($\phi_i$) model persistence/mean reversion; MA terms ($\theta_j$) model shock propagation.
- Parameters are estimated by **maximum likelihood** via the Kalman filter / innovations state-space form: maximize $\log L(\phi,\theta,\sigma^2) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_t \varepsilon_t^2$ (with a diffuse prior for differencing).
- Model selection uses AIC/BIC $= -2\log L + 2k$ (or $k\log n$), and residual whiteness tests (Ljung–Box).
- Benchmark uses `ARIMA(order=(2,1,2), trend="t")` — a random-walk-with-drift (linear trend) plus short-memory ARMA structure. Forecasts revert to a linear trend quickly, so ARIMA cannot extrapolate the daily/weekly seasonality or promotion spikes.

### 1.2 SARIMAX($p,d,q$)(P,D,Q)$_s$

SARIMAX adds **seasonal** AR/MA lags at period $s$ and **exogenous regressors** through a state-space model. The seasonal polynomial in the lag operator $B$ ($By_t = y_{t-1}$) is

$$
\Phi_P(B^s)\,\phi_p(B)\,(1-B)^d(1-B^s)^D y_t
= c + \beta^\top u_t + \Theta_Q(B^s)\,\theta_q(B)\,\varepsilon_t
$$

The benchmark uses `order=(1,1,1)`, `seasonal_order=(1,0,1,7)` (weekly seasonality, $s=7$) and exogenous `promo` and `temperature`, estimated by MLE through the Kalman filter. This gives it both seasonal persistence and covariate responsiveness. `enforce_stationarity=False` / `enforce_invertibility=False` are set for numerical stability with the short series; they avoid reparameterization headaches but require checking that the fitted roots are sensible.

### 1.3 Holt-Winters (Exponential Smoothing)

Exponential smoothing maintains recursively updated **level** $\ell_t$, **trend** $b_t$ and **seasonal** $s_t$ components with additive errors. With additive damped trend and additive seasonality of period $m=7$:

$$
\begin{aligned}
\hat{y}_{t+h|t} &= \ell_t + \left(\phi + \phi^2 + \cdots + \phi^h\right) b_t + s_{t+h-m\lceil h/m\rceil} \\
\ell_t &= \alpha\left(y_t - s_{t-m}\right) + (1-\alpha)\left(\ell_{t-1} + \phi b_{t-1}\right) \\
b_t &= \beta^*\left(\ell_t - \ell_{t-1}\right) + \left(1-\beta^*\right)\phi b_{t-1} \\
s_t &= \gamma\left(y_t - \ell_{t-1} - \phi b_{t-1}\right) + (1-\gamma)s_{t-m}
\end{aligned}
$$

Smoothing parameters $\alpha,\beta^*,\gamma \in [0,1]$ and initial states are chosen by minimizing the **sum of squared one-step-ahead errors** (here via `statsmodels` L-BFGS). Damped trend ($\phi < 1$) prevents long-horizon over-extrapolation. Holt-Winters is very fast and interpretable, and scales to thousands of SKU series ("forecast each series independently"), but it does not use exogenous regressors in this benchmark.

### 1.4 Theta Method

The Theta method (Assimakopoulos & Nikolopoulos, 2000) is a fast, remarkably strong univariate baseline that won the M3 forecasting competition. It starts by deseasonalising the series (with period $m=7$ here, using an additive or multiplicative decomposition), then constructs **theta lines** that modify the local curvature of the series while preserving its long-run trend:

$$
Z_t(\theta) = \theta\, y_t^{\text{sa}} + (1-\theta)\,\tilde{y}_t,
$$

where $\theta=0$ corresponds to a smoothed (SES-type) line and $\theta=2$ exaggerates local curvature; the method combines an SES forecast of the theta line with a drift term estimated from a linear regression fit to the deseasonalised series. In the standard form the $h$-step-ahead forecast is

$$
\hat{y}_{T+h} = \ell_T + b\left(h - 1 + \frac{1}{\theta}\right), \qquad \hat{y}_{T+h}^{\text{final}} = S_{T+h}\,\hat{y}_{T+h}
$$

for multiplicative seasonality (additive seasonality adds $S_{T+h}$ instead). `statsmodels`' `ThetaModel(period=7, deseasonalize=True)` estimates the level, drift and seasonal component in closed form / via SES, so fitting is very fast and interpretable. Its weakness is the same as other univariate statistical models: it cannot use `promo` or `temperature` exogenous regressors unless they are modelled separately.

### 1.4b Croston's Method (intermittent demand)

For intermittent spare-parts demand, most periods are zero, so squared-error forecasters collapse toward the mean. Croston separates **demand size** from **inter-demand interval**: let $z_t$ be the non-zero demand at an event and $p_t$ the number of periods since the previous event. At each demand event update

$$
z_t = \alpha y_t + (1-\alpha) z_{t-1}, \qquad
p_t = \alpha \, \Delta_t + (1-\alpha) p_{t-1},
$$

and forecast a constant rate $\hat{y}_{T+h} = z_T / p_T$; zero-demand periods do not update the levels. The benchmark uses $\alpha = 0.1$ and evaluates Croston on a separate 730-day synthetic intermittent series (last 90 days held out), while the dense daily-demand benchmark compares the other six models.

### 1.5 Prophet

Prophet (Taylor & Letham, 2018) is an additive (or multiplicative) decomposable model:

$$
y_t = g(t) + s(t) + h(t) + \beta^\top u_t + \varepsilon_t
$$

- **Trend** $g(t)$: piecewise linear with automatic **changepoints** (default 25) and a Laplace prior on changepoint magnitudes; the model is fit by MAP estimation (L-BFGS via Stan/cmdstanpy in older versions, now often a pure-Python backend — setup messages are normal).
- **Seasonality** $s(t)$: Fourier series $\sum_{k=1}^{K}\left(a_k\cos(2\pi k t/P) + b_k\sin(2\pi k t/P)\right)$ for weekly ($K=3$), yearly ($K=10$) and daily periods; the benchmark enables weekly and yearly, disables daily.
- **Regressors:** `promo` and `temperature` are added via `add_regressor`.
- **Uncertainty:** observation noise + trend/seasonality uncertainty gives prediction intervals (`interval_width=0.8`).

Prophet is robust to missing data and outliers, handles holidays, and gives interpretable component plots; it assumes the trend/seasonality structure matches the business process and is slower to fit than Holt-Winters.

### 1.6 Lag-feature LightGBM (recursive multi-step forecasting)

Gradient-boosted trees have no built-in notion of time, so time-series structure is **engineered into features**. At each forecast origin, we build a supervised regression table from past values only:

| Feature family | Features |
|---|---|
| Lags | $y_{t-1}, y_{t-7}, y_{t-14}, y_{t-28}$ |
| Rolling statistics | mean and std over windows 7, 14, 28 (computed on past values only) |
| Calendar | day of week, month, day of month, is_weekend, day of year |
| Exogenous | `promo`, `temperature` for day $t$ |

The model learns $\hat{y}_t = f_\theta(\text{lags}, \text{rolls}, \text{calendar}, u_t)$ by minimizing LightGBM's L2 objective on the training rows:

$$
\min_{\theta}\ \sum_{t}\left(y_t - f_\theta(\cdot)\right)^2 + \Omega(f_\theta)
$$

with leaf-wise trees, `n_estimators=400`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=10`, row/column subsampling (`subsample=0.8`, `colsample_bytree=0.8`), L2 leaf regularization default.

**Recursive forecasting:** to predict day $t+1$ we feed the observed history; the predicted value is then appended to the history and used to build features for day $t+2$, and so on for 90 days. This is realistic (no future lags) but accumulates error with horizon. Alternatives in production: *direct* models per horizon or *global* models with horizon as a feature.

**Why this wins or loses:** LightGBM captures non-linear interactions (e.g., promotion × weekday, temperature × season), uses exogenous variables and can model many series jointly; it needs enough history, careful feature engineering and leakage discipline.

---

## 2. Loss, metrics and evaluation protocol

All six models are trained on the first 640 days and evaluated on the held-out last 90 days (`TEST_DAYS=90`). Metrics:

$$
\mathrm{RMSE} = \sqrt{\frac{1}{H}\sum_{t=1}^{H}(y_t - \hat{y}_t)^2},\quad
\mathrm{MAE} = \frac{1}{H}\sum_{t=1}^{H}|y_t - \hat{y}_t|,
$$

$$
\mathrm{MAPE} = \frac{100\%}{H}\sum_{t=1}^{H}\left|\frac{y_t - \hat{y}_t}{y_t}\right|,\quad
\mathrm{sMAPE} = \frac{100\%}{H}\sum_{t=1}^{H}\frac{2|y_t-\hat{y}_t|}{|y_t| + |\hat{y}_t|},\quad
R^2 = 1 - \frac{\sum (y_t - \hat{y}_t)^2}{\sum (y_t - \bar{y})^2}
$$

RMSE is the primary metric (penalizes large misses more than MAE); MAPE is included for business readability but is fragile near zero values; sMAPE is its symmetric counterpart.

**Anti-leakage:**
- No shuffling — the test set is strictly the last 90 days.
- The LightGBM training table only includes rows $t \ge 28$, built from values strictly before $t$; rolling features use only past values.
- ARIMA/SARIMAX/Holt-Winters/Theta/Prophet only see the 640-day training series.
- Live prediction uses the saved LightGBM bundle with the full observed history (through the end of the test period) appended to its history, so forecasts continue from the last known date.

---

## 3. Production status rationale

| Algorithm | Status | Why |
|---|---|---|
| ARIMA | `[Foundational]` | The statistical foundation of time-series modelling; transparent, fast, good for stationary or simple trending univariate series, but not seasonal or multivariate |
| Theta Method | `[Foundational]` | Extremely fast, strong accuracy-per-compute baseline (M3 winner); simple seasonal + drift model but univariate and no exogenous regressors |
| Croston Method | `[Specialized]` | Sparse/zero-inflated demand where ordinary smoothing biases forecasts; simple two-level SES baseline, but constant forecast and no seasonality/exogenous drivers |
| SARIMAX | `[Production Workhorse]` | Handles trend, weekly/annual seasonality and exogenous drivers in one interpretable state-space model; still univariate target |
| Holt-Winters | `[Production Workhorse]` | Extremely fast and reliable for many seasonal series; ideal for large SKU hierarchies and simple operational forecasting |
| Prophet | `[Production Workhorse]` | Business-friendly decomposition with changepoints, holidays, multiple seasonalities and regressors; robust to missing data and outliers |
| Lag-Feature LightGBM | `[Production Workhorse]` | Strong accuracy on complex/non-linear or many-series problems; needs careful feature engineering and retraining discipline |

---

## 4. Trade-off comparison

| Algorithm | Status | Training speed | Inference latency | Scalability | Missing values | Interpretability | Key hyperparameters |
|---|---|---|---|---|---|---|---|
| ARIMA | [Foundational] | Fast for short series / low orders | Very low (closed-form recursion) | Univariate; $O(n)$ fit per candidate order | No — interpolate / model missing states | High (AR/MA terms, AIC, residual diagnostics) | `p`, `d`, `q`, `trend`, `seasonal_order` |
| Theta Method | [Foundational] | Very fast (closed-form/SES decomposition) | Very low | Univariate; excellent accuracy per compute across many series | No — interpolate / model missing states | High (theta line, seasonal decomposition, drift) | `period`, `deseasonalize`, `difference`, `method` |
| Croston Method | [Specialized] | Extremely fast (two SES updates per demand event) | Constant; one ratio per horizon step | Excellent for many intermittent SKUs | No — zeros are meaningful, not missing | High (demand size + interval levels) | `alpha`, initialization, SBA variant |
| SARIMAX | [Production Workhorse] | Moderate; state-space MLE with seasonal terms | Low–moderate (filtering + exogenous regression) | Univariate target; multiple exogenous regressors | Partial (state-space handles some missing observations) | High (coefficients, seasonal structure) | `order`, `seasonal_order`, `exog`, `trend` |
| Holt-Winters | [Production Workhorse] | Very fast | Very low (recursive smoothing) | Univariate; excellent for many series in parallel | No — interpolate first | Very high (level/trend/seasonal components) | `trend`, `damped_trend`, `seasonal`, `seasonal_periods` |
| Prophet | [Production Workhorse] | Moderate; MAP/Stan optimisation per series | Low–moderate | Good for business series with holidays/multiple seasonalities | Partial (handles gaps in dates) | High (trend, seasonality, changepoints, regressors) | yearly/weekly seasonality, `changepoint_prior_scale`, holidays, `add_regressor` |
| Lag-Feature LightGBM | [Production Workhorse] | Fast (histogram gradient boosting) | Low for recursive/direct forecasting | Excellent for global multi-series models | Native NaN handling (pipeline imputes for portability) | Moderate–high (SHAP, gain importance) | `n_estimators`, `num_leaves`, `learning_rate`, lags, rolling windows |

---

## 5. Benchmark design and settings

- **Dataset:** Synthetic Daily Demand — 730 days (2 years). Log-scale base plus a mild upward trend, weekly seasonality (weekend uplift), yearly seasonality (summer peak, holiday bump), promotion spikes (`promo`), temperature effect, and noise. Columns: `date`, `value`, `promo`, `temperature`.
- **Split:** first 640 days train, last 90 days test, chronological.
- **Settings:**

| Model | Settings |
|---|---|
| ARIMA | `order=(2,1,2)`, `trend="t"` (drift), exact MLE |
| SARIMAX | `order=(1,1,1)`, `seasonal_order=(1,0,1,7)`, `trend="c"`, exog = promo, temperature, `maxiter=80` |
| Holt-Winters | additive damped trend, additive weekly seasonality (`seasonal_periods=7`), estimated initialization, optimized |
| Theta Method | `period=7`, `deseasonalize=True`, automatic additive/multiplicative seasonal decomposition |
| Croston Method | `alpha=0.1`, SES on non-zero demand sizes and inter-demand intervals, evaluated on the separate intermittent-demand series |
| Prophet | weekly + yearly seasonality, `daily_seasonality=False`, regressors `promo` and `temperature`, `interval_width=0.8` |
| LightGBM Forecaster | lags 1/7/14/28, rolling mean/std 7/14/28, calendar features, promo, temperature; `n_estimators=400`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=10`, `subsample=0.8` (`freq=1`), `colsample_bytree=0.8`; recursive 90-day forecast |

- **Intermittent demand:** a second synthetic series with ~12–22% non-zero order days and occasional bulk orders is used only for the Croston row; it is not mixed into the dense daily-demand forecast plot or metrics.

**Expected outcome:** Prophet leads clearly because it captures weekly/yearly seasonality *and* the promo/temperature regressors; Theta and ARIMA/SARIMAX/Holt-Winters improve on a naive drift by modelling weekly seasonality/deseasonalisation, but without exogenous drivers they miss promotion spikes. Recursive LightGBM can learn promo/temperature interactions but its multi-step rollout accumulates error; exact ranks depend on the generated noise, so check the printed table and use repeated rolling-origin backtests before deployment.

---

## 6. Run it

```bash
python 09_time_series_forecasting/pipeline.py
```

Artifacts under `artifacts/09_time_series_forecasting/`:

```text
benchmark.csv
forecasts.csv            # date, actual, and each model's 90-day prediction
models.joblib            # fitted statsmodels/Prophet objects + LightGBM live bundle
metadata.json
plots/forecast.png       # actual vs all forecasts over the hold-out
```

Live prediction forecasts the next 1–30 days with the recursive LightGBM bundle (`horizon`, `promo`, `temperature` inputs); the app renders the forecast line and a table.

---

## 7. Practical notes

- **Baseline first:** always compare against a naive seasonal baseline ($\hat{y}_{t+h} = y_{t+h-7}$) and a moving average. If a complex model cannot beat them, the extra machinery is not justified.
- **Backtesting:** a single 90-day hold-out is a first check. Production models need **rolling-origin cross-validation** (multiple forecast origins across seasons) to estimate error by horizon, especially if the business decision depends on 30/60/90-day accuracy.
- **Prophet setup:** Prophet depends on a Stan/cmdstanpy backend; the first fit may compile or download binaries and print setup logs. `prophet` 1.1.6+ uses a pure-Python optimization backend (no Stan compilation) for the default MAP fit. In sandboxed environments without network access this matters — the pipeline catches Prophet failures, prints a warning and still benchmarks the remaining models. Prophet warns that yearly seasonality is under-identified on a 640-day (< 2-year) training history; this informational warning is expected and its logger is set to ERROR after Prophet's import (which otherwise resets the level to INFO).
- **Intermittent demand vs dense demand:** Croston is only meaningful on series with many zero periods; on the dense daily series it would shrink to a flat mean. Report it separately rather than ranking its RMSE directly against Prophet/SARIMAX on a different dataset.
- **Theta vs Prophet:** reach for Theta when you need a fast, reproducible baseline across hundreds of series and exogenous drivers are unavailable or secondary; reach for Prophet/SARIMAX/LightGBM when promotions, holidays or nonlinear covariate effects matter.
- **Recursive error accumulation:** LightGBM's 90-day recursive forecast can drift after ~4–6 weeks because every step feeds on the previous prediction. Consider direct multi-horizon models or including horizon as a feature for long horizons.
- **Retraining cadence:** tree-based forecasters need periodic retraining and drift monitoring (PSI on features, residual mean/std tracking); exponential smoothing and SARIMAX adapt within their state filters but trend changepoints still need re-estimation.
- **Intervals:** this module reports point forecasts. For calibrated intervals, see module 10's conformal prediction applied to regression residuals, or use Prophet's built-in intervals / SARIMAX simulation intervals.

---

## 8. Notebook

`notebook.ipynb` covers EDA of trend, weekly and yearly seasonality (including a seasonal decomposition and ACF/PACF), the chronological split, the benchmark table including Croston on the intermittent series, the forecast plot across the 90-day window, residual analysis by horizon, and a comparison of seasonal vs non-seasonal baselines.
