"""HAR-RV and baseline volatility forecasting models.

Derived from:
  CORSI2009: "A Simple Approximate Long-Memory Model of Realized Volatility"
    The HAR-RV model captures multi-horizon persistence via a cascade of
    daily (1d), weekly (5d), and monthly (22d) realized variance components:
      RV_{t+1} = β₀ + β_d·RV^(d)_t + β_w·RV^(w)_t + β_m·RV^(m)_t + ε_{t+1}

    Fitted by OLS. Despite its simplicity, HAR-RV achieves R² ∈ [0.2, 0.6]
    on equity data and approximates long memory without fractional integration.

    HAR-logRV variant: log(RV_{t+1}) = β₀ + β_d·log(RV^(d))_t + ...
    Log-transform often improves fit because log(RV) is closer to Gaussian
    (Andersen et al., 2003). Forecasts are bias-corrected via exp(ŷ + s²/2).

  HL2005: "Does Anything Beat a GARCH(1,1)?"
    Always include simple baselines — EWMA and historical average.
    Complexity must earn its place against these benchmarks.

  RiskMetrics (JP Morgan, 1996): EWMA with λ=0.94 for daily data.
    σ²_{t+1} = λ·σ²_t + (1-λ)·r²_t
    No estimation needed — parameter-free benchmark.

All models return HARResult or BaselineResult dataclasses with forecasts,
fitted values, and diagnostics.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class HARResult:
    """Result from fitting a HAR-RV or HAR-logRV model.

    Derived from CORSI2009.
    """
    model: str                      # "har_rv" or "har_log_rv"
    coefficients: dict              # {"intercept", "beta_d", "beta_w", "beta_m"}
    r_squared: float                # In-sample R²
    residual_std: float             # Standard deviation of residuals
    fitted_values: np.ndarray       # In-sample fitted values (in variance space)
    n_obs: int
    loglik: float                   # Gaussian log-likelihood for model comparison


@dataclass
class BaselineResult:
    """Result from a baseline model (EWMA or Historical Average).

    Derived from HL2005: baselines must always be included.
    """
    model: str                      # "ewma" or "hist_avg"
    params: dict                    # model-specific parameters
    fitted_values: np.ndarray       # in-sample fitted/forecast values
    n_obs: int
    loglik: float                   # Gaussian log-likelihood


# ═══════════════════════════════════════════════════════════════════════════════
# HAR-RV — Corsi (2009)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_har_X_y(daily_var: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build HAR regression matrices from daily variance series.

    CORSI2009 specification:
      y_t = RV^(d)_{t+1}             (target: next-day variance)
      X_t = [1, RV^(d)_t, RV^(w)_t, RV^(m)_t]

    Where:
      RV^(d)_t = daily_var_t
      RV^(w)_t = (1/5) Σ_{i=0}^{4} daily_var_{t-i}
      RV^(m)_t = (1/22) Σ_{i=0}^{21} daily_var_{t-i}

    Returns (X, y, valid_indices) where valid_indices maps back to original.
    """
    T = len(daily_var)
    rv_d = daily_var.copy()

    # Rolling means via cumsum for efficiency
    rv_w = np.full(T, np.nan)
    rv_m = np.full(T, np.nan)

    # Weekly (5-day) rolling mean
    for t in range(4, T):
        rv_w[t] = np.mean(daily_var[t - 4:t + 1])

    # Monthly (22-day) rolling mean
    for t in range(21, T):
        rv_m[t] = np.mean(daily_var[t - 21:t + 1])

    # Valid range: need 22 days of history AND one day ahead for target
    start = 21
    end = T - 1  # last valid predictor index (target is t+1)

    valid = np.arange(start, end)
    n = len(valid)

    X = np.column_stack([
        np.ones(n),
        rv_d[valid],
        rv_w[valid],
        rv_m[valid],
    ])
    y = daily_var[valid + 1]  # next-day target

    return X, y, valid


def fit_har_rv(daily_var: np.ndarray) -> HARResult:
    """Fit HAR-RV model by OLS (numpy only).

    CORSI2009: RV_{t+1} = β₀ + β_d·RV^(d)_t + β_w·RV^(w)_t + β_m·RV^(m)_t + ε

    OLS solution: β = (X'X)^{-1}X'y

    R² = 1 - SS_res/SS_tot, where SS_tot uses mean(y).

    Gaussian log-likelihood for model comparison:
      ℓ = -(n/2)·ln(2π) - (n/2)·ln(σ²_ε) - (1/(2σ²_ε))·Σ ε²_t
    """
    X, y, valid = _build_har_X_y(daily_var)
    n = len(y)

    # OLS: β = (X'X)^{-1}X'y
    beta = np.linalg.lstsq(X, y, rcond=None)[0]

    y_hat = X @ beta
    residuals = y - y_hat

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    resid_std = np.sqrt(ss_res / max(n - 4, 1))  # 4 parameters

    # Gaussian log-likelihood
    sigma2_e = ss_res / n
    loglik = -0.5 * n * (np.log(2 * np.pi) + np.log(sigma2_e) + 1.0)

    return HARResult(
        model="har_rv",
        coefficients={
            "intercept": float(beta[0]),
            "beta_d": float(beta[1]),
            "beta_w": float(beta[2]),
            "beta_m": float(beta[3]),
        },
        r_squared=float(r_squared),
        residual_std=float(resid_std),
        fitted_values=y_hat,
        n_obs=n,
        loglik=float(loglik),
    )


def forecast_har_rv(result: HARResult, rv_d: float, rv_w: float, rv_m: float,
                     h: int = 1) -> np.ndarray:
    """Generate h-step-ahead forecasts from a fitted HAR-RV model.

    For h=1:
      RV_{T+1} = β₀ + β_d·RV^(d)_T + β_w·RV^(w)_T + β_m·RV^(m)_T

    For h>1, iterate using the forecast as the new RV^(d),
    and approximate RV^(w) and RV^(m) as converging to unconditional mean.

    CORSI2009: multi-step HAR forecasts mean-revert to the unconditional
    variance E[RV] = β₀/(1 - β_d - β_w - β_m).
    """
    c = result.coefficients
    b0, bd, bw, bm = c["intercept"], c["beta_d"], c["beta_w"], c["beta_m"]

    forecasts = np.empty(h)

    # Current state
    curr_d, curr_w, curr_m = rv_d, rv_w, rv_m

    for k in range(h):
        f = b0 + bd * curr_d + bw * curr_w + bm * curr_m
        f = max(f, 1e-12)  # variance must be positive
        forecasts[k] = f

        # Update for next step: new daily = forecast, weekly/monthly blend
        curr_d = f
        curr_w = 0.8 * curr_w + 0.2 * f   # approximate weekly update
        curr_m = 0.95 * curr_m + 0.05 * f  # approximate monthly update

    return forecasts


# ═══════════════════════════════════════════════════════════════════════════════
# HAR-logRV — Corsi (2009) log-transform variant
# ═══════════════════════════════════════════════════════════════════════════════

def fit_har_log_rv(daily_var: np.ndarray) -> HARResult:
    """Fit HAR-logRV model by OLS (numpy only).

    CORSI2009 extension:
      log(RV_{t+1}) = β₀ + β_d·log(RV^(d)_t) + β_w·log(RV^(w)_t) + β_m·log(RV^(m)_t) + ε

    Log-transform advantages (Andersen et al., 2003):
    - log(RV) is approximately Gaussian → OLS assumptions better satisfied
    - Often yields higher R² than level HAR-RV
    - Natural positivity: exp(forecast) > 0 always

    Bias correction for forecasts:
      E[RV_{t+1}] = exp(E[log(RV_{t+1})] + σ²_ε/2)
    where σ²_ε is the residual variance (Jensen's inequality correction).
    """
    X, y_level, valid = _build_har_X_y(daily_var)

    # Transform to log space (both X features and y)
    eps = 1e-12
    log_y = np.log(np.maximum(y_level, eps))
    log_X = X.copy()
    log_X[:, 1] = np.log(np.maximum(X[:, 1], eps))  # log(rv_d)
    log_X[:, 2] = np.log(np.maximum(X[:, 2], eps))  # log(rv_w)
    log_X[:, 3] = np.log(np.maximum(X[:, 3], eps))  # log(rv_m)

    n = len(log_y)

    # OLS in log space
    beta = np.linalg.lstsq(log_X, log_y, rcond=None)[0]

    log_y_hat = log_X @ beta
    log_residuals = log_y - log_y_hat

    ss_res_log = np.sum(log_residuals ** 2)
    ss_tot_log = np.sum((log_y - np.mean(log_y)) ** 2)
    r_squared = 1.0 - ss_res_log / ss_tot_log if ss_tot_log > 0 else 0.0

    resid_std = np.sqrt(ss_res_log / max(n - 4, 1))

    # Bias-corrected level forecasts: exp(ŷ + σ²/2)
    sigma2_e = ss_res_log / n
    y_hat_level = np.exp(log_y_hat + sigma2_e / 2.0)

    # Log-likelihood in log space (for model comparison within log models)
    # For comparison with level models, use level residuals
    level_residuals = y_level - y_hat_level
    ss_res_level = np.sum(level_residuals ** 2)
    sigma2_level = ss_res_level / n
    loglik = -0.5 * n * (np.log(2 * np.pi) + np.log(sigma2_level) + 1.0)

    return HARResult(
        model="har_log_rv",
        coefficients={
            "intercept": float(beta[0]),
            "beta_d": float(beta[1]),
            "beta_w": float(beta[2]),
            "beta_m": float(beta[3]),
            "_resid_var": float(sigma2_e),  # needed for bias correction
        },
        r_squared=float(r_squared),
        residual_std=float(resid_std),
        fitted_values=y_hat_level,
        n_obs=n,
        loglik=float(loglik),
    )


def forecast_har_log_rv(result: HARResult, rv_d: float, rv_w: float, rv_m: float,
                          h: int = 1) -> np.ndarray:
    """Generate h-step-ahead forecasts from a fitted HAR-logRV model.

    Bias-corrected: E[RV_{t+1}] = exp(ŷ + σ²_ε/2)
    """
    c = result.coefficients
    b0, bd, bw, bm = c["intercept"], c["beta_d"], c["beta_w"], c["beta_m"]
    sigma2_e = c.get("_resid_var", 0.0)

    eps = 1e-12
    forecasts = np.empty(h)

    curr_d, curr_w, curr_m = rv_d, rv_w, rv_m

    for k in range(h):
        log_f = b0 + bd * np.log(max(curr_d, eps)) + bw * np.log(max(curr_w, eps)) + bm * np.log(max(curr_m, eps))
        f = np.exp(log_f + sigma2_e / 2.0)  # bias correction
        forecasts[k] = f

        curr_d = f
        curr_w = 0.8 * curr_w + 0.2 * f
        curr_m = 0.95 * curr_m + 0.05 * f

    return forecasts


# ═══════════════════════════════════════════════════════════════════════════════
# EWMA Baseline — RiskMetrics (1996)
# ═══════════════════════════════════════════════════════════════════════════════

def fit_ewma(returns: np.ndarray, lam: float = 0.94) -> BaselineResult:
    """Fit EWMA variance model (RiskMetrics specification).

    HL2005: EWMA is a key baseline — no estimation, just λ=0.94.

    RiskMetrics (JP Morgan, 1996):
      σ²_{t+1|t} = λ·σ²_{t|t-1} + (1-λ)·r²_t

    This is equivalent to IGARCH(1,1) with ω=0 (unit persistence).
    No parameters to estimate — λ is fixed at 0.94 for daily data.

    The fitted_values are one-step-ahead forecasts (σ²_{t+1|t}), so
    fitted_values[t] is the forecast made at time t for time t+1.
    """
    T = len(returns)
    sigma2 = np.empty(T)
    sigma2[0] = np.var(returns[:min(22, T)])  # warm-up with sample variance

    for t in range(1, T):
        sigma2[t] = lam * sigma2[t - 1] + (1.0 - lam) * returns[t - 1] ** 2

    # Gaussian log-likelihood (like GARCH but with fixed params)
    # Align: sigma2[t] is forecast for t, returns[t] is observed at t
    # Skip first observation (warm-up)
    valid_start = 1
    r = returns[valid_start:]
    s2 = sigma2[valid_start:]
    loglik = -0.5 * np.sum(np.log(2 * np.pi) + np.log(s2) + r ** 2 / s2)

    return BaselineResult(
        model="ewma",
        params={"lambda": lam},
        fitted_values=sigma2,
        n_obs=T,
        loglik=float(loglik),
    )


def forecast_ewma(result: BaselineResult, last_return: float, h: int = 1) -> np.ndarray:
    """Generate h-step-ahead forecasts from EWMA.

    EWMA is a martingale: E[σ²_{T+k}] = σ²_{T+1} for all k > 0.
    (Unit persistence → no mean reversion.)

    This is why EWMA is a useful baseline but can over-forecast in
    calm periods and under-forecast after vol spikes.
    """
    lam = result.params["lambda"]
    sigma2_last = result.fitted_values[-1]

    forecasts = np.empty(h)
    # One-step-ahead
    forecasts[0] = lam * sigma2_last + (1.0 - lam) * last_return ** 2

    # EWMA multi-step: constant (unit persistence martingale)
    for k in range(1, h):
        forecasts[k] = forecasts[0]

    return forecasts


# ═══════════════════════════════════════════════════════════════════════════════
# Historical Average Baseline — HL2005
# ═══════════════════════════════════════════════════════════════════════════════

def fit_hist_avg(daily_var: np.ndarray) -> BaselineResult:
    """Historical average variance — the simplest possible forecast.

    HL2005: This is the "dumb" benchmark. Any model that can't beat
    the unconditional mean variance has no forecasting value.

    Forecast: σ²_{t+1} = (1/T) Σ_{i=1}^{T} σ²_i  for all horizons.

    This corresponds to assuming no persistence in variance —
    the opposite extreme from EWMA (infinite persistence).
    """
    mean_var = float(np.mean(daily_var))
    T = len(daily_var)

    # Fitted values: constant at the historical mean
    fitted = np.full(T, mean_var)

    # Log-likelihood under Gaussian with constant variance
    # Using daily_var as returns squared (for comparable loglik)
    # Actually, for fair comparison we need returns — but hist_avg
    # is a variance forecast model, so loglik uses variance targets
    loglik = -0.5 * T * (np.log(2 * np.pi) + np.log(mean_var) + 1.0)

    return BaselineResult(
        model="hist_avg",
        params={"mean_var": mean_var},
        fitted_values=fitted,
        n_obs=T,
        loglik=float(loglik),
    )


def forecast_hist_avg(result: BaselineResult, h: int = 1) -> np.ndarray:
    """Generate h-step-ahead forecasts from historical average.

    Forecast = historical mean variance for all horizons.
    No mean reversion or persistence — it's already at the unconditional mean.
    """
    return np.full(h, result.params["mean_var"])


# ═══════════════════════════════════════════════════════════════════════════════
# DIRECT Multi-Horizon HAR — System Rule §3
# ═══════════════════════════════════════════════════════════════════════════════
#
# Per system rules: multi-step forecasts must support BOTH iterated and direct.
# Direct forecasting trains a SEPARATE OLS model where the target is the h-day
# average realized variance, NOT the iterated 1-step model.
#
# Difference (Marcellino, Stock & Watson, 2006):
#   Iterated: fit 1-step model, iterate forward h times
#   Direct:   fit model with target y_t = (1/h) Σ_{k=1}^{h} RV_{t+k}
#
# Direct avoids compounding 1-step model errors but uses fewer effective
# observations and may have higher estimation variance.

def _build_har_X_y_direct(
    daily_var: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build HAR regression matrices for DIRECT h-step forecasting.

    Target: y_t = (1/h) Σ_{k=1}^{h} RV_{t+k}  (average RV over next h days)

    This is the direct forecasting approach — the model is trained to predict
    the h-day average variance directly, rather than iterating a 1-step model.

    Marcellino, Stock & Watson (2006): direct forecasts avoid compounding
    of 1-step model specification errors at the cost of fewer usable observations.
    """
    T = len(daily_var)
    rv_d = daily_var.copy()

    rv_w = np.full(T, np.nan)
    rv_m = np.full(T, np.nan)

    for t in range(4, T):
        rv_w[t] = np.mean(daily_var[t - 4:t + 1])
    for t in range(21, T):
        rv_m[t] = np.mean(daily_var[t - 21:t + 1])

    # Valid range: need 22 days of history AND h days ahead for target
    start = 21
    end = T - horizon

    if end <= start:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

    valid = np.arange(start, end)
    n = len(valid)

    X = np.column_stack([
        np.ones(n),
        rv_d[valid],
        rv_w[valid],
        rv_m[valid],
    ])

    # Direct target: average variance over next h days
    y = np.array([
        np.mean(daily_var[t + 1:t + 1 + horizon])
        for t in valid
    ])

    return X, y, valid


def fit_har_rv_direct(daily_var: np.ndarray, horizon: int = 5) -> HARResult:
    """Fit HAR-RV with DIRECT h-step target (not iterated).

    Per system rule §3: "Never hardcode the claim that 5d/22d forecasts
    are just iterated 1d forecasts."

    Direct model:
      (1/h)Σ RV_{t+k} = β₀ + β_d·RV^(d)_t + β_w·RV^(w)_t + β_m·RV^(m)_t + ε

    The target is the average realized variance over the next h days.
    This is a genuinely different model from iterating the 1-step HAR.

    Marcellino, Stock & Watson (2006): direct forecasts avoid compounding
    of 1-step specification errors.
    """
    X, y, valid = _build_har_X_y_direct(daily_var, horizon)
    n = len(y)

    if n < 50:
        # Not enough data — return degenerate result
        return HARResult(
            model=f"har_rv_direct_h{horizon}",
            coefficients={"intercept": 0, "beta_d": 0, "beta_w": 0, "beta_m": 0},
            r_squared=0.0, residual_std=0.0, fitted_values=np.array([]),
            n_obs=0, loglik=-np.inf,
        )

    beta = np.linalg.lstsq(X, y, rcond=None)[0]

    y_hat = X @ beta
    residuals = y - y_hat

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    resid_std = np.sqrt(ss_res / max(n - 4, 1))
    sigma2_e = ss_res / n
    loglik = -0.5 * n * (np.log(2 * np.pi) + np.log(max(sigma2_e, 1e-20)) + 1.0)

    return HARResult(
        model=f"har_rv_direct_h{horizon}",
        coefficients={
            "intercept": float(beta[0]),
            "beta_d": float(beta[1]),
            "beta_w": float(beta[2]),
            "beta_m": float(beta[3]),
        },
        r_squared=float(r_squared),
        residual_std=float(resid_std),
        fitted_values=y_hat,
        n_obs=n,
        loglik=float(loglik),
    )


def forecast_har_rv_direct(
    result: HARResult, rv_d: float, rv_w: float, rv_m: float,
) -> float:
    """One-shot forecast from a direct h-step HAR model.

    Returns a single scalar: predicted average variance over the next h days.
    (The horizon is baked into the model at training time.)
    """
    c = result.coefficients
    f = c["intercept"] + c["beta_d"] * rv_d + c["beta_w"] * rv_w + c["beta_m"] * rv_m
    return max(f, 1e-12)
