"""Rolling forecast engine — out-of-sample variance forecasting.

Derived from:
  PG2003: Forecasting performance must be evaluated out-of-sample.
    In-sample fit (R², loglik) is necessary but not sufficient.
    Rolling window schemes simulate realistic forecasting conditions.

  GW2006: Conditional predictive ability depends on the evaluation window.
    Rolling (fixed-width) windows allow the forecast to adapt to changing
    regimes, unlike expanding windows that dilute recent information.

  HL2005: All candidate models must be evaluated on the same out-of-sample
    periods with the same targets. No cherry-picking horizons or periods.

  PATTON2011: Use QLIKE loss for evaluation (robust to imperfect proxy).
    Also compute MSE for comparison, but QLIKE is primary.

Rolling window protocol:
  1. Fix train_window (e.g., 500 days)
  2. At each step t:
     - Train on [t - train_window, t)
     - Forecast σ²_{t+1}
  3. Step forward by `step_size` days (e.g., 5)
  4. Repeat until data exhausted
  5. Collect (forecast, realized) pairs for evaluation

Each model has a uniform interface:
  fit(train_data) → result
  forecast(result, state) → σ²_{t+1}

This engine handles the rolling loop and delegates to model-specific
fit/forecast functions.
"""

import numpy as np
from dataclasses import dataclass, field
from volcaster.tools.garch_tools import (
    fit_garch11, fit_gjr_garch, fit_egarch, forecast_garch,
)
from volcaster.tools.har_tools import (
    fit_har_rv, fit_har_log_rv, fit_ewma, fit_hist_avg,
    forecast_har_rv, forecast_har_log_rv, forecast_ewma, forecast_hist_avg,
    fit_har_rv_direct, forecast_har_rv_direct,
)


@dataclass
class RollingForecastResult:
    """Output of a rolling forecast exercise for one model.

    Stores aligned (forecast, realized) pairs for evaluation.
    """
    model_id: str
    forecasts: np.ndarray          # σ²_{t+1|t} predictions
    realized: np.ndarray           # σ²_{t+1} actual (variance proxy)
    forecast_dates_idx: np.ndarray # indices into original data where forecasts were made
    n_windows: int                 # number of rolling windows
    convergence_rate: float        # fraction of windows where model converged
    train_window: int
    step_size: int


def rolling_forecast(
    returns: np.ndarray,
    daily_var: np.ndarray,
    model_id: str,
    train_window: int = 500,
    step_size: int = 5,
) -> RollingForecastResult:
    """Run rolling out-of-sample forecast for a single model.

    PG2003/GW2006: The proper evaluation protocol is rolling window,
    not expanding window, to handle regime changes.

    Parameters
    ----------
    returns : np.ndarray
        Full series of log returns.
    daily_var : np.ndarray
        Full series of daily variance proxy (e.g., Garman-Klass).
        Must be same length as returns.
    model_id : str
        One of: "garch", "gjr", "egarch", "har_rv", "har_log_rv",
        "ewma", "hist_avg"
    train_window : int
        Number of days in training window (default 500, ~2 years).
    step_size : int
        Step between consecutive forecast origins (default 5, weekly).

    Returns
    -------
    RollingForecastResult with aligned forecast/realized arrays.
    """
    T = len(returns)
    assert len(daily_var) == T, "returns and daily_var must have same length"
    assert train_window < T - 1, "train_window must be smaller than data length - 1"

    forecasts = []
    realized_vals = []
    forecast_indices = []
    n_converged = 0
    n_windows = 0

    # Rolling loop: forecast origin at t, predict t+1
    for t in range(train_window, T - 1, step_size):
        train_r = returns[t - train_window:t]
        train_var = daily_var[t - train_window:t]

        try:
            fc = _fit_and_forecast_one(model_id, train_r, train_var)
            if fc is not None and np.isfinite(fc) and fc > 0:
                forecasts.append(fc)
                realized_vals.append(daily_var[t])  # realized variance at forecast target
                forecast_indices.append(t)
                n_converged += 1
        except Exception:
            pass  # skip failed windows

        n_windows += 1

    convergence_rate = n_converged / max(n_windows, 1)

    return RollingForecastResult(
        model_id=model_id,
        forecasts=np.array(forecasts),
        realized=np.array(realized_vals),
        forecast_dates_idx=np.array(forecast_indices),
        n_windows=n_windows,
        convergence_rate=convergence_rate,
        train_window=train_window,
        step_size=step_size,
    )


def _fit_and_forecast_one(
    model_id: str,
    train_returns: np.ndarray,
    train_var: np.ndarray,
) -> float | None:
    """Fit a model on training data and produce a 1-step-ahead forecast.

    Returns the forecast variance, or None if the model fails.
    """
    if model_id == "garch":
        result = fit_garch11(train_returns)
        if not result.converged:
            return None
        return forecast_garch(result, h=1)[0]

    elif model_id == "gjr":
        result = fit_gjr_garch(train_returns)
        if not result.converged:
            return None
        return forecast_garch(result, h=1)[0]

    elif model_id == "egarch":
        result = fit_egarch(train_returns)
        if not result.converged:
            return None
        return forecast_garch(result, h=1)[0]

    elif model_id == "har_rv":
        if len(train_var) < 50:
            return None
        result = fit_har_rv(train_var)
        rv_d = train_var[-1]
        rv_w = np.mean(train_var[-5:])
        rv_m = np.mean(train_var[-22:])
        return forecast_har_rv(result, rv_d, rv_w, rv_m, h=1)[0]

    elif model_id == "har_log_rv":
        if len(train_var) < 50:
            return None
        result = fit_har_log_rv(train_var)
        rv_d = train_var[-1]
        rv_w = np.mean(train_var[-5:])
        rv_m = np.mean(train_var[-22:])
        return forecast_har_log_rv(result, rv_d, rv_w, rv_m, h=1)[0]

    elif model_id == "ewma":
        result = fit_ewma(train_returns)
        return forecast_ewma(result, train_returns[-1], h=1)[0]

    elif model_id == "hist_avg":
        result = fit_hist_avg(train_var)
        return forecast_hist_avg(result, h=1)[0]

    else:
        raise ValueError(f"Unknown model_id: {model_id}")


def rolling_forecast_all(
    returns: np.ndarray,
    daily_var: np.ndarray,
    model_ids: list[str] | None = None,
    train_window: int = 500,
    step_size: int = 5,
) -> dict[str, RollingForecastResult]:
    """Run rolling forecasts for all candidate models.

    HL2005: All models evaluated on the same out-of-sample periods.

    Default model set includes all implemented models:
    GARCH family (garch, gjr, egarch), HAR family (har_rv, har_log_rv),
    and baselines (ewma, hist_avg).
    """
    if model_ids is None:
        model_ids = [
            "garch", "gjr", "egarch",
            "har_rv", "har_log_rv",
            "ewma", "hist_avg",
        ]

    results = {}
    for mid in model_ids:
        results[mid] = rolling_forecast(
            returns, daily_var, mid,
            train_window=train_window,
            step_size=step_size,
        )

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Multi-Horizon Rolling Forecast — System Rule §3 and §4
# ═══════════════════════════════════════════════════════════════════════════════
#
# Per system rules:
#   §3: Support both "iterated" and "direct" forecast methods
#   §4: Forecast horizon and rebalance horizon must match
#       h=1 → daily, h=5 → weekly, h=22 → monthly


def _fit_and_forecast_multi_horizon(
    model_id: str,
    train_returns: np.ndarray,
    train_var: np.ndarray,
    horizon: int,
    method: str,
) -> float | None:
    """Produce an h-step-ahead forecast using iterated or direct method.

    System rule §3: both methods must be supported.

    Iterated: fit 1-step model, iterate forward h steps, take mean.
    Direct:   fit model with h-day average target.

    Returns the average predicted variance over the next h days.
    """
    if method == "direct":
        # Direct: train HAR with h-step target
        if model_id.startswith("har"):
            if len(train_var) < 50:
                return None
            result = fit_har_rv_direct(train_var, horizon=horizon)
            if result.n_obs == 0:
                return None
            rv_d = train_var[-1]
            rv_w = np.mean(train_var[-5:])
            rv_m = np.mean(train_var[-22:])
            return forecast_har_rv_direct(result, rv_d, rv_w, rv_m)

        elif model_id == "hist_avg":
            result = fit_hist_avg(train_var)
            return result.params["mean_var"]

        elif model_id == "ewma":
            result = fit_ewma(train_returns)
            fc = forecast_ewma(result, train_returns[-1], h=horizon)
            return float(np.mean(fc))

        else:
            # GARCH family: direct not naturally supported, fall back to iterated
            method = "iterated"

    # Iterated: fit 1-step, iterate
    if method == "iterated":
        fc = _fit_and_forecast_one(model_id, train_returns, train_var)
        if fc is None:
            return None
        if horizon == 1:
            return fc

        # For GARCH: use the built-in multi-step forecast
        if model_id in ("garch", "gjr", "egarch"):
            if model_id == "garch":
                result = fit_garch11(train_returns)
            elif model_id == "gjr":
                result = fit_gjr_garch(train_returns)
            else:
                result = fit_egarch(train_returns)
            if not result.converged:
                return None
            forecasts = forecast_garch(result, h=horizon)
            return float(np.mean(forecasts))

        elif model_id == "har_rv":
            result = fit_har_rv(train_var)
            rv_d = train_var[-1]
            rv_w = np.mean(train_var[-5:])
            rv_m = np.mean(train_var[-22:])
            forecasts = forecast_har_rv(result, rv_d, rv_w, rv_m, h=horizon)
            return float(np.mean(forecasts))

        elif model_id == "har_log_rv":
            result = fit_har_log_rv(train_var)
            rv_d = train_var[-1]
            rv_w = np.mean(train_var[-5:])
            rv_m = np.mean(train_var[-22:])
            forecasts = forecast_har_log_rv(result, rv_d, rv_w, rv_m, h=horizon)
            return float(np.mean(forecasts))

        elif model_id == "ewma":
            result = fit_ewma(train_returns)
            fc = forecast_ewma(result, train_returns[-1], h=horizon)
            return float(np.mean(fc))

        elif model_id == "hist_avg":
            result = fit_hist_avg(train_var)
            return result.params["mean_var"]

    return None


def rolling_forecast_multihorizon(
    returns: np.ndarray,
    daily_var: np.ndarray,
    model_id: str,
    horizon: int = 1,
    method: str = "iterated",
    train_window: int = 500,
    step_size: int | None = None,
) -> RollingForecastResult:
    """Rolling forecast with horizon-matched rebalancing.

    System rules §3 and §4:
    - horizon: forecast horizon in trading days (1, 5, or 22)
    - method: "iterated" or "direct"
    - step_size: defaults to horizon (matched rebalancing per §4)
      h=1 → daily, h=5 → weekly, h=22 → monthly

    The realized target at horizon h is the average variance over the
    next h days: (1/h) Σ_{k=1}^{h} RV_{t+k}

    This ensures forecast and evaluation horizon match (§4).
    """
    T = len(returns)
    assert len(daily_var) == T

    # §4: match rebalance to forecast horizon by default
    if step_size is None:
        step_size = horizon

    forecasts = []
    realized_vals = []
    forecast_indices = []
    n_converged = 0
    n_windows = 0

    for t in range(train_window, T - horizon, step_size):
        train_r = returns[t - train_window:t]
        train_var_slice = daily_var[t - train_window:t]

        try:
            fc = _fit_and_forecast_multi_horizon(
                model_id, train_r, train_var_slice, horizon, method,
            )
            if fc is not None and np.isfinite(fc) and fc > 0:
                # Realized: average variance over next h days (matched target)
                realized = np.mean(daily_var[t:t + horizon])
                forecasts.append(fc)
                realized_vals.append(realized)
                forecast_indices.append(t)
                n_converged += 1
        except Exception:
            pass

        n_windows += 1

    return RollingForecastResult(
        model_id=f"{model_id}_{method}_h{horizon}",
        forecasts=np.array(forecasts),
        realized=np.array(realized_vals),
        forecast_dates_idx=np.array(forecast_indices),
        n_windows=n_windows,
        convergence_rate=n_converged / max(n_windows, 1),
        train_window=train_window,
        step_size=step_size,
    )
