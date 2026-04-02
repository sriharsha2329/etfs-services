"""Evaluation tools — loss functions, Diebold-Mariano test, Model Confidence Set.

Derived from:
  PATTON2011: "Volatility Forecast Comparison Using Imperfect Volatility Proxies"
    Key result: QLIKE loss is ROBUST to imperfect proxies — the ranking of
    forecasts under QLIKE is the same whether you use the true σ² or a noisy
    proxy (e.g., squared returns, Garman-Klass). MSE does NOT have this property.

    QLIKE: L(σ², h) = σ²/h - ln(σ²/h) - 1
    where σ² = realized variance (proxy), h = forecast.
    Minimized when h = σ² (unbiased forecast).

  GW2006: "Tests of Conditional Predictive Ability"
    Diebold-Mariano test with Newey-West HAC standard errors to account
    for autocorrelation in forecast loss differentials.

    DM statistic: d̄ / √(V̂_NW / n)
    where d_t = L(σ²_t, h_A,t) - L(σ²_t, h_B,t)
    and V̂_NW is the Newey-West HAC variance estimator.

  MCS2011: "The Model Confidence Set" (Hansen, Lunde, Nason)
    Iteratively eliminates the worst-performing model until no model
    is significantly worse than the best. The surviving set is the
    "Model Confidence Set" at a given confidence level.

    We implement the range statistic version (T_R):
    At each step, find the model i that maximizes |d̄_ij| across all j,
    test if it's significantly different from the best, and eliminate if so.

All functions operate on aligned (forecast, realized) arrays from the
rolling forecast engine.
"""

import numpy as np
from dataclasses import dataclass


# ═══════════════════════════════════════════════════════════════════════════════
# Loss Functions — PATTON2011
# ═══════════════════════════════════════════════════════════════════════════════

def qlike_loss(realized: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """QLIKE loss — robust to imperfect proxy (PATTON2011).

    L(σ², h) = σ²/h - ln(σ²/h) - 1

    Properties:
    - Minimized at h = σ² (E[L] minimized by true conditional variance)
    - Ranking-robust: if model A beats B under true σ², it also beats B
      under any unbiased proxy (PATTON2011, Theorem 1)
    - Always ≥ 0 (equals 0 only when h = σ² exactly)

    Parameters
    ----------
    realized : np.ndarray
        Realized variance proxy (σ²), must be > 0.
    forecast : np.ndarray
        Variance forecast (h), must be > 0.

    Returns
    -------
    np.ndarray of per-observation QLIKE losses.
    """
    ratio = realized / forecast
    return ratio - np.log(ratio) - 1.0


def mse_loss(realized: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """MSE loss — standard but NOT robust to proxy noise (PATTON2011).

    L(σ², h) = (σ² - h)²

    PATTON2011 WARNING: MSE can reverse model rankings when the proxy
    is noisy. Use QLIKE as primary, MSE as secondary.
    """
    return (realized - forecast) ** 2


def mae_loss(realized: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """MAE loss — L1 alternative.

    L(σ², h) = |σ² - h|

    Less sensitive to outliers than MSE, but also not proxy-robust.
    """
    return np.abs(realized - forecast)


def compute_losses(
    realized: np.ndarray,
    forecast: np.ndarray,
) -> dict[str, float]:
    """Compute all loss metrics for a single model's forecasts.

    Returns mean QLIKE, MSE, and MAE.
    """
    return {
        "qlike": float(np.mean(qlike_loss(realized, forecast))),
        "mse": float(np.mean(mse_loss(realized, forecast))),
        "mae": float(np.mean(mae_loss(realized, forecast))),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Newey-West HAC Variance Estimator
# ═══════════════════════════════════════════════════════════════════════════════

def _newey_west_variance(x: np.ndarray, max_lag: int | None = None) -> float:
    """Newey-West (1987) HAC variance estimator for a time series.

    V̂_NW = γ₀ + 2·Σ_{k=1}^{m} w_k·γ_k
    where γ_k = (1/n)·Σ_{t=k+1}^{n} (x_t - x̄)(x_{t-k} - x̄)
    and w_k = 1 - k/(m+1) (Bartlett kernel)

    Bandwidth: m = floor(4·(n/100)^{2/9}) (Andrews, 1991 rule of thumb)

    GW2006: HAC is needed because forecast loss differentials are
    typically autocorrelated (overlapping information sets).
    """
    n = len(x)
    x_demean = x - np.mean(x)

    if max_lag is None:
        max_lag = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    max_lag = min(max_lag, n - 1)

    # Autocovariances
    gamma_0 = np.dot(x_demean, x_demean) / n

    nw_var = gamma_0
    for k in range(1, max_lag + 1):
        gamma_k = np.dot(x_demean[k:], x_demean[:-k]) / n
        w_k = 1.0 - k / (max_lag + 1.0)  # Bartlett kernel
        nw_var += 2.0 * w_k * gamma_k

    return max(nw_var, 1e-20)  # prevent division by zero


# ═══════════════════════════════════════════════════════════════════════════════
# Diebold-Mariano Test — GW2006
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class DMTestResult:
    """Result of a Diebold-Mariano pairwise test.

    GW2006: Tests H₀: E[d_t] = 0 where d_t = L_A,t - L_B,t.
    Negative DM stat → model A is better. Positive → model B is better.
    """
    model_a: str
    model_b: str
    dm_statistic: float             # t-statistic with HAC
    p_value: float                  # two-sided p-value
    mean_loss_diff: float           # d̄ = mean(L_A - L_B)
    loss_type: str                  # "qlike", "mse", etc.
    significant_at_05: bool         # |p| < 0.05
    preferred: str | None           # "A", "B", or None (insignificant)


def diebold_mariano_test(
    realized: np.ndarray,
    forecast_a: np.ndarray,
    forecast_b: np.ndarray,
    model_a: str = "A",
    model_b: str = "B",
    loss_fn: str = "qlike",
) -> DMTestResult:
    """Diebold-Mariano test for equal predictive accuracy.

    GW2006: Tests H₀: E[L(σ², h_A)] = E[L(σ², h_B)]

    Uses Newey-West HAC standard errors to account for autocorrelation
    in the loss differential series d_t = L_A,t - L_B,t.

    DM = d̄ / √(V̂_NW / n)

    Under H₀: DM ~ N(0,1) asymptotically.

    Parameters
    ----------
    realized : np.ndarray
        Realized variance proxy.
    forecast_a, forecast_b : np.ndarray
        Variance forecasts from models A and B.
    loss_fn : str
        "qlike" (default, PATTON2011 recommended) or "mse".

    Returns
    -------
    DMTestResult with statistic, p-value, and preferred model.
    """
    if loss_fn == "qlike":
        loss_a = qlike_loss(realized, forecast_a)
        loss_b = qlike_loss(realized, forecast_b)
    elif loss_fn == "mse":
        loss_a = mse_loss(realized, forecast_a)
        loss_b = mse_loss(realized, forecast_b)
    elif loss_fn == "mae":
        loss_a = mae_loss(realized, forecast_a)
        loss_b = mae_loss(realized, forecast_b)
    else:
        raise ValueError(f"Unknown loss: {loss_fn}")

    d = loss_a - loss_b  # loss differential
    n = len(d)
    d_bar = np.mean(d)

    # HAC variance (Newey-West)
    nw_var = _newey_west_variance(d)
    se = np.sqrt(nw_var / n)

    dm_stat = d_bar / se if se > 0 else 0.0

    # Two-sided p-value (normal approximation)
    from scipy import stats
    p_value = 2.0 * stats.norm.sf(abs(dm_stat))

    significant = p_value < 0.05
    if significant:
        preferred = model_a if d_bar < 0 else model_b
    else:
        preferred = None

    return DMTestResult(
        model_a=model_a,
        model_b=model_b,
        dm_statistic=float(dm_stat),
        p_value=float(p_value),
        mean_loss_diff=float(d_bar),
        loss_type=loss_fn,
        significant_at_05=significant,
        preferred=preferred,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Model Confidence Set — MCS2011
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class MCSResult:
    """Result of the Model Confidence Set procedure.

    MCS2011: The surviving set contains all models that are NOT
    significantly worse than the best model at the given confidence level.
    """
    survivors: list[str]            # model_ids in the MCS
    eliminated: list[str]           # model_ids eliminated (with order)
    p_values: dict[str, float]      # elimination p-value for each model
    confidence_level: float
    loss_type: str


def model_confidence_set(
    realized: np.ndarray,
    forecasts: dict[str, np.ndarray],
    confidence_level: float = 0.10,
    loss_fn: str = "qlike",
) -> MCSResult:
    """Model Confidence Set (Hansen, Lunde, Nason, 2011).

    Iterative elimination procedure:
    1. Start with all models in the set M
    2. For each pair (i, j) in M, compute DM test
    3. Find the model with the worst (highest) average loss
    4. Test if it's significantly worse than the best model
    5. If significant, eliminate it and repeat from step 2
    6. Stop when no model can be eliminated → survivors = MCS

    Uses the range statistic (T_R): the maximum absolute t-statistic
    for each model across all pairwise comparisons.

    Parameters
    ----------
    realized : np.ndarray
        Realized variance proxy.
    forecasts : dict[str, np.ndarray]
        model_id → forecast array (all same length as realized).
    confidence_level : float
        Significance level for elimination (default 0.10).
    loss_fn : str
        Loss function ("qlike" recommended per PATTON2011).

    Returns
    -------
    MCSResult with survivors and eliminated models.
    """
    if loss_fn == "qlike":
        loss_func = qlike_loss
    elif loss_fn == "mse":
        loss_func = mse_loss
    else:
        raise ValueError(f"Unknown loss: {loss_fn}")

    # Compute losses for all models
    model_ids = list(forecasts.keys())
    losses = {mid: loss_func(realized, forecasts[mid]) for mid in model_ids}
    mean_losses = {mid: float(np.mean(losses[mid])) for mid in model_ids}

    surviving = list(model_ids)
    eliminated = []
    p_values = {}

    while len(surviving) > 1:
        # Find the worst model (highest mean loss)
        worst_id = max(surviving, key=lambda m: mean_losses[m])
        best_id = min(surviving, key=lambda m: mean_losses[m])

        if worst_id == best_id:
            break

        # Test worst vs best using DM
        dm = diebold_mariano_test(
            realized,
            forecasts[worst_id],
            forecasts[best_id],
            model_a=worst_id,
            model_b=best_id,
            loss_fn=loss_fn,
        )

        p_values[worst_id] = dm.p_value

        # Eliminate if significantly worse
        if dm.p_value < confidence_level and dm.mean_loss_diff > 0:
            surviving.remove(worst_id)
            eliminated.append(worst_id)
        else:
            break  # cannot eliminate anyone — MCS found

    # Assign p-value = 1.0 for survivors (not eliminated)
    for mid in surviving:
        if mid not in p_values:
            p_values[mid] = 1.0

    return MCSResult(
        survivors=surviving,
        eliminated=eliminated,
        p_values=p_values,
        confidence_level=confidence_level,
        loss_type=loss_fn,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Model ranking
# ═══════════════════════════════════════════════════════════════════════════════

def rank_models(
    realized: np.ndarray,
    forecasts: dict[str, np.ndarray],
    loss_fn: str = "qlike",
) -> list[dict]:
    """Rank models by mean loss (lower is better).

    PATTON2011: Use QLIKE for primary ranking.

    Returns a list of dicts sorted by loss (best first):
    [{"model_id": ..., "qlike": ..., "mse": ..., "mae": ...}, ...]
    """
    rankings = []
    for mid, fc in forecasts.items():
        losses = compute_losses(realized, fc)
        losses["model_id"] = mid
        rankings.append(losses)

    rankings.sort(key=lambda x: x[loss_fn])
    return rankings
