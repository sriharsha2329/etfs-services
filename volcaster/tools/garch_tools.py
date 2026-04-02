"""GARCH family models — hand-coded MLE, no external libraries.

Derived from:
  ARCH1982 (Engle): Foundation of conditional variance modeling.
  GARCH1986 (Bollerslev): σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}
    Log-likelihood: ℓ = -½ Σ [ln(2π) + ln(σ²_t) + ε²_t/σ²_t]
    Constraints: ω > 0, α ≥ 0, β ≥ 0, α + β < 1
    Unconditional variance: ω/(1-α-β)
    Half-life: log(0.5)/log(α+β)

  GJR1993 (Glosten-Jagannathan-Runkle):
    σ²_t = ω + α·ε²_{t-1} + γ·ε²_{t-1}·I(ε_{t-1}<0) + β·σ²_{t-1}
    Persistence: α + β + γ/2 < 1
    γ > 0 captures leverage effect (negative shocks increase vol more)
    V-Lab: stationarity requires α + β + γ/2 < 1

  EGARCH1991 (Nelson):
    ln(σ²_t) = ω + α·(|z_{t-1}| - E[|z_{t-1}|]) + γ·z_{t-1} + β·ln(σ²_{t-1})
    z_t = ε_t/σ_t (standardized residual)
    E[|z|] = √(2/π) ≈ 0.7979 for standard Normal
    No positivity constraints needed (log ensures σ² > 0)
    Persistence: |β| < 1
    V-Lab: negative γ = leverage effect

  HL2005: GARCH(1,1) is hard to beat. It's the benchmark.

All models estimated via MLE using scipy.optimize.minimize (L-BFGS-B).
Variance recursion is pure numpy for speed.
"""

import numpy as np
from dataclasses import dataclass
from scipy.optimize import minimize


# E[|z|] for standard Normal = √(2/π)
_E_ABS_Z_NORMAL = np.sqrt(2.0 / np.pi)


@dataclass
class GARCHResult:
    """Result from fitting a GARCH-family model.

    Stores estimated parameters, log-likelihood, and metadata.
    """
    model: str                      # "garch", "gjr", "egarch"
    params: dict                    # named parameters
    loglik: float                   # maximized log-likelihood
    sigma2: np.ndarray              # fitted conditional variance series
    converged: bool
    persistence: float              # α+β (GARCH), α+β+γ/2 (GJR), β (EGARCH)
    unconditional_var: float | None # ω/(1-α-β) if stationary
    half_life: float | None         # log(0.5)/log(persistence)
    n_obs: int


# ═══════════════════════════════════════════════════════════════════════════════
# GARCH(1,1) — Bollerslev (1986)
# ═══════════════════════════════════════════════════════════════════════════════

def _garch11_sigma2(omega: float, alpha: float, beta: float,
                     returns: np.ndarray, sigma2_init: float) -> np.ndarray:
    """Conditional variance recursion for GARCH(1,1).

    σ²_t = ω + α·r²_{t-1} + β·σ²_{t-1}

    (Assumes μ=0 for simplicity — standard in vol forecasting literature.)
    """
    T = len(returns)
    sigma2 = np.empty(T)
    sigma2[0] = sigma2_init

    for t in range(1, T):
        sigma2[t] = omega + alpha * returns[t - 1] ** 2 + beta * sigma2[t - 1]
        if sigma2[t] < 1e-12:
            sigma2[t] = 1e-12  # numerical floor

    return sigma2


def _garch11_negloglik(params: np.ndarray, returns: np.ndarray,
                        sigma2_init: float) -> float:
    """Negative log-likelihood for GARCH(1,1).

    ℓ = -½ Σ [ln(2π) + ln(σ²_t) + r²_t/σ²_t]
    """
    omega, alpha, beta = params
    sigma2 = _garch11_sigma2(omega, alpha, beta, returns, sigma2_init)

    # Gaussian log-likelihood (Bollerslev 1986, eq. 9)
    ll = -0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + returns ** 2 / sigma2)

    if not np.isfinite(ll):
        return 1e10
    return -ll


def fit_garch11(returns: np.ndarray) -> GARCHResult:
    """Fit GARCH(1,1) via MLE with grid-search initialization.

    Bollerslev (1986): σ²_t = ω + α·r²_{t-1} + β·σ²_{t-1}

    Initialization strategy (per frds.io/algorithms/garch):
      Grid search over persistence levels and α values to find good
      starting point, then refine with L-BFGS-B. This avoids local
      optima that trap single-start optimization.

    Bounds: ω ∈ (1e-8, 10·Var(r)), α ∈ (1e-6, 0.5), β ∈ (1e-6, 0.999)
    Initialization: σ²_0 = Var(r) (sample unconditional variance)
    """
    var_r = np.var(returns)
    sigma2_init = var_r

    bounds = [
        (1e-8, 10.0 * var_r),   # omega
        (1e-6, 0.50),            # alpha
        (1e-6, 0.999),           # beta
    ]

    # Grid search for starting values (frds.io recommendation)
    best_nll = np.inf
    best_x0 = np.array([0.05 * var_r, 0.05, 0.90])
    for persistence in [0.90, 0.95, 0.98]:
        for alpha in [0.03, 0.06, 0.10, 0.15]:
            beta = persistence - alpha
            if beta < 0.01 or beta > 0.999:
                continue
            omega = var_r * (1 - persistence)
            if omega < 1e-8:
                omega = 1e-8
            x0 = np.array([omega, alpha, beta])
            nll = _garch11_negloglik(x0, returns, sigma2_init)
            if nll < best_nll:
                best_nll = nll
                best_x0 = x0.copy()

    result = minimize(
        _garch11_negloglik, best_x0, args=(returns, sigma2_init),
        method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-10},
    )

    omega, alpha, beta = result.x
    sigma2 = _garch11_sigma2(omega, alpha, beta, returns, sigma2_init)
    persistence = alpha + beta

    uncond_var = omega / (1 - persistence) if persistence < 1.0 else None
    half_life = np.log(0.5) / np.log(persistence) if 0 < persistence < 1.0 else None

    return GARCHResult(
        model="garch",
        params={"omega": omega, "alpha": alpha, "beta": beta},
        loglik=-result.fun,
        sigma2=sigma2,
        converged=result.success,
        persistence=persistence,
        unconditional_var=uncond_var,
        half_life=half_life,
        n_obs=len(returns),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# GJR-GARCH(1,1) — Glosten, Jagannathan, Runkle (1993)
# ═══════════════════════════════════════════════════════════════════════════════

def _gjr_sigma2(omega: float, alpha: float, gamma: float, beta: float,
                 returns: np.ndarray, sigma2_init: float) -> np.ndarray:
    """Conditional variance recursion for GJR-GARCH(1,1).

    σ²_t = ω + α·r²_{t-1} + γ·r²_{t-1}·I(r_{t-1}<0) + β·σ²_{t-1}

    V-Lab: stationarity requires α + β + γ/2 < 1
    """
    T = len(returns)
    sigma2 = np.empty(T)
    sigma2[0] = sigma2_init

    for t in range(1, T):
        r_prev_sq = returns[t - 1] ** 2
        indicator = 1.0 if returns[t - 1] < 0 else 0.0
        sigma2[t] = omega + alpha * r_prev_sq + gamma * r_prev_sq * indicator + beta * sigma2[t - 1]
        if sigma2[t] < 1e-12:
            sigma2[t] = 1e-12

    return sigma2


def _gjr_negloglik(params: np.ndarray, returns: np.ndarray,
                    sigma2_init: float) -> float:
    """Negative log-likelihood for GJR-GARCH(1,1).

    Same Gaussian likelihood as GARCH(1,1) but with GJR variance equation.
    """
    omega, alpha, gamma, beta = params
    sigma2 = _gjr_sigma2(omega, alpha, gamma, beta, returns, sigma2_init)

    ll = -0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + returns ** 2 / sigma2)

    if not np.isfinite(ll):
        return 1e10
    return -ll


def fit_gjr_garch(returns: np.ndarray) -> GARCHResult:
    """Fit GJR-GARCH(1,1) via MLE.

    GJR1993: σ²_t = ω + α·r²_{t-1} + γ·r²_{t-1}·I(r<0) + β·σ²_{t-1}

    γ > 0 captures leverage effect (negative shocks increase vol more).
    Persistence = α + β + γ/2 (V-Lab).
    """
    var_r = np.var(returns)
    sigma2_init = var_r

    x0 = np.array([0.05 * var_r, 0.03, 0.04, 0.88])
    bounds = [
        (1e-8, 10.0 * var_r),   # omega
        (1e-6, 0.50),            # alpha
        (0.0, 0.50),             # gamma (≥0 for leverage)
        (1e-6, 0.999),           # beta
    ]

    result = minimize(
        _gjr_negloglik, x0, args=(returns, sigma2_init),
        method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-10},
    )

    omega, alpha, gamma, beta = result.x
    sigma2 = _gjr_sigma2(omega, alpha, gamma, beta, returns, sigma2_init)
    persistence = alpha + beta + gamma / 2.0

    uncond_var = omega / (1 - persistence) if persistence < 1.0 else None
    half_life = np.log(0.5) / np.log(persistence) if 0 < persistence < 1.0 else None

    return GARCHResult(
        model="gjr",
        params={"omega": omega, "alpha": alpha, "gamma": gamma, "beta": beta},
        loglik=-result.fun,
        sigma2=sigma2,
        converged=result.success,
        persistence=persistence,
        unconditional_var=uncond_var,
        half_life=half_life,
        n_obs=len(returns),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# EGARCH(1,1) — Nelson (1991)
# ═══════════════════════════════════════════════════════════════════════════════

def _egarch_log_sigma2(omega: float, alpha: float, gamma: float, beta: float,
                        returns: np.ndarray, log_sigma2_init: float) -> np.ndarray:
    """Conditional log-variance recursion for EGARCH(1,1).

    Nelson (1991):
    ln(σ²_t) = ω + α·(|z_{t-1}| - E[|z_{t-1}|]) + γ·z_{t-1} + β·ln(σ²_{t-1})

    where z_t = r_t / σ_t (standardized residual)
    E[|z|] = √(2/π) for standard Normal

    V-Lab: negative γ = leverage effect (negative shocks increase vol more)
    No positivity constraints needed.
    """
    T = len(returns)
    log_s2 = np.empty(T)
    log_s2[0] = log_sigma2_init

    for t in range(1, T):
        sigma_prev = np.exp(0.5 * log_s2[t - 1])
        if sigma_prev < 1e-8:
            sigma_prev = 1e-8
        z = returns[t - 1] / sigma_prev

        # Nelson (1991) specification
        news_impact = alpha * (np.abs(z) - _E_ABS_Z_NORMAL) + gamma * z
        log_s2[t] = omega + news_impact + beta * log_s2[t - 1]

        # Clip to prevent numerical overflow
        log_s2[t] = np.clip(log_s2[t], -30, 10)

    return log_s2


def _egarch_negloglik(params: np.ndarray, returns: np.ndarray,
                       log_sigma2_init: float) -> float:
    """Negative log-likelihood for EGARCH(1,1).

    Uses same Gaussian likelihood but with σ²_t = exp(log_σ²_t).
    """
    omega, alpha, gamma, beta = params
    log_s2 = _egarch_log_sigma2(omega, alpha, gamma, beta, returns, log_sigma2_init)
    sigma2 = np.exp(log_s2)

    ll = -0.5 * np.sum(np.log(2 * np.pi) + log_s2 + returns ** 2 / sigma2)

    if not np.isfinite(ll):
        return 1e10
    return -ll


def fit_egarch(returns: np.ndarray) -> GARCHResult:
    """Fit EGARCH(1,1) via MLE.

    Nelson (1991):
    ln(σ²_t) = ω + α·(|z_{t-1}| - E[|z|]) + γ·z_{t-1} + β·ln(σ²_{t-1})

    No positivity constraints needed (log ensures σ² > 0).
    Persistence = |β|. Stationarity: |β| < 1.
    γ < 0 for equities (leverage effect).
    """
    var_r = np.var(returns)
    log_sigma2_init = np.log(var_r)

    x0 = np.array([
        np.log(var_r) * 0.05,  # omega (intercept in log-variance)
        0.10,                   # alpha (magnitude effect)
        -0.05,                  # gamma (leverage, negative for equities)
        0.95,                   # beta (persistence)
    ])
    bounds = [
        (-10, 10),              # omega (no constraint — it's log-space)
        (-2, 2),                # alpha
        (-2, 2),                # gamma (negative = leverage)
        (-0.999, 0.999),        # beta (|β| < 1 for stationarity)
    ]

    result = minimize(
        _egarch_negloglik, x0, args=(returns, log_sigma2_init),
        method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-10},
    )

    omega, alpha, gamma, beta = result.x
    log_s2 = _egarch_log_sigma2(omega, alpha, gamma, beta, returns, log_sigma2_init)
    sigma2 = np.exp(log_s2)

    persistence = abs(beta)
    half_life = np.log(0.5) / np.log(persistence) if 0 < persistence < 1.0 else None

    return GARCHResult(
        model="egarch",
        params={"omega": omega, "alpha": alpha, "gamma": gamma, "beta": beta},
        loglik=-result.fun,
        sigma2=sigma2,
        converged=result.success,
        persistence=persistence,
        unconditional_var=None,  # EGARCH unconditional var has complex formula
        half_life=half_life,
        n_obs=len(returns),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Forecasting
# ═══════════════════════════════════════════════════════════════════════════════

def forecast_garch(result: GARCHResult, h: int = 1) -> np.ndarray:
    """Generate h-step-ahead variance forecasts from a fitted GARCH model.

    For h=1 (one-step-ahead):
      GARCH:  σ²_{T+1} = ω + α·r²_T + β·σ²_T
      GJR:    σ²_{T+1} = ω + α·r²_T + γ·r²_T·I(r_T<0) + β·σ²_T
      EGARCH: ln(σ²_{T+1}) = ω + α·(|z_T|-E[|z|]) + γ·z_T + β·ln(σ²_T)

    For h > 1, iterates using E[r²_{T+k}] = σ²_{T+k} (law of iterated expectations).
    """
    forecasts = np.empty(h)
    p = result.params

    if result.model == "garch":
        omega, alpha, beta = p["omega"], p["alpha"], p["beta"]
        # One-step-ahead from the last observation
        sigma2_prev = result.sigma2[-1]
        for k in range(h):
            if k == 0:
                # The next period forecast is deterministic given T information
                forecasts[k] = sigma2_prev  # σ²_{T+1|T} is already computed
            else:
                # Multi-step: E[σ²_{T+k}] = ω + (α+β)·E[σ²_{T+k-1}]
                forecasts[k] = omega + (alpha + beta) * forecasts[k - 1]

    elif result.model == "gjr":
        omega, alpha, gamma, beta = p["omega"], p["alpha"], p["gamma"], p["beta"]
        sigma2_prev = result.sigma2[-1]
        for k in range(h):
            if k == 0:
                forecasts[k] = sigma2_prev
            else:
                # Multi-step: E[I(r<0)] = 0.5 under symmetric innovations
                forecasts[k] = omega + (alpha + gamma * 0.5 + beta) * forecasts[k - 1]

    elif result.model == "egarch":
        omega, alpha, gamma_e, beta = p["omega"], p["alpha"], p["gamma"], p["beta"]
        log_sigma2_prev = np.log(result.sigma2[-1])
        for k in range(h):
            if k == 0:
                forecasts[k] = result.sigma2[-1]
            else:
                # Multi-step for EGARCH is approximate:
                # E[ln σ²_{T+k}] ≈ ω + β·E[ln σ²_{T+k-1}]
                # (the news impact terms have zero expectation)
                log_f = omega + beta * np.log(forecasts[k - 1])
                forecasts[k] = np.exp(log_f)

    return forecasts
