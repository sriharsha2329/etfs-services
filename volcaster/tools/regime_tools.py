"""Regime classification tools for volatility forecasting.

Derived from:
  PG2003: Forecasting performance is context-dependent. Model choice should
    adapt to persistence, asymmetry, jumpiness, and vol level.

  HL2005: GARCH(1,1) is hard to beat in many contexts. Don't worship
    complexity — use regime diagnostics to justify model families.

  GJR1993 / EGARCH1991: Asymmetry (leverage effect) is a key regime feature.
    If present, models that ignore it (plain GARCH, HAR) are misspecified.

  Black1976: Negative returns increase future volatility more than positive
    returns — the "leverage effect."

Approach:
  We measure regime characteristics WITHOUT fitting full GARCH MLE (that's
  Phase 5). Instead, use non-parametric statistics that are direct,
  fast, and interpretable:

  1. Persistence: autocorrelation of r²_t and |r_t|
     High autocorrelation = volatility shocks decay slowly.
     V-Lab: GARCH persistence = α+β, half-life = log(0.5)/log(α+β)
     We approximate via ρ₁(r²) which is monotonically related to α+β.

  2. Asymmetry: cross-correlation between r_t and future variance
     Negative = leverage effect (Black 1976, GJR 1993).
     Also: Engle-Ng sign bias regression.

  3. Jumpiness: excess kurtosis of returns
     Normal returns have kurtosis 3 (excess = 0).
     Fat tails = jumps or heavy-tailed innovations.

  4. Vol level: percentile rank of recent variance vs history
     Context for model selection — high-vol regimes may need
     different models than low-vol regimes.

All tools return structured diagnostics, not just numbers.
"""

import numpy as np
import pandas as pd
from scipy import stats

from volcaster.contracts import Persistence, Asymmetry, Jumpiness, VolLevel


def estimate_persistence(
    returns: pd.Series,
    max_lag: int = 22,
) -> dict:
    """Estimate volatility persistence from return autocorrelation structure.

    Derived from: PG2003 (context dependence), GARCH1986 (persistence = α+β).

    Under GARCH(1,1), the autocorrelation of r² at lag k decays as (α+β)^k.
    High ρ₁(r²) implies high persistence (slow variance decay after shocks).

    V-Lab: half-life = log(0.5) / log(α+β).
    We approximate: half_life ≈ -log(2) / log(max(ρ₁(r²), 1e-6)).

    Also computes Ljung-Box Q statistic on r² to test whether volatility
    clustering is statistically significant at all.

    Parameters
    ----------
    returns : pd.Series
        Daily log returns.
    max_lag : int
        Maximum lag for autocorrelation and Ljung-Box test.

    Returns
    -------
    dict with:
        rho1_sq: first-order autocorrelation of r²
        rho1_abs: first-order autocorrelation of |r|
        autocorr_sum_sq: sum of ρ_k(r²) for k=1..max_lag
        half_life_approx: approximate half-life in days
        ljung_box_stat: Ljung-Box Q statistic on r²
        ljung_box_pvalue: p-value of LB test (small = clustering present)
        persistence: Persistence enum (LOW / MEDIUM / HIGH)
    """
    r = returns.dropna()
    r_sq = r ** 2
    r_abs = r.abs()

    # Autocorrelations of r² and |r|
    rho1_sq = r_sq.autocorr(lag=1)
    rho1_abs = r_abs.autocorr(lag=1)

    # Sum of autocorrelations (measures total persistence)
    autocorr_sum = sum(r_sq.autocorr(lag=k) for k in range(1, max_lag + 1))

    # Half-life approximation from ρ₁(r²)
    # Under GARCH(1,1): ρ_k(r²) ∝ (α+β)^k, so ρ₁ ≈ f(α+β)
    # Half-life of variance shocks ≈ -log(2) / log(ρ₁)
    if rho1_sq > 0.01:
        half_life = -np.log(2) / np.log(rho1_sq)
    else:
        half_life = 0.0  # essentially no persistence

    # Ljung-Box test on r² (tests for volatility clustering)
    # Q = T·(T+2) · Σ_{k=1}^{m} ρ_k² / (T-k)
    T = len(r_sq)
    autocorrs = [r_sq.autocorr(lag=k) for k in range(1, max_lag + 1)]
    Q = T * (T + 2) * sum(ac ** 2 / (T - k) for k, ac in enumerate(autocorrs, 1))
    lb_pvalue = 1.0 - stats.chi2.cdf(Q, df=max_lag)

    # Classification (PG2003: context-dependent thresholds)
    # ρ₁(r²) > 0.15 is typical for equities with strong clustering
    if rho1_sq > 0.15:
        persistence = Persistence.HIGH
    elif rho1_sq > 0.05:
        persistence = Persistence.MEDIUM
    else:
        persistence = Persistence.LOW

    return {
        "rho1_sq": float(rho1_sq),
        "rho1_abs": float(rho1_abs),
        "autocorr_sum_sq": float(autocorr_sum),
        "half_life_approx": float(half_life),
        "ljung_box_stat": float(Q),
        "ljung_box_pvalue": float(lb_pvalue),
        "persistence": persistence,
    }


def estimate_asymmetry(
    returns: pd.Series,
    variance_proxy: pd.Series,
) -> dict:
    """Estimate the leverage effect / return-volatility asymmetry.

    Derived from: Black1976, GJR1993, EGARCH1991.

    The leverage effect: negative returns predict higher future variance
    than positive returns of equal magnitude.

    Measurement approaches:
    1. Cross-correlation: corr(r_t, σ²_{t+1})
       Negative = leverage effect present.

    2. GJR-style sign bias: regress σ²_{t+1} on (r_t⁻)² and (r_t⁺)²
       If β_neg > β_pos → asymmetry present.

    3. Engle-Ng sign bias statistic: coefficient of I(r_{t-1}<0) in
       regression of squared residuals.

    Parameters
    ----------
    returns : pd.Series
        Daily log returns.
    variance_proxy : pd.Series
        Daily variance proxy (e.g., Garman-Klass).

    Returns
    -------
    dict with:
        return_var_corr: corr(r_t, σ²_{t+1})
        sign_bias_coeff: Engle-Ng sign bias regression coefficient
        gjr_ratio: β_neg / β_pos from GJR-style regression
        asymmetry: Asymmetry enum (NONE / MILD / STRONG)
    """
    r = returns.dropna()
    v = variance_proxy.dropna()

    # Align series
    common = r.index.intersection(v.index)
    r = r.loc[common]
    v = v.loc[common]

    # 1. Cross-correlation: corr(r_t, σ²_{t+1})
    future_var = v.shift(-1)
    aligned = pd.DataFrame({"r": r, "fv": future_var}).dropna()
    return_var_corr = aligned["r"].corr(aligned["fv"])

    # 2. GJR-style regression: σ²_{t+1} = α + β_pos·(r⁺)² + β_neg·(r⁻)² + ε
    r_pos_sq = (r.clip(lower=0) ** 2).rename("rp_sq")
    r_neg_sq = (r.clip(upper=0) ** 2).rename("rn_sq")
    reg_data = pd.DataFrame({
        "fv": future_var,
        "rp_sq": r_pos_sq,
        "rn_sq": r_neg_sq,
    }).dropna()

    if len(reg_data) > 50:
        y = reg_data["fv"].values
        X = np.column_stack([
            reg_data["rp_sq"].values,
            reg_data["rn_sq"].values,
            np.ones(len(reg_data)),
        ])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        beta_pos, beta_neg = beta[0], beta[1]
        gjr_ratio = beta_neg / max(beta_pos, 1e-12)
    else:
        beta_pos, beta_neg = 0.0, 0.0
        gjr_ratio = 1.0

    # 3. Engle-Ng sign bias: regress r²_{t} on I(r_{t-1} < 0)
    r_sq = r ** 2
    neg_indicator = (r.shift(1) < 0).astype(float)
    sb_data = pd.DataFrame({"r_sq": r_sq, "neg_ind": neg_indicator}).dropna()
    if len(sb_data) > 50:
        y_sb = sb_data["r_sq"].values
        X_sb = np.column_stack([sb_data["neg_ind"].values, np.ones(len(sb_data))])
        beta_sb = np.linalg.lstsq(X_sb, y_sb, rcond=None)[0]
        sign_bias_coeff = beta_sb[0]
    else:
        sign_bias_coeff = 0.0

    # Classification (GJR1993: γ > 0 means leverage effect)
    if return_var_corr < -0.15 or gjr_ratio > 2.0:
        asymmetry = Asymmetry.STRONG
    elif return_var_corr < -0.05 or gjr_ratio > 1.3:
        asymmetry = Asymmetry.MILD
    else:
        asymmetry = Asymmetry.NONE

    return {
        "return_var_corr": float(return_var_corr),
        "sign_bias_coeff": float(sign_bias_coeff),
        "beta_pos": float(beta_pos),
        "beta_neg": float(beta_neg),
        "gjr_ratio": float(gjr_ratio),
        "asymmetry": asymmetry,
    }


def estimate_jumpiness(returns: pd.Series) -> dict:
    """Estimate the jumpiness / tail heaviness of returns.

    Derived from: ABDL2003 (target construction depends on jump behavior).

    Under GBM, daily log returns are Normal with kurtosis = 3 (excess = 0).
    Fat tails (excess kurtosis > 0) indicate jumps, heavy-tailed innovations,
    or time-varying volatility. Very high kurtosis suggests discrete jumps.

    Measurements:
    1. Excess kurtosis: κ - 3 (0 for Normal)
    2. Fraction of |r| > 3σ (Normal: ~0.27%)
    3. Maximum |r| / σ ratio (Normal: rarely > 4)

    Parameters
    ----------
    returns : pd.Series
        Daily log returns.

    Returns
    -------
    dict with:
        excess_kurtosis: κ - 3
        tail_fraction_3sigma: fraction of |r| > 3σ
        max_abs_return_sigma: max(|r|) / σ
        skewness: sample skewness
        jumpiness: Jumpiness enum (CALM / NORMAL / JUMPY)
    """
    r = returns.dropna()
    sigma = r.std()
    excess_kurt = float(r.kurtosis())  # pandas kurtosis is excess by default
    skew = float(r.skew())

    # Fraction of returns beyond 3σ
    # Normal expectation: 2 * Φ(-3) ≈ 0.0027
    tail_frac = float((r.abs() > 3 * sigma).mean())
    normal_tail_frac = 2 * stats.norm.sf(3)  # ≈ 0.0027

    # Maximum absolute standardized return
    max_abs_sigma = float(r.abs().max() / sigma) if sigma > 0 else 0.0

    # Classification
    # Excess kurtosis: equities typically 3-10, crypto can be 20+
    if excess_kurt > 5.0 or tail_frac > 3 * normal_tail_frac:
        jumpiness = Jumpiness.JUMPY
    elif excess_kurt > 1.0:
        jumpiness = Jumpiness.NORMAL
    else:
        jumpiness = Jumpiness.CALM

    return {
        "excess_kurtosis": excess_kurt,
        "skewness": skew,
        "tail_fraction_3sigma": tail_frac,
        "normal_expected_3sigma": float(normal_tail_frac),
        "max_abs_return_sigma": max_abs_sigma,
        "jumpiness": jumpiness,
    }


def classify_vol_level(
    variance_proxy: pd.Series,
    lookback: int = 22,
) -> dict:
    """Classify current volatility level relative to history.

    Derived from: PG2003 (context dependence), ABCD2006 (forecasting varies
    across regimes).

    Compares recent variance (last `lookback` days) to the full historical
    distribution. Reports percentile rank.

    Parameters
    ----------
    variance_proxy : pd.Series
        Daily variance proxy (e.g., Garman-Klass).
    lookback : int
        Window for "recent" variance.

    Returns
    -------
    dict with:
        recent_mean_var: mean variance over last `lookback` days
        historical_mean_var: mean variance over full history
        percentile_rank: where recent variance falls in full distribution
        annualized_vol_recent: √(recent_mean_var × 252)
        vol_level: VolLevel enum (LOW / NORMAL / HIGH)
    """
    v = variance_proxy.dropna()
    if len(v) < lookback + 50:
        return {
            "recent_mean_var": float("nan"),
            "historical_mean_var": float("nan"),
            "percentile_rank": 50.0,
            "annualized_vol_recent": float("nan"),
            "vol_level": VolLevel.NORMAL,
        }

    recent = v.iloc[-lookback:].mean()
    historical = v.mean()

    # Compute rolling mean variance, then find percentile of recent
    rolling_mean = v.rolling(lookback, min_periods=lookback).mean().dropna()
    percentile = float(stats.percentileofscore(rolling_mean.values, recent))

    ann_vol = float(np.sqrt(recent * 252)) if recent > 0 else 0.0

    if percentile > 75:
        vol_level = VolLevel.HIGH
    elif percentile < 25:
        vol_level = VolLevel.LOW
    else:
        vol_level = VolLevel.NORMAL

    return {
        "recent_mean_var": float(recent),
        "historical_mean_var": float(historical),
        "percentile_rank": percentile,
        "annualized_vol_recent": ann_vol,
        "vol_level": vol_level,
    }


def build_regime_profile(
    returns: pd.Series,
    variance_proxy: pd.Series,
    ticker: str,
) -> dict:
    """Build complete regime profile for model family selection.

    Combines all regime diagnostics into a single profile that the
    Literature & Regime Agent uses for paper-backed recommendations.

    Derived from: PG2003 (context dependence), HL2005 (baseline humility).
    """
    persistence_info = estimate_persistence(returns)
    asymmetry_info = estimate_asymmetry(returns, variance_proxy)
    jumpiness_info = estimate_jumpiness(returns)
    vol_level_info = classify_vol_level(variance_proxy)

    return {
        "ticker": ticker,
        "persistence": persistence_info,
        "asymmetry": asymmetry_info,
        "jumpiness": jumpiness_info,
        "vol_level": vol_level_info,
    }
