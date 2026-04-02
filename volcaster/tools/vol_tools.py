"""Volatility estimation and target construction tools.

Implements volatility proxies and targets grounded in the literature:

ABDL2003: Realized variance from high-frequency data (gold standard target).
          When intraday data unavailable, daily proxies are ranked by efficiency.

Parkinson (1980): Range-based estimator using High/Low.
    σ² = (1 / (4·ln(2))) · (ln(H/L))²
    ~5x more efficient than close-to-close under GBM.

Garman-Klass (1980): OHLC-based minimum variance estimator.
    σ² = 0.5·(ln(H/L))² − (2·ln(2)−1)·(ln(C/O))²
    ~8x more efficient than close-to-close.

Rogers-Satchell (1991): Drift-independent range estimator using OHLC.
    σ² = ln(H/C)·ln(H/O) + ln(L/C)·ln(L/O)
    Robust to non-zero drift (unlike Parkinson).

Yang-Zhang (2000): Combines overnight, open-to-close, and Rogers-Satchell.
    Most efficient estimator that handles opening jumps.

PATTON2011: Choice of volatility proxy affects model ranking.
    QLIKE loss is robust to imperfect proxies; MSE is not.

All functions operate on daily OHLCV data and return VARIANCE (σ²),
not volatility (σ). Annualization multiplies variance by 252.
The caller takes sqrt() if they want volatility.
"""

import numpy as np
import pandas as pd

from volcaster.config import TRADING_DAYS_PER_YEAR


# =============================================================================
# Daily variance proxies (one value per day)
# =============================================================================

def squared_return_variance(returns: pd.Series) -> pd.Series:
    """Simplest variance proxy: r²_t.

    Unbiased but extremely noisy estimator of daily variance.
    Used as the 'realized' measure when nothing better is available.
    """
    return returns ** 2


def parkinson_variance(high: pd.Series, low: pd.Series) -> pd.Series:
    """Parkinson (1980) daily variance estimator from High/Low.

    σ²_t = (1 / (4·ln(2))) · [ln(H_t / L_t)]²

    Assumes: continuous trading, no drift, no opening jumps.
    Efficiency: ~5.2x close-to-close (under GBM).
    Bias: underestimates in presence of jumps or discrete trading.
    """
    log_hl = np.log(high / low)
    return (1.0 / (4.0 * np.log(2.0))) * log_hl ** 2


def garman_klass_variance(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.Series:
    """Garman-Klass (1980) OHLC variance estimator.

    σ²_t = 0.5·[ln(H/L)]² − (2·ln(2)−1)·[ln(C/O)]²

    Minimum variance unbiased estimator given OHLC under GBM.
    Efficiency: ~7.4x close-to-close.
    Assumes: no drift, no opening jumps.
    """
    log_hl = np.log(high / low)
    log_co = np.log(close / open_)
    return 0.5 * log_hl ** 2 - (2.0 * np.log(2.0) - 1.0) * log_co ** 2


def rogers_satchell_variance(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.Series:
    """Rogers-Satchell (1991) drift-independent variance estimator.

    σ²_t = ln(H/C)·ln(H/O) + ln(L/C)·ln(L/O)

    Key advantage: unbiased even with non-zero drift.
    Parkinson and Garman-Klass are biased when drift ≠ 0.
    """
    log_hc = np.log(high / close)
    log_ho = np.log(high / open_)
    log_lc = np.log(low / close)
    log_lo = np.log(low / open_)
    return log_hc * log_ho + log_lc * log_lo


def yang_zhang_variance(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series,
    window: int = 22
) -> pd.Series:
    """Yang-Zhang (2000) variance estimator — most efficient with opening jumps.

    Combines three components:
    1. Overnight variance: σ²_o = Var(ln(O_t / C_{t-1}))
    2. Open-to-close variance: σ²_c = Var(ln(C_t / O_t))
    3. Rogers-Satchell variance: σ²_rs

    σ²_YZ = σ²_o + k·σ²_c + (1−k)·σ²_rs
    where k = 0.34 / (1.34 + (window+1)/(window−1))

    This is the most efficient estimator that handles opening jumps,
    which are common in practice (overnight news, gap opens).
    """
    log_oc = np.log(open_ / close.shift(1))  # overnight return
    log_co = np.log(close / open_)             # open-to-close return

    # Rolling variance of overnight returns
    var_overnight = log_oc.rolling(window=window, min_periods=window).var()

    # Rolling variance of open-to-close returns
    var_close = log_co.rolling(window=window, min_periods=window).var()

    # Rolling mean of Rogers-Satchell daily variance
    rs_daily = rogers_satchell_variance(open_, high, low, close)
    var_rs = rs_daily.rolling(window=window, min_periods=window).mean()

    # Optimal k from Yang-Zhang (2000)
    k = 0.34 / (1.34 + (window + 1) / (window - 1))

    return var_overnight + k * var_close + (1 - k) * var_rs


# =============================================================================
# Rolling / smoothed variance estimators
# =============================================================================

def ewma_variance(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA variance (exponentially weighted).

    σ²_t = λ·σ²_{t-1} + (1−λ)·r²_{t-1}

    JP Morgan RiskMetrics (1996) standard: λ=0.94 for daily.
    Equivalent to EWM with span = 2/(1-λ) - 1 ≈ 32.3 for λ=0.94.

    Note: this is a FORECAST (uses info up to t-1), not a proxy.
    """
    span = 2.0 / (1.0 - lam) - 1.0
    return returns.pow(2).ewm(span=span, min_periods=int(span)).mean()


def rolling_mean_variance(
    daily_var: pd.Series, window: int = 22
) -> pd.Series:
    """Simple rolling average of a daily variance proxy.

    Used to smooth noisy daily proxies into a usable target.
    Mean(σ²_{t-window+1}, ..., σ²_t)
    """
    return daily_var.rolling(window=window, min_periods=window).mean()


# =============================================================================
# HAR-RV target components (CORSI2009)
# =============================================================================

def har_rv_components(daily_var: pd.Series) -> pd.DataFrame:
    """Compute the three HAR-RV components from daily variance (CORSI2009).

    RV^(d)_t = daily_var_t                    (1-day realized variance)
    RV^(w)_t = (1/5) Σ daily_var_{t-i}, i=0..4   (5-day average)
    RV^(m)_t = (1/22) Σ daily_var_{t-i}, i=0..21  (22-day average)

    The HAR model then regresses:
    RV^(d)_{t+1} = β_0 + β_d·RV^(d)_t + β_w·RV^(w)_t + β_m·RV^(m)_t + ε_{t+1}
    """
    df = pd.DataFrame(index=daily_var.index)
    df["rv_d"] = daily_var
    df["rv_w"] = daily_var.rolling(window=5, min_periods=5).mean()
    df["rv_m"] = daily_var.rolling(window=22, min_periods=22).mean()
    return df


# =============================================================================
# Master target builder
# =============================================================================

def build_all_variance_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Build all variance targets/proxies from OHLCV data.

    Returns a DataFrame where each column is a daily variance estimate.
    NOT annualized — caller annualizes if needed (multiply by 252).
    NOT square-rooted — these are VARIANCES, not volatilities.

    This is deliberate: QLIKE loss (PATTON2011) operates on variance,
    and GARCH models forecast variance, so the entire system works in
    variance space until the final presentation step.
    """
    adj_close = df.get("Adj Close", df["Close"])
    returns = np.log(adj_close / adj_close.shift(1))

    targets = pd.DataFrame(index=df.index)
    targets["returns"] = returns

    # Daily variance proxies (one per day)
    targets["sq_return"] = squared_return_variance(returns)
    targets["parkinson"] = parkinson_variance(df["High"], df["Low"])
    targets["garman_klass"] = garman_klass_variance(
        df["Open"], df["High"], df["Low"], df["Close"]
    )
    targets["rogers_satchell"] = rogers_satchell_variance(
        df["Open"], df["High"], df["Low"], df["Close"]
    )

    # Yang-Zhang (rolling, needs window)
    targets["yang_zhang"] = yang_zhang_variance(
        df["Open"], df["High"], df["Low"], df["Close"], window=22
    )

    # EWMA variance (RiskMetrics λ=0.94)
    targets["ewma_094"] = ewma_variance(returns, lam=0.94)

    # HAR components from Garman-Klass daily variance (best daily proxy)
    har = har_rv_components(targets["garman_klass"])
    targets["rv_d"] = har["rv_d"]
    targets["rv_w"] = har["rv_w"]
    targets["rv_m"] = har["rv_m"]

    return targets.dropna()
