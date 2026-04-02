"""Feature engineering tools for volatility forecasting.

Derived from:
  CORSI2009: The HAR-RV model uses three variance components at different
    horizons — daily (1d), weekly (5d), monthly (22d). The regression is:
    RV_{t+1} = β_0 + β_d·RV^(d)_t + β_w·RV^(w)_t + β_m·RV^(m)_t + ε_{t+1}

  ABCD2006: Information sets should include lagged returns, realized measures,
    and potentially options/macro data. We start with the simplest sets.

  GJR1993/EGARCH1991: Asymmetric effects — negative returns increase vol more.
    We capture this with signed return features (r+ and r-).

Feature Packs:
  1. hist_only: lagged returns, squared returns, absolute returns
  2. har_realized: HAR components (rv_d, rv_w, rv_m) from variance proxy
  3. asymmetry: signed returns (r+, r-) for leverage effect detection
  4. volume: volume ratio features (optional)
  5. calendar: day-of-week effects

ALL features are time-t information only (lagged by ≥1 day). No look-ahead.
"""

import numpy as np
import pandas as pd

from volcaster.tools.vol_tools import har_rv_components


# =============================================================================
# Feature Pack 1: Historical returns
# =============================================================================

def build_return_features(returns: pd.Series, lags: list[int] | None = None) -> pd.DataFrame:
    """Lagged returns, squared returns, and absolute returns.

    These capture the autoregressive structure of returns and the
    first-order relationship between returns and future volatility.

    All shifted by appropriate lags to prevent look-ahead.
    """
    if lags is None:
        lags = [1, 2, 3, 5, 10, 22]

    df = pd.DataFrame(index=returns.index)

    # Lagged raw returns
    for lag in lags:
        df[f"ret_lag_{lag}"] = returns.shift(lag)

    # Lagged squared returns (simple vol proxy)
    df["sq_ret_lag_1"] = (returns ** 2).shift(1)
    df["sq_ret_lag_5_avg"] = (returns ** 2).rolling(5).mean().shift(1)

    # Lagged absolute returns
    df["abs_ret_lag_1"] = returns.abs().shift(1)

    return df


# =============================================================================
# Feature Pack 2: HAR realized variance components (CORSI2009)
# =============================================================================

def build_har_features(daily_variance: pd.Series) -> pd.DataFrame:
    """HAR-RV feature pack per CORSI2009 exact specification.

    The HAR model:
      RV_{t+1} = β_0 + β_d·RV^(d)_t + β_w·RV^(w)_t + β_m·RV^(m)_t + ε_{t+1}

    Where:
      RV^(d)_t = σ²_t              (today's daily variance)
      RV^(w)_t = (1/5) Σ_{i=0}^{4} σ²_{t-i}    (5-day average variance)
      RV^(m)_t = (1/22) Σ_{i=0}^{21} σ²_{t-i}   (22-day average variance)

    Features are at time t (available for forecasting t+1).
    Note: rv_d, rv_w, rv_m from har_rv_components are already time-t values.
    We shift by 1 here to make them valid predictors for t+1.
    """
    har = har_rv_components(daily_variance)

    df = pd.DataFrame(index=daily_variance.index)
    df["har_rv_d"] = har["rv_d"].shift(1)   # yesterday's daily variance
    df["har_rv_w"] = har["rv_w"].shift(1)   # yesterday's weekly avg variance
    df["har_rv_m"] = har["rv_m"].shift(1)   # yesterday's monthly avg variance

    # Log variants (HAR-logRV often performs better — CORSI2009 extension)
    # log(RV) is more Gaussian, which helps OLS estimation
    eps = 1e-12  # prevent log(0)
    df["har_log_rv_d"] = np.log(har["rv_d"].clip(lower=eps)).shift(1)
    df["har_log_rv_w"] = np.log(har["rv_w"].clip(lower=eps)).shift(1)
    df["har_log_rv_m"] = np.log(har["rv_m"].clip(lower=eps)).shift(1)

    return df


# =============================================================================
# Feature Pack 3: Asymmetry / leverage features (GJR1993, EGARCH1991)
# =============================================================================

def build_asymmetry_features(returns: pd.Series) -> pd.DataFrame:
    """Signed return features for capturing leverage/asymmetry.

    The leverage effect (Black 1976): negative returns increase future vol
    more than positive returns of the same magnitude.

    r+_t = max(r_t, 0)     — positive return component
    r-_t = min(r_t, 0)     — negative return component (always ≤ 0)

    Also: squared positive/negative for direct GJR-type features.
    """
    df = pd.DataFrame(index=returns.index)

    # Signed returns (lagged)
    df["r_pos"] = returns.clip(lower=0).shift(1)
    df["r_neg"] = returns.clip(upper=0).shift(1)

    # Squared signed returns (for GJR-style asymmetry)
    df["sq_r_pos"] = (returns.clip(lower=0) ** 2).shift(1)
    df["sq_r_neg"] = (returns.clip(upper=0) ** 2).shift(1)

    # Indicator: was yesterday's return negative?
    df["neg_indicator"] = (returns < 0).astype(float).shift(1)

    # Rolling asymmetry ratio (5-day)
    neg_var = (returns.clip(upper=0) ** 2).rolling(5).mean()
    pos_var = (returns.clip(lower=0) ** 2).rolling(5).mean()
    df["asym_ratio_5"] = (neg_var / (pos_var + 1e-12)).shift(1)

    return df


# =============================================================================
# Feature Pack 4: Volume features
# =============================================================================

def build_volume_features(volume: pd.Series) -> pd.DataFrame:
    """Volume-based features.

    High volume often accompanies high volatility (mixture-of-distributions
    hypothesis, Clark 1973). Volume contains information about information
    arrival rate.
    """
    df = pd.DataFrame(index=volume.index)

    # Volume ratio: today / 22-day average (lagged)
    avg_22 = volume.rolling(22, min_periods=22).mean()
    df["vol_ratio_22"] = (volume / avg_22).shift(1)

    # Log volume change (lagged)
    df["log_vol_change"] = np.log(volume / volume.shift(1)).shift(1)

    return df


# =============================================================================
# Feature Pack 5: Calendar features
# =============================================================================

def build_calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar dummy features.

    Day-of-week effects are well-documented in volatility:
    - Monday: higher vol (weekend information accumulation)
    - Friday: lower vol (reduced trading before weekend)
    """
    df = pd.DataFrame(index=dates)
    dow = dates.dayofweek
    for d, name in enumerate(["mon", "tue", "wed", "thu", "fri"]):
        df[f"dow_{name}"] = (dow == d).astype(float)
    return df


# =============================================================================
# Master feature builder
# =============================================================================

def build_full_feature_matrix(
    ohlcv: pd.DataFrame,
    daily_variance: pd.Series,
    include_volume: bool = True,
    include_calendar: bool = True,
) -> pd.DataFrame:
    """Build the complete feature matrix from OHLCV data and a variance proxy.

    Combines all feature packs, drops NaN rows (warmup period ~22 days).
    Returns a clean, aligned feature DataFrame.

    Parameters:
      ohlcv: Raw OHLCV data
      daily_variance: Chosen daily variance proxy (e.g., Garman-Klass)
      include_volume: Whether to include volume features
      include_calendar: Whether to include day-of-week dummies
    """
    adj_close = ohlcv.get("Adj Close", ohlcv["Close"])
    returns = np.log(adj_close / adj_close.shift(1))

    parts = [
        build_return_features(returns),
        build_har_features(daily_variance),
        build_asymmetry_features(returns),
    ]

    if include_volume and "Volume" in ohlcv.columns:
        parts.append(build_volume_features(ohlcv["Volume"]))

    if include_calendar:
        parts.append(build_calendar_features(ohlcv.index))

    features = pd.concat(parts, axis=1)
    return features.dropna()
