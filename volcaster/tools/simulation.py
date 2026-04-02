"""GBM Monte Carlo simulation for estimator verification.

Derived from:
  ABDL2003: Target construction needs ground truth for validation.
  Parkinson1980, GK1980, RS1991, YZ2000: Each estimator has known
  mathematical properties under Geometric Brownian Motion that can
  be verified via simulation with known true σ.

Purpose:
  Generate synthetic OHLC data where the TRUE volatility is known.
  This lets tests verify:
    1. Unbiasedness: E[estimator] ≈ σ²_true
    2. Efficiency: Var(Parkinson)/Var(squared_return) ≈ 1/5.2
    3. Drift independence: Rogers-Satchell unbiased under any μ
    4. Yang-Zhang: handles opening jumps

All simulations use vectorized numpy for speed.
Keep N small (~500-1000 days) — Temporal scales later.
"""

import numpy as np
import pandas as pd


def simulate_gbm_ohlc(
    n_days: int = 500,
    annual_vol: float = 0.20,
    annual_drift: float = 0.0,
    intraday_steps: int = 78,
    s0: float = 100.0,
    overnight_vol: float = 0.0,
    seed: int | None = None,
) -> tuple[pd.DataFrame, float]:
    """Simulate GBM OHLC data with known true volatility.

    Model: dS/S = μ·dt + σ·dW  (Geometric Brownian Motion)

    Discrete: S_{t+δ} = S_t · exp((μ - σ²/2)·δ + σ·√δ·Z),  Z ~ N(0,1)

    For each trading day, simulates `intraday_steps` price observations
    to produce Open, High, Low, Close. More steps → closer to continuous
    GBM (where theoretical efficiency ratios hold exactly).

    Parameters
    ----------
    n_days : int
        Number of trading days to simulate.
    annual_vol : float
        Annualized volatility σ (e.g., 0.20 = 20%).
    annual_drift : float
        Annualized drift μ (e.g., 0.10 = 10% per year).
    intraday_steps : int
        Price observations per day. 78 ≈ one per 5 min in 6.5h session.
        Higher = more accurate OHLC but slower.
    s0 : float
        Initial price.
    overnight_vol : float
        If > 0, adds overnight gaps: O_t = C_{t-1} · exp(N(0, σ_overnight²/252)).
        For testing Yang-Zhang (2000) which handles opening jumps.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    df : pd.DataFrame
        OHLC + Volume data with DatetimeIndex.
    true_daily_var : float
        The known true daily variance = σ² / 252.
        All estimators should recover this value in expectation.
    """
    rng = np.random.default_rng(seed)

    dt_day = 1.0 / 252.0
    dt_step = dt_day / intraday_steps
    true_daily_var = annual_vol ** 2 * dt_day

    # Vectorized intraday simulation: (n_days, intraday_steps) random draws
    Z = rng.standard_normal((n_days, intraday_steps))
    step_log_ret = (annual_drift - 0.5 * annual_vol ** 2) * dt_step + annual_vol * np.sqrt(dt_step) * Z

    # Cumulative log returns within each day, relative to open
    # Prepend zero column (open price = reference point)
    cum_log_ret = np.hstack([np.zeros((n_days, 1)), np.cumsum(step_log_ret, axis=1)])
    rel_prices = np.exp(cum_log_ret)

    # OHLC relative to open = 1
    highs_rel = rel_prices.max(axis=1)
    lows_rel = rel_prices.min(axis=1)
    closes_rel = rel_prices[:, -1]

    # Chain days together (sequential — each open depends on prior close)
    opens = np.empty(n_days)
    highs = np.empty(n_days)
    lows = np.empty(n_days)
    closes = np.empty(n_days)

    prev_close = s0
    for day in range(n_days):
        if overnight_vol > 0:
            gap = rng.normal(0.0, overnight_vol * np.sqrt(dt_day))
            open_price = prev_close * np.exp(gap)
        else:
            open_price = prev_close

        opens[day] = open_price
        highs[day] = open_price * highs_rel[day]
        lows[day] = open_price * lows_rel[day]
        closes[day] = open_price * closes_rel[day]
        prev_close = closes[day]

    dates = pd.bdate_range(start="2020-01-01", periods=n_days)
    df = pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes,
         "Volume": rng.integers(1_000_000, 10_000_000, size=n_days)},
        index=dates,
    )
    return df, true_daily_var


def simulate_gbm_returns(
    n_days: int = 500,
    annual_vol: float = 0.20,
    annual_drift: float = 0.0,
    seed: int | None = None,
) -> tuple[pd.Series, float]:
    """Simulate daily log returns from GBM (no intraday needed).

    r_t = (μ - σ²/2)·Δt + σ·√Δt·Z_t,  Z_t ~ N(0,1)

    Returns
    -------
    returns : pd.Series
        Daily log returns.
    true_daily_var : float
        σ² / 252.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    true_daily_var = annual_vol ** 2 * dt

    Z = rng.standard_normal(n_days)
    returns = (annual_drift - 0.5 * annual_vol ** 2) * dt + annual_vol * np.sqrt(dt) * Z

    dates = pd.bdate_range(start="2020-01-01", periods=n_days)
    return pd.Series(returns, index=dates, name="log_return"), true_daily_var
