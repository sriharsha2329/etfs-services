"""Data fetching and cleaning tools — yfinance wrappers.

Derived from: ABDL2003 (data quality for realized vol construction).
"""

import time

import numpy as np
import pandas as pd
import yfinance as yf


def fetch_daily_ohlcv(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch daily OHLCV from Yahoo Finance.

    Returns DataFrame with columns: Open, High, Low, Close, Adj Close, Volume.
    Uses Adj Close for return calculations (handles splits/dividends).
    """
    t = yf.Ticker(ticker)
    df = t.history(start=start, end=end, auto_adjust=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker} ({start} to {end})")
    # Ensure timezone-naive index for easier handling
    df.index = df.index.tz_localize(None)
    return df


def fetch_multiple_tickers(
    tickers: list[str], start: str, end: str, delay: float = 0.5
) -> dict[str, pd.DataFrame]:
    """Fetch daily OHLCV for multiple tickers with rate-limit delay."""
    results = {}
    for ticker in tickers:
        try:
            results[ticker] = fetch_daily_ohlcv(ticker, start, end)
            time.sleep(delay)
        except Exception as e:
            results[ticker] = pd.DataFrame()  # Empty = failed
    return results


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Compute log returns: ln(P_t / P_{t-1}). Drop first NaN."""
    return np.log(prices / prices.shift(1)).dropna()


def check_data_quality(df: pd.DataFrame, ticker: str) -> dict:
    """Run quality checks on OHLCV data.

    Returns dict with quality metrics and flags.
    """
    if df.empty:
        return {
            "ticker": ticker,
            "ok": False,
            "error": "no data",
            "total_days": 0,
        }

    adj_close = df["Adj Close"] if "Adj Close" in df.columns else df["Close"]
    returns = compute_log_returns(adj_close)

    total_days = len(df)
    missing_pct = df["Close"].isna().mean() * 100
    zero_volume_pct = (df["Volume"] == 0).mean() * 100 if "Volume" in df.columns else 0

    return {
        "ticker": ticker,
        "ok": total_days >= 500 and missing_pct < 5,
        "total_days": total_days,
        "start_date": str(df.index[0].date()),
        "end_date": str(df.index[-1].date()),
        "missing_pct": round(missing_pct, 2),
        "zero_volume_pct": round(zero_volume_pct, 2),
        "mean_daily_return": round(float(returns.mean()), 6),
        "std_daily_return": round(float(returns.std()), 6),
        "annualized_vol": round(float(returns.std() * np.sqrt(252)), 4),
        "kurtosis": round(float(returns.kurtosis()), 2),
        "min_return": round(float(returns.min()), 4),
        "max_return": round(float(returns.max()), 4),
    }
