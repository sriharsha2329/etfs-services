"""Run volatility-strategy backtest across all 10 tickers.

Uses our rolling forecast infrastructure to generate out-of-sample
vol forecasts, then applies Moreira-Muir vol-scaling and vol-timing
strategies. Compares against Buy & Hold benchmark.

Timeline: Train on 2020-2021 (~500 days), forecast 2022-2025 (~750 days).
Models: EWMA (fast, parameter-free), HAR-RV (OLS), GARCH (MLE).
Investment: $100 per stock.
"""

import numpy as np
import pandas as pd
import sys

from volcaster.config import TICKERS
from volcaster.tools.data_tools import compute_log_returns, fetch_daily_ohlcv
from volcaster.tools.vol_tools import garman_klass_variance
from volcaster.tools.forecast_engine import rolling_forecast
from volcaster.tools.eval_tools import compute_losses
from volcaster.tools.strategy_backtest import (
    buy_and_hold,
    vol_scaled_strategy,
    vol_timed_strategy,
)


def run_ticker_backtest(ticker: str, model_ids: list[str]):
    """Run complete backtest for one ticker."""
    # Fetch data
    df = fetch_daily_ohlcv(ticker, "2020-01-01", "2025-12-31")
    adj_close = df.get("Adj Close", df["Close"])
    returns = compute_log_returns(adj_close).dropna()
    gk = garman_klass_variance(
        df["Open"], df["High"], df["Low"], df["Close"]
    ).dropna()

    # Align
    common = returns.index.intersection(gk.index)
    returns = returns.loc[common]
    gk = gk.loc[common]
    r_arr = returns.values
    gk_arr = gk.values

    results = []

    # Run rolling forecasts for each model
    for mid in model_ids:
        try:
            rf = rolling_forecast(
                r_arr, gk_arr, mid,
                train_window=500,
                step_size=1,  # daily forecasts for strategy
            )

            if len(rf.forecasts) < 100:
                continue

            # Buy & Hold (same period as forecasts)
            bh = buy_and_hold(r_arr, rf.forecast_dates_idx, ticker)

            # Vol-Scaled (Moreira-Muir 2017)
            vs = vol_scaled_strategy(
                r_arr, rf.forecasts, rf.forecast_dates_idx,
                ticker, mid, target_vol=0.15,
            )

            # Vol-Timed
            vt = vol_timed_strategy(
                r_arr, rf.forecasts, rf.forecast_dates_idx,
                ticker, mid,
            )

            # QLIKE of the model (forecast quality)
            losses = compute_losses(rf.realized, rf.forecasts)

            results.append({
                "ticker": ticker,
                "model": mid,
                "qlike": losses["qlike"],
                "bh_final": bh.final_value,
                "bh_return": bh.total_return_pct,
                "bh_sharpe": bh.sharpe_ratio,
                "bh_maxdd": bh.max_drawdown_pct,
                "vs_final": vs.final_value,
                "vs_return": vs.total_return_pct,
                "vs_sharpe": vs.sharpe_ratio,
                "vs_maxdd": vs.max_drawdown_pct,
                "vs_vol": vs.annualized_vol_pct,
                "vt_final": vt.final_value,
                "vt_return": vt.total_return_pct,
                "vt_sharpe": vt.sharpe_ratio,
                "vt_maxdd": vt.max_drawdown_pct,
                "n_days": bh.n_trading_days,
                "convergence": rf.convergence_rate,
            })
        except Exception as e:
            print(f"  {ticker}/{mid}: FAILED — {e}")

    return results


def main():
    tickers = list(TICKERS.keys())
    # Use 3 models: EWMA (baseline), HAR-RV (OLS), GARCH (MLE benchmark)
    model_ids = ["ewma", "har_rv", "garch"]

    all_results = []
    for ticker in tickers:
        print(f"Processing {ticker}...", flush=True)
        results = run_ticker_backtest(ticker, model_ids)
        all_results.extend(results)
        # Print quick summary for this ticker
        for r in results:
            if r["model"] == "ewma":  # Just show BH once
                print(f"  Buy&Hold: ${r['bh_final']:.2f} ({r['bh_return']:+.1f}%)")
            print(f"  {r['model']:>8s} Vol-Scaled: ${r['vs_final']:.2f} ({r['vs_return']:+.1f}%) Sharpe={r['vs_sharpe']:.2f}")

    # Build summary table
    df = pd.DataFrame(all_results)

    print("\n" + "=" * 100)
    print("VOLATILITY STRATEGY BACKTEST — $100 per stock, OOS period ~2022-2025")
    print("=" * 100)

    # Strategy comparison by model (best model per ticker)
    print("\n─── BUY & HOLD vs VOL-SCALED vs VOL-TIMED (per ticker, best model) ───\n")
    header = f"{'Ticker':<8} │ {'BH Final':>10} {'BH Sharpe':>10} │ {'VS Final':>10} {'VS Sharpe':>10} {'VS MaxDD':>9} │ {'VT Final':>10} {'VT Sharpe':>10} │ {'Model':>8} {'QLIKE':>8}"
    print(header)
    print("─" * len(header))

    portfolio_bh = 0
    portfolio_vs = 0
    portfolio_vt = 0

    for ticker in tickers:
        ticker_df = df[df["ticker"] == ticker]
        if ticker_df.empty:
            continue

        # Best model by QLIKE for this ticker
        best = ticker_df.loc[ticker_df["qlike"].idxmin()]

        portfolio_bh += best["bh_final"]
        portfolio_vs += best["vs_final"]
        portfolio_vt += best["vt_final"]

        print(
            f"{ticker:<8} │ "
            f"${best['bh_final']:>8.2f} {best['bh_sharpe']:>9.2f} │ "
            f"${best['vs_final']:>8.2f} {best['vs_sharpe']:>9.2f} {best['vs_maxdd']:>8.1f}% │ "
            f"${best['vt_final']:>8.2f} {best['vt_sharpe']:>9.2f} │ "
            f"{best['model']:>8s} {best['qlike']:>8.4f}"
        )

    n_tickers = len(tickers)
    print("─" * len(header))
    print(
        f"{'TOTAL':>8} │ "
        f"${portfolio_bh:>8.2f} {'':>9} │ "
        f"${portfolio_vs:>8.2f} {'':>9} {'':>9} │ "
        f"${portfolio_vt:>8.2f} {'':>9} │ "
        f"{'':>8} {'':>8}"
    )
    print(
        f"{'PER $100':>8} │ "
        f"${portfolio_bh/n_tickers:>8.2f} {'':>9} │ "
        f"${portfolio_vs/n_tickers:>8.2f} {'':>9} {'':>9} │ "
        f"${portfolio_vt/n_tickers:>8.2f} {'':>9} │"
    )

    # Model comparison across all tickers
    print("\n─── MODEL COMPARISON (avg across tickers) ───\n")
    for mid in model_ids:
        mdf = df[df["model"] == mid]
        if mdf.empty:
            continue
        print(
            f"  {mid:>8s}: "
            f"VS Sharpe={mdf['vs_sharpe'].mean():+.3f}  "
            f"VT Sharpe={mdf['vt_sharpe'].mean():+.3f}  "
            f"BH Sharpe={mdf['bh_sharpe'].mean():+.3f}  "
            f"QLIKE={mdf['qlike'].mean():.4f}  "
            f"Conv={mdf['convergence'].mean():.0%}"
        )

    # Sharpe improvement
    print("\n─── SHARPE RATIO IMPROVEMENT (Vol-Scaled vs Buy&Hold) ───\n")
    for ticker in tickers:
        ticker_df = df[df["ticker"] == ticker]
        if ticker_df.empty:
            continue
        best = ticker_df.loc[ticker_df["qlike"].idxmin()]
        improvement = best["vs_sharpe"] - best["bh_sharpe"]
        direction = "▲" if improvement > 0 else "▼"
        print(f"  {ticker:<6s}: BH Sharpe={best['bh_sharpe']:+.3f} → VS Sharpe={best['vs_sharpe']:+.3f}  ({direction} {abs(improvement):.3f})")

    # Win/Loss summary
    print("\n─── $100 PORTFOLIO SUMMARY ───\n")
    print(f"  Initial portfolio (10 × $100):  ${n_tickers * 100:,.0f}")
    print(f"  Buy & Hold final:               ${portfolio_bh:,.2f}  ({(portfolio_bh/n_tickers/100-1)*100:+.1f}% avg)")
    print(f"  Vol-Scaled final:               ${portfolio_vs:,.2f}  ({(portfolio_vs/n_tickers/100-1)*100:+.1f}% avg)")
    print(f"  Vol-Timed final:                ${portfolio_vt:,.2f}  ({(portfolio_vt/n_tickers/100-1)*100:+.1f}% avg)")

    # Winners and losers
    print("\n─── WINNERS & LOSERS (Vol-Scaled) ───\n")
    best_rows = []
    for ticker in tickers:
        ticker_df = df[df["ticker"] == ticker]
        if ticker_df.empty:
            continue
        best = ticker_df.loc[ticker_df["qlike"].idxmin()]
        best_rows.append(best)

    best_df = pd.DataFrame(best_rows)
    best_df["vs_gain"] = best_df["vs_final"] - 100
    best_df = best_df.sort_values("vs_gain", ascending=False)

    for _, row in best_df.iterrows():
        gain = row["vs_gain"]
        emoji = "✓" if gain > 0 else "✗"
        print(f"  {emoji} {row['ticker']:<6s}: ${100:>6.0f} → ${row['vs_final']:>8.2f}  ({gain:+.2f})")


if __name__ == "__main__":
    main()
