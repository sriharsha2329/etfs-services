"""Volatility-based strategy backtesting.

Derived from:
  Moreira & Muir (2017): "Volatility-Managed Portfolios"
    Scale equity exposure inversely to forecasted volatility:
      w_t = σ_target / σ̂_t
    When predicted vol is high → reduce exposure (protect capital).
    When predicted vol is low → increase exposure (capture returns).
    This consistently improves Sharpe ratios across asset classes.

  Fleming, Kirby & Ostdiek (2001, 2003): Volatility timing adds
    economic value. The key insight: volatility is more predictable
    than returns, so even modest vol forecasting ability translates
    to meaningful portfolio improvement.

Strategies implemented:
  1. Buy & Hold: benchmark, $100 invested, no rebalancing
  2. Vol-Scaled (Moreira-Muir): w_t = σ_target / σ̂_t, capped at [0.5, 2.0]
  3. Vol-Timed: full position when σ̂_t < median(σ̂), half position when above
  4. Best-Model Vol-Scaled: uses the champion model from our evaluation
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field


@dataclass
class StrategyResult:
    """Backtest result for a single strategy on a single ticker.

    Per system rule §7: required outputs for every run.
    """
    ticker: str
    strategy: str
    model_id: str
    initial_investment: float
    final_value: float
    total_return_pct: float
    annualized_return_pct: float
    annualized_vol_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    n_trading_days: int
    daily_returns: np.ndarray
    equity_curve: np.ndarray
    # §7 metadata
    run_metadata: dict = field(default_factory=dict)


def compute_strategy_metrics(
    daily_returns: np.ndarray,
    initial_investment: float = 100.0,
    risk_free_rate: float = 0.04,  # ~4% current T-bill rate
) -> dict:
    """Compute standard performance metrics from daily returns."""
    n = len(daily_returns)
    if n == 0:
        return {}

    # Equity curve
    equity = initial_investment * np.cumprod(1.0 + daily_returns)

    final_value = equity[-1]
    total_return = (final_value / initial_investment - 1.0) * 100

    # Annualized metrics
    years = n / 252.0
    ann_return = ((final_value / initial_investment) ** (1.0 / years) - 1.0) * 100
    ann_vol = np.std(daily_returns) * np.sqrt(252) * 100

    # Sharpe ratio (annualized)
    excess_return = ann_return - risk_free_rate * 100
    sharpe = excess_return / ann_vol if ann_vol > 0 else 0.0

    # Max drawdown
    running_max = np.maximum.accumulate(equity)
    drawdowns = (equity - running_max) / running_max
    max_dd = abs(np.min(drawdowns)) * 100

    return {
        "final_value": final_value,
        "total_return_pct": total_return,
        "annualized_return_pct": ann_return,
        "annualized_vol_pct": ann_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": max_dd,
        "equity_curve": equity,
    }


def buy_and_hold(
    returns: np.ndarray,
    forecast_indices: np.ndarray,
    ticker: str,
    initial: float = 100.0,
) -> StrategyResult:
    """Buy & Hold benchmark — hold $initial throughout the forecast period."""
    # Use returns at forecast dates only (to align with strategy period)
    strat_returns = returns[forecast_indices]
    metrics = compute_strategy_metrics(strat_returns, initial)

    return StrategyResult(
        ticker=ticker,
        strategy="Buy & Hold",
        model_id="none",
        initial_investment=initial,
        final_value=metrics["final_value"],
        total_return_pct=metrics["total_return_pct"],
        annualized_return_pct=metrics["annualized_return_pct"],
        annualized_vol_pct=metrics["annualized_vol_pct"],
        sharpe_ratio=metrics["sharpe_ratio"],
        max_drawdown_pct=metrics["max_drawdown_pct"],
        n_trading_days=len(strat_returns),
        daily_returns=strat_returns,
        equity_curve=metrics["equity_curve"],
    )


def vol_scaled_strategy(
    returns: np.ndarray,
    vol_forecasts: np.ndarray,
    forecast_indices: np.ndarray,
    ticker: str,
    model_id: str,
    target_vol: float = 0.15,
    weight_floor: float = 0.25,
    weight_cap: float = 2.0,
    initial: float = 100.0,
) -> StrategyResult:
    """Moreira & Muir (2017) volatility-scaled strategy.

    w_t = σ_target / σ̂_t, capped at [weight_floor, weight_cap]

    When forecasted vol is high → reduce position to target risk.
    When forecasted vol is low → lever up to target risk.
    The cap prevents extreme leverage.
    """
    # Annualized vol forecast
    ann_vol_forecast = np.sqrt(vol_forecasts * 252)

    # Position weights
    weights = target_vol / np.maximum(ann_vol_forecast, 0.01)
    weights = np.clip(weights, weight_floor, weight_cap)

    # Strategy returns = weight * asset return
    asset_returns = returns[forecast_indices]
    strat_returns = weights * asset_returns

    metrics = compute_strategy_metrics(strat_returns, initial)

    return StrategyResult(
        ticker=ticker,
        strategy=f"Vol-Scaled ({model_id})",
        model_id=model_id,
        initial_investment=initial,
        final_value=metrics["final_value"],
        total_return_pct=metrics["total_return_pct"],
        annualized_return_pct=metrics["annualized_return_pct"],
        annualized_vol_pct=metrics["annualized_vol_pct"],
        sharpe_ratio=metrics["sharpe_ratio"],
        max_drawdown_pct=metrics["max_drawdown_pct"],
        n_trading_days=len(strat_returns),
        daily_returns=strat_returns,
        equity_curve=metrics["equity_curve"],
    )


def vol_timed_strategy(
    returns: np.ndarray,
    vol_forecasts: np.ndarray,
    forecast_indices: np.ndarray,
    ticker: str,
    model_id: str,
    initial: float = 100.0,
) -> StrategyResult:
    """Volatility-timing strategy — reduce exposure in high-vol regimes.

    Fleming, Kirby & Ostdiek (2001):
    - Full position (100%) when predicted vol < rolling median
    - Half position (50%) when predicted vol > rolling median
    - Cash earns risk-free rate (approximated as 0 for simplicity)

    This is simpler than Moreira-Muir but captures the main insight:
    being out of the market during high-vol periods improves risk-adjusted returns.
    """
    ann_vol_forecast = np.sqrt(vol_forecasts * 252)

    # Rolling median of vol forecasts (50-day lookback)
    median_vol = pd.Series(ann_vol_forecast).rolling(50, min_periods=10).median().values

    # Weights: 1.0 when vol below median, 0.5 when above
    weights = np.where(ann_vol_forecast <= median_vol, 1.0, 0.5)
    # Handle NaN in early period
    weights = np.where(np.isnan(weights), 0.75, weights)

    asset_returns = returns[forecast_indices]
    strat_returns = weights * asset_returns

    metrics = compute_strategy_metrics(strat_returns, initial)

    return StrategyResult(
        ticker=ticker,
        strategy=f"Vol-Timed ({model_id})",
        model_id=model_id,
        initial_investment=initial,
        final_value=metrics["final_value"],
        total_return_pct=metrics["total_return_pct"],
        annualized_return_pct=metrics["annualized_return_pct"],
        annualized_vol_pct=metrics["annualized_vol_pct"],
        sharpe_ratio=metrics["sharpe_ratio"],
        max_drawdown_pct=metrics["max_drawdown_pct"],
        n_trading_days=len(strat_returns),
        daily_returns=strat_returns,
        equity_curve=metrics["equity_curve"],
    )


# ═══════════════════════════════════════════════════════════════════════════════
# System-Rule-Compliant Strategy Runner — §5, §6, §7
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SafetyControls:
    """System rule §6: mandatory safety controls.

    These prevent absurd position sizes from low vol forecasts,
    and enforce realistic transaction costs.
    """
    weight_floor: float = 0.25       # minimum position (25%)
    weight_cap: float = 2.0          # maximum position (200%)
    max_leverage: float = 2.0        # hard cap on leverage
    min_cash_buffer: float = 0.0     # minimum cash allocation
    turnover_penalty_bps: float = 0  # cost in basis points per unit turnover
    transaction_cost_bps: float = 5  # one-way transaction cost (5 bps default)
    stale_data_max_gap: int = 5      # max consecutive missing days before warning
    missing_data_fallback: str = "last_valid"  # "last_valid" or "hist_avg"


def vol_scaled_with_costs(
    returns: np.ndarray,
    vol_forecasts: np.ndarray,
    forecast_indices: np.ndarray,
    ticker: str,
    model_id: str,
    horizon: int = 1,
    forecast_method: str = "iterated",
    target_vol: float = 0.15,
    safety: SafetyControls | None = None,
    initial: float = 100.0,
) -> StrategyResult:
    """Vol-scaled strategy with full safety controls and cost accounting.

    System rules §5 (sizing), §6 (safety), §7 (metadata).

    Sizing: w_t = target_vol / annualized_vol_forecast_t  (§5)
    Safety: clip to [weight_floor, weight_cap], enforce max_leverage  (§6)
    Costs: deduct transaction costs proportional to turnover  (§6)
    Metadata: full run audit trail  (§7)
    """
    if safety is None:
        safety = SafetyControls()

    # §5: position sizing
    annualization_factor = 252 / horizon  # §5: correct for forecast horizon
    ann_vol_forecast = np.sqrt(vol_forecasts * annualization_factor)
    weights = target_vol / np.maximum(ann_vol_forecast, 0.01)

    # §6: safety controls
    weights = np.clip(weights, safety.weight_floor, safety.weight_cap)
    weights = np.minimum(weights, safety.max_leverage)

    # Turnover computation
    weight_changes = np.abs(np.diff(weights, prepend=weights[0]))
    total_turnover = float(np.sum(weight_changes))
    avg_daily_turnover = float(np.mean(weight_changes))

    # Transaction costs: cost per trade = |Δw| × cost_bps / 10000
    cost_per_period = weight_changes * safety.transaction_cost_bps / 10_000

    # Strategy returns (gross)
    asset_returns = returns[forecast_indices]
    gross_returns = weights * asset_returns

    # Net returns after costs
    net_returns = gross_returns - cost_per_period

    # Stale data check (§6)
    warnings = []
    if len(forecast_indices) > 1:
        gaps = np.diff(forecast_indices)
        max_gap = int(np.max(gaps))
        if max_gap > safety.stale_data_max_gap:
            warnings.append(
                f"stale_data: max gap between forecasts = {max_gap} days "
                f"(threshold: {safety.stale_data_max_gap})"
            )

    # Metrics
    gross_metrics = compute_strategy_metrics(gross_returns, initial)
    net_metrics = compute_strategy_metrics(net_returns, initial)

    # §7: required metadata
    metadata = {
        "requested_horizon": horizon,
        "accepted_horizon": horizon,
        "forecast_method": forecast_method,
        "rebalance_frequency": {1: "daily", 5: "weekly", 22: "monthly"}.get(horizon, f"{horizon}d"),
        "target_vol": target_vol,
        "sizing_rule": "weight_t = target_vol / annualized_vol_forecast_t",
        "weight_cap": safety.weight_cap,
        "weight_floor": safety.weight_floor,
        "max_leverage": safety.max_leverage,
        "model_used": model_id,
        "avg_forecast_var": float(np.mean(vol_forecasts)),
        "avg_weight": float(np.mean(weights)),
        "total_turnover": total_turnover,
        "avg_daily_turnover": avg_daily_turnover,
        "transaction_cost_bps": safety.transaction_cost_bps,
        "total_cost_drag_pct": float(np.sum(cost_per_period) * 100),
        "gross_return_pct": gross_metrics["total_return_pct"],
        "net_return_pct": net_metrics["total_return_pct"],
        "gross_sharpe": gross_metrics["sharpe_ratio"],
        "net_sharpe": net_metrics["sharpe_ratio"],
        "warnings": warnings,
    }

    return StrategyResult(
        ticker=ticker,
        strategy=f"Vol-Scaled-Net ({model_id})",
        model_id=model_id,
        initial_investment=initial,
        final_value=net_metrics["final_value"],
        total_return_pct=net_metrics["total_return_pct"],
        annualized_return_pct=net_metrics["annualized_return_pct"],
        annualized_vol_pct=net_metrics["annualized_vol_pct"],
        sharpe_ratio=net_metrics["sharpe_ratio"],
        max_drawdown_pct=net_metrics["max_drawdown_pct"],
        n_trading_days=len(net_returns),
        daily_returns=net_returns,
        equity_curve=net_metrics["equity_curve"],
        run_metadata=metadata,
    )
