"""Forecast Framing Agent — converts user request into precise forecasting problem.

Derived from: PG2003 (context dependence), ABCD2006 (forecasting framework).

If this step is wrong, every later step is wrong. Conservative defaults:
  - QLIKE metric (PATTON2011: robust to noisy proxy)
  - Garman-Klass target for 1d horizon (uses OHLC, more efficient)
  - Close-to-close for multi-day horizons (aggregates cleanly)
"""

from datetime import date, timedelta

from volcaster.config import TICKERS, DEFAULT_LOOKBACK_YEARS
from volcaster.contracts import (
    EvalMetric,
    ForecastRequest,
    Horizon,
    TargetType,
)


class ForecastFramingAgent:
    """Converts user intent into a precise ForecastRequest."""

    def frame(
        self,
        ticker: str,
        horizon: Horizon = Horizon.D1,
        target_type: TargetType | None = None,
        eval_metric: EvalMetric | None = None,
        lookback_years: int = DEFAULT_LOOKBACK_YEARS,
    ) -> ForecastRequest:
        # Validate ticker
        if ticker not in TICKERS:
            raise ValueError(
                f"Unknown ticker '{ticker}'. Available: {list(TICKERS.keys())}"
            )

        # Auto-select target type based on horizon (PG2003: setup matters)
        if target_type is None:
            if horizon == Horizon.D1:
                target_type = TargetType.GARMAN_KLASS  # Best for daily, uses OHLC
            else:
                target_type = TargetType.CLOSE_TO_CLOSE  # Aggregates cleanly

        # Default to QLIKE (PATTON2011: robust to imperfect proxy)
        if eval_metric is None:
            eval_metric = EvalMetric.QLIKE

        # Compute date range
        end_date = date.today().isoformat()
        start_date = (date.today() - timedelta(days=lookback_years * 365)).isoformat()

        return ForecastRequest(
            ticker=ticker,
            horizon=horizon,
            target_type=target_type,
            eval_metric=eval_metric,
            start_date=start_date,
            end_date=end_date,
            lookback_years=lookback_years,
        )
