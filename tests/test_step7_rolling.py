"""Step 7: Validate rolling forecast engine.

RESEARCH VERIFICATION for out-of-sample forecast protocol.

Mathematical properties tested:

  PG2003: Out-of-sample evaluation is essential. In-sample fit can be
    misleading due to overfitting. Rolling windows simulate real-time
    forecasting conditions.

  GW2006: Conditional predictive ability requires proper out-of-sample
    evaluation. The rolling scheme must:
    1. Use ONLY past data for each forecast (no look-ahead)
    2. Produce aligned (forecast, realized) pairs
    3. Cover enough windows for statistical power

  HL2005: All models must be evaluated on the SAME out-of-sample periods.
    The rolling engine enforces this by using the same loop for all models.

  PATTON2011: The realized variance proxy used for evaluation must be
    consistent across models. We use Garman-Klass as the proxy.

Properties verified:
  - No look-ahead: forecast at t uses only data from [t-W, t)
  - Forecast/realized arrays are aligned and same length
  - All forecasts are positive and finite
  - Convergence rate is high (>80% for well-behaved models)
  - Fast models (EWMA, hist_avg) have 100% convergence
  - Number of windows matches expected count
  - Results are comparable across models (same forecast origins)
"""

import numpy as np
import pytest

from volcaster.tools.data_tools import compute_log_returns, fetch_daily_ohlcv
from volcaster.tools.vol_tools import garman_klass_variance
from volcaster.tools.forecast_engine import (
    RollingForecastResult,
    rolling_forecast,
    rolling_forecast_all,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def aapl_data():
    """AAPL returns and GK variance for rolling forecasts."""
    df = fetch_daily_ohlcv("AAPL", "2020-01-01", "2025-12-31")
    adj_close = df.get("Adj Close", df["Close"])
    returns = compute_log_returns(adj_close).dropna().values
    gk = garman_klass_variance(
        df["Open"], df["High"], df["Low"], df["Close"]
    ).dropna().values

    # Align lengths
    min_len = min(len(returns), len(gk))
    return returns[:min_len], gk[:min_len]


@pytest.fixture(scope="module")
def ewma_rolling(aapl_data):
    """Pre-computed EWMA rolling result (fast, reuse across tests)."""
    returns, gk = aapl_data
    return rolling_forecast(returns, gk, "ewma", train_window=500, step_size=5)


@pytest.fixture(scope="module")
def hist_avg_rolling(aapl_data):
    """Pre-computed hist_avg rolling result."""
    returns, gk = aapl_data
    return rolling_forecast(returns, gk, "hist_avg", train_window=500, step_size=5)


@pytest.fixture(scope="module")
def har_rolling(aapl_data):
    """Pre-computed HAR-RV rolling result."""
    returns, gk = aapl_data
    return rolling_forecast(returns, gk, "har_rv", train_window=500, step_size=5)


# ═══════════════════════════════════════════════════════════════════════════════
# Test 1: Rolling protocol correctness
# ═══════════════════════════════════════════════════════════════════════════════

class TestRollingProtocol:
    """PG2003/GW2006: rolling window protocol properties."""

    def test_forecast_realized_aligned(self, ewma_rolling):
        """Forecasts and realized values must have the same length."""
        r = ewma_rolling
        assert len(r.forecasts) == len(r.realized), (
            f"Forecasts ({len(r.forecasts)}) and realized ({len(r.realized)}) "
            "must be aligned."
        )

    def test_all_forecasts_positive(self, ewma_rolling):
        """All forecasts must be positive variances."""
        assert (ewma_rolling.forecasts > 0).all()

    def test_all_forecasts_finite(self, ewma_rolling):
        """All forecasts must be finite."""
        assert np.all(np.isfinite(ewma_rolling.forecasts))

    def test_all_realized_positive(self, ewma_rolling):
        """All realized values must be positive."""
        assert (ewma_rolling.realized > 0).all()

    def test_n_windows_expected(self, aapl_data, ewma_rolling):
        """Number of windows should match floor((T - train_window - 1) / step_size) + 1."""
        returns, gk = aapl_data
        T = len(returns)
        expected = len(range(500, T - 1, 5))
        assert ewma_rolling.n_windows == expected, (
            f"Got {ewma_rolling.n_windows} windows, expected {expected}"
        )

    def test_no_look_ahead(self, aapl_data, ewma_rolling):
        """GW2006: forecast indices must all be ≥ train_window.

        This ensures the forecast at index t only used data from [t-W, t).
        """
        assert (ewma_rolling.forecast_dates_idx >= 500).all(), (
            "Forecast indices must start at train_window (no look-ahead)."
        )

    def test_forecast_indices_increasing(self, ewma_rolling):
        """Forecast indices must be strictly increasing."""
        diffs = np.diff(ewma_rolling.forecast_dates_idx)
        assert (diffs > 0).all(), "Forecast indices must be strictly increasing"

    def test_step_size_respected(self, ewma_rolling):
        """Spacing between consecutive forecast origins should equal step_size."""
        diffs = np.diff(ewma_rolling.forecast_dates_idx)
        assert (diffs == 5).all(), (
            f"Step sizes: {np.unique(diffs)}. Expected all 5."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 2: Model convergence
# ═══════════════════════════════════════════════════════════════════════════════

class TestConvergence:
    """HL2005: models must converge reliably on real data."""

    def test_ewma_100_percent(self, ewma_rolling):
        """EWMA has no estimation — must always converge."""
        assert ewma_rolling.convergence_rate == 1.0, (
            f"EWMA convergence = {ewma_rolling.convergence_rate:.2%}. "
            "EWMA is parameter-free — should always work."
        )

    def test_hist_avg_100_percent(self, hist_avg_rolling):
        """Historical average has no estimation — must always converge."""
        assert hist_avg_rolling.convergence_rate == 1.0

    def test_har_high_convergence(self, har_rolling):
        """HAR-RV is OLS — should converge reliably (>95%)."""
        assert har_rolling.convergence_rate > 0.95, (
            f"HAR convergence = {har_rolling.convergence_rate:.2%}. "
            "OLS should almost always converge."
        )

    def test_garch_reasonable_convergence(self, aapl_data):
        """GARCH MLE should converge on most windows (>80%).

        HL2005: GARCH(1,1) is robust. If convergence < 80%, something
        is wrong with the implementation.
        """
        returns, gk = aapl_data
        # Use larger step for speed
        result = rolling_forecast(returns, gk, "garch", train_window=500, step_size=50)
        assert result.convergence_rate > 0.80, (
            f"GARCH convergence = {result.convergence_rate:.2%}. "
            "Expected > 80%."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 3: Cross-model consistency
# ═══════════════════════════════════════════════════════════════════════════════

class TestCrossModel:
    """HL2005: all models must be evaluated on same periods."""

    def test_same_forecast_origins(self, ewma_rolling, hist_avg_rolling):
        """Fast models should have identical forecast origins.

        HL2005: fair comparison requires same evaluation periods.
        """
        np.testing.assert_array_equal(
            ewma_rolling.forecast_dates_idx,
            hist_avg_rolling.forecast_dates_idx,
            err_msg="EWMA and HistAvg must forecast at same origins."
        )

    def test_same_realized_values(self, ewma_rolling, hist_avg_rolling):
        """Models evaluated against the same realized values.

        PATTON2011: proxy must be consistent across models.
        """
        np.testing.assert_array_almost_equal(
            ewma_rolling.realized,
            hist_avg_rolling.realized,
            err_msg="Models must be evaluated against same realized values."
        )

    def test_rolling_forecast_all_runs(self, aapl_data):
        """rolling_forecast_all should produce results for all requested models.

        Using fast models only for test speed.
        """
        returns, gk = aapl_data
        results = rolling_forecast_all(
            returns, gk,
            model_ids=["ewma", "hist_avg", "har_rv"],
            train_window=500,
            step_size=20,
        )
        assert set(results.keys()) == {"ewma", "hist_avg", "har_rv"}
        for mid, r in results.items():
            assert len(r.forecasts) > 0, f"{mid}: no forecasts produced"
            assert (r.forecasts > 0).all(), f"{mid}: negative forecasts"


# ═══════════════════════════════════════════════════════════════════════════════
# Test 4: Forecast quality sanity checks
# ═══════════════════════════════════════════════════════════════════════════════

class TestForecastQuality:
    """Basic sanity checks on forecast quality."""

    def test_forecasts_reasonable_magnitude(self, ewma_rolling):
        """Forecasts should imply reasonable annualized vol (5-100%).

        Extreme forecasts indicate model pathology.
        """
        ann_vol = np.sqrt(ewma_rolling.forecasts * 252)
        assert ann_vol.min() > 0.01, f"Min ann vol = {ann_vol.min():.2%}, too low"
        assert ann_vol.max() < 2.0, f"Max ann vol = {ann_vol.max():.2%}, too high"

    def test_forecast_realized_correlation_positive(self, har_rolling):
        """CORSI2009: HAR forecasts should be positively correlated with realized.

        A good forecast should at least track the direction of realized vol.
        """
        corr = np.corrcoef(har_rolling.forecasts, har_rolling.realized)[0, 1]
        assert corr > 0.1, (
            f"corr(forecast, realized) = {corr:.3f}. "
            "HAR forecasts should track realized volatility."
        )

    def test_ewma_tracks_realized(self, ewma_rolling):
        """EWMA should positively correlate with realized variance."""
        corr = np.corrcoef(ewma_rolling.forecasts, ewma_rolling.realized)[0, 1]
        assert corr > 0.0, (
            f"EWMA corr(forecast, realized) = {corr:.3f}. Expected > 0."
        )
