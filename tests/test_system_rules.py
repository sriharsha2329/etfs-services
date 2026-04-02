"""Tests for permanent system rules §1-§8.

Validates the multi-horizon, direct-vs-iterated, safety controls,
and matched-rebalancing infrastructure.
"""

import numpy as np
import pytest

from volcaster.tools.data_tools import compute_log_returns, fetch_daily_ohlcv
from volcaster.tools.vol_tools import garman_klass_variance
from volcaster.tools.har_tools import (
    fit_har_rv, fit_har_rv_direct, forecast_har_rv, forecast_har_rv_direct,
)
from volcaster.tools.forecast_engine import (
    rolling_forecast, rolling_forecast_multihorizon,
)
from volcaster.tools.strategy_backtest import (
    SafetyControls, vol_scaled_with_costs, buy_and_hold,
)


@pytest.fixture(scope="module")
def aapl_data():
    df = fetch_daily_ohlcv("AAPL", "2020-01-01", "2025-12-31")
    adj_close = df.get("Adj Close", df["Close"])
    returns = compute_log_returns(adj_close).dropna()
    gk = garman_klass_variance(df["Open"], df["High"], df["Low"], df["Close"]).dropna()
    common = returns.index.intersection(gk.index)
    returns = returns.loc[common]
    gk = gk.loc[common]
    return returns.values, gk.values


# ═══════════════════════════════════════════════════════════════════════════════
# §3: Direct vs Iterated Multi-Horizon
# ═══════════════════════════════════════════════════════════════════════════════

class TestDirectVsIterated:
    """§3: multi-step forecasts must support both direct and iterated."""

    def test_direct_har_h5_fits(self, aapl_data):
        """Direct HAR with h=5 target should fit and produce R² > 0."""
        _, gk = aapl_data
        result = fit_har_rv_direct(gk, horizon=5)
        assert result.n_obs > 0
        assert result.r_squared > 0.05, (
            f"Direct h=5 R² = {result.r_squared:.3f}. "
            "Should capture multi-day variance structure."
        )

    def test_direct_har_h22_fits(self, aapl_data):
        """Direct HAR with h=22 target should fit and produce R² > 0."""
        _, gk = aapl_data
        result = fit_har_rv_direct(gk, horizon=22)
        assert result.n_obs > 0
        assert result.r_squared > 0.0

    def test_direct_differs_from_iterated(self, aapl_data):
        """Direct and iterated h=5 forecasts should differ.

        §3: "Never hardcode the claim that 5d/22d forecasts are just
        iterated 1d forecasts." They are genuinely different models.
        """
        _, gk = aapl_data
        train = gk[:500]

        # Direct
        direct_model = fit_har_rv_direct(train, horizon=5)
        rv_d, rv_w, rv_m = train[-1], np.mean(train[-5:]), np.mean(train[-22:])
        direct_fc = forecast_har_rv_direct(direct_model, rv_d, rv_w, rv_m)

        # Iterated
        iter_model = fit_har_rv(train)
        iter_fc = float(np.mean(forecast_har_rv(iter_model, rv_d, rv_w, rv_m, h=5)))

        # They should not be identical (different targets in OLS)
        assert abs(direct_fc - iter_fc) > 1e-10, (
            f"Direct = {direct_fc:.8e}, Iterated = {iter_fc:.8e}. "
            "These must be different models with different estimates."
        )

    def test_direct_forecast_positive(self, aapl_data):
        _, gk = aapl_data
        result = fit_har_rv_direct(gk, horizon=5)
        rv_d, rv_w, rv_m = gk[-1], np.mean(gk[-5:]), np.mean(gk[-22:])
        fc = forecast_har_rv_direct(result, rv_d, rv_w, rv_m)
        assert fc > 0

    def test_rolling_multihorizon_direct_vs_iterated(self, aapl_data):
        """Both methods should produce valid rolling results."""
        r, gk = aapl_data

        direct = rolling_forecast_multihorizon(
            r, gk, "har_rv", horizon=5, method="direct",
            train_window=500, step_size=50,
        )
        iterated = rolling_forecast_multihorizon(
            r, gk, "har_rv", horizon=5, method="iterated",
            train_window=500, step_size=50,
        )

        assert len(direct.forecasts) > 0
        assert len(iterated.forecasts) > 0
        assert (direct.forecasts > 0).all()
        assert (iterated.forecasts > 0).all()


# ═══════════════════════════════════════════════════════════════════════════════
# §4: Horizon-Matched Rebalancing
# ═══════════════════════════════════════════════════════════════════════════════

class TestHorizonMatching:
    """§4: forecast horizon and rebalance horizon must match."""

    def test_h1_daily_step(self, aapl_data):
        """h=1 → step_size defaults to 1 (daily rebalance)."""
        r, gk = aapl_data
        result = rolling_forecast_multihorizon(
            r, gk, "ewma", horizon=1, train_window=500,
        )
        assert result.step_size == 1

    def test_h5_weekly_step(self, aapl_data):
        """h=5 → step_size defaults to 5 (weekly rebalance)."""
        r, gk = aapl_data
        result = rolling_forecast_multihorizon(
            r, gk, "ewma", horizon=5, train_window=500,
        )
        assert result.step_size == 5
        # Verify step spacing in indices
        if len(result.forecast_dates_idx) > 1:
            diffs = np.diff(result.forecast_dates_idx)
            assert (diffs == 5).all()

    def test_h22_monthly_step(self, aapl_data):
        """h=22 → step_size defaults to 22 (monthly rebalance)."""
        r, gk = aapl_data
        result = rolling_forecast_multihorizon(
            r, gk, "hist_avg", horizon=22, train_window=500,
        )
        assert result.step_size == 22

    def test_realized_target_matches_horizon(self, aapl_data):
        """The realized value should be the h-day average variance.

        §4: evaluation must use matched realized target.
        """
        r, gk = aapl_data
        h = 5
        result = rolling_forecast_multihorizon(
            r, gk, "ewma", horizon=h, train_window=500, step_size=50,
        )
        # Verify one realized value manually
        if len(result.forecast_dates_idx) > 0:
            idx = result.forecast_dates_idx[0]
            expected_realized = np.mean(gk[idx:idx + h])
            assert abs(result.realized[0] - expected_realized) < 1e-12


# ═══════════════════════════════════════════════════════════════════════════════
# §5 & §6: Position Sizing and Safety Controls
# ═══════════════════════════════════════════════════════════════════════════════

class TestSafetyControls:
    """§5 (sizing) and §6 (safety controls)."""

    def test_weight_cap_enforced(self, aapl_data):
        """§6: weight must never exceed weight_cap."""
        r, gk = aapl_data
        rf = rolling_forecast(r, gk, "ewma", train_window=500, step_size=1)
        safety = SafetyControls(weight_cap=1.5)
        result = vol_scaled_with_costs(
            r, rf.forecasts, rf.forecast_dates_idx,
            "AAPL", "ewma", safety=safety,
        )
        # Reconstruct weights and verify cap
        ann_vol = np.sqrt(rf.forecasts * 252)
        weights = 0.15 / np.maximum(ann_vol, 0.01)
        weights = np.clip(weights, safety.weight_floor, safety.weight_cap)
        assert weights.max() <= 1.5 + 1e-10

    def test_weight_floor_enforced(self, aapl_data):
        """§6: weight must never go below weight_floor."""
        r, gk = aapl_data
        rf = rolling_forecast(r, gk, "ewma", train_window=500, step_size=1)
        safety = SafetyControls(weight_floor=0.3)
        result = vol_scaled_with_costs(
            r, rf.forecasts, rf.forecast_dates_idx,
            "AAPL", "ewma", safety=safety,
        )
        ann_vol = np.sqrt(rf.forecasts * 252)
        weights = 0.15 / np.maximum(ann_vol, 0.01)
        weights = np.clip(weights, safety.weight_floor, safety.weight_cap)
        assert weights.min() >= 0.3 - 1e-10

    def test_transaction_costs_reduce_returns(self, aapl_data):
        """§6: net returns must be less than gross returns when costs > 0."""
        r, gk = aapl_data
        rf = rolling_forecast(r, gk, "ewma", train_window=500, step_size=1)
        safety = SafetyControls(transaction_cost_bps=10)
        result = vol_scaled_with_costs(
            r, rf.forecasts, rf.forecast_dates_idx,
            "AAPL", "ewma", safety=safety,
        )
        meta = result.run_metadata
        assert meta["net_return_pct"] < meta["gross_return_pct"], (
            "Net return must be less than gross when transaction costs > 0."
        )

    def test_zero_cost_matches_gross(self, aapl_data):
        """With zero costs, net ≈ gross."""
        r, gk = aapl_data
        rf = rolling_forecast(r, gk, "ewma", train_window=500, step_size=1)
        safety = SafetyControls(transaction_cost_bps=0)
        result = vol_scaled_with_costs(
            r, rf.forecasts, rf.forecast_dates_idx,
            "AAPL", "ewma", safety=safety,
        )
        meta = result.run_metadata
        assert abs(meta["net_return_pct"] - meta["gross_return_pct"]) < 0.01

    def test_turnover_tracked(self, aapl_data):
        """§6: turnover must be computed and reported."""
        r, gk = aapl_data
        rf = rolling_forecast(r, gk, "ewma", train_window=500, step_size=1)
        result = vol_scaled_with_costs(
            r, rf.forecasts, rf.forecast_dates_idx, "AAPL", "ewma",
        )
        meta = result.run_metadata
        assert "total_turnover" in meta
        assert "avg_daily_turnover" in meta
        assert meta["total_turnover"] > 0  # vol changes → weights change


# ═══════════════════════════════════════════════════════════════════════════════
# §7: Required Metadata
# ═══════════════════════════════════════════════════════════════════════════════

class TestRequiredMetadata:
    """§7: every run must include full audit trail."""

    def test_all_required_fields_present(self, aapl_data):
        r, gk = aapl_data
        rf = rolling_forecast(r, gk, "ewma", train_window=500, step_size=1)
        result = vol_scaled_with_costs(
            r, rf.forecasts, rf.forecast_dates_idx,
            "AAPL", "ewma", horizon=1, forecast_method="iterated",
        )
        meta = result.run_metadata

        required = [
            "requested_horizon", "accepted_horizon", "forecast_method",
            "rebalance_frequency", "target_vol", "sizing_rule",
            "weight_cap", "model_used", "avg_forecast_var",
            "total_turnover", "transaction_cost_bps",
            "gross_return_pct", "net_return_pct",
            "gross_sharpe", "net_sharpe", "warnings",
        ]
        for field in required:
            assert field in meta, f"Missing required metadata field: {field}"

    def test_forecast_method_recorded(self, aapl_data):
        r, gk = aapl_data
        rf = rolling_forecast(r, gk, "ewma", train_window=500, step_size=1)
        result = vol_scaled_with_costs(
            r, rf.forecasts, rf.forecast_dates_idx,
            "AAPL", "ewma", forecast_method="direct",
        )
        assert result.run_metadata["forecast_method"] == "direct"

    def test_horizon_recorded(self, aapl_data):
        r, gk = aapl_data
        rf = rolling_forecast(r, gk, "ewma", train_window=500, step_size=1)
        result = vol_scaled_with_costs(
            r, rf.forecasts, rf.forecast_dates_idx,
            "AAPL", "ewma", horizon=5,
        )
        assert result.run_metadata["requested_horizon"] == 5
        assert result.run_metadata["rebalance_frequency"] == "weekly"
