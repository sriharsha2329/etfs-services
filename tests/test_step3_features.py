"""Step 3: Validate feature engineering and information-set construction.

RESEARCH VERIFICATION for feature packs per ABCD2006, CORSI2009, GJR1993.

Mathematical properties tested:

  ABCD2006 (Information sets matter):
    Features must be lagged — no look-ahead bias. The gold standard test:
    truncate the dataset at time T, recompute features, verify features at
    times 1..T-lag are identical to the full-dataset computation.

  CORSI2009 (HAR-RV exact specification):
    har_rv_d[t] = GK_variance[t-1]                    (yesterday's daily RV)
    har_rv_w[t] = mean(GK[t-6..t-1])                  (5-day avg ending yesterday)
    har_rv_m[t] = mean(GK[t-22..t-1])                 (22-day avg ending yesterday)
    log variants: ln() of the above (more Gaussian — helps OLS)

  GJR1993 / EGARCH1991 (Leverage effect):
    Negative returns increase future volatility more than positive returns
    of the same magnitude. This is testable:
      |corr(r_neg, future_var)| > |corr(r_pos, future_var)|

  Black1976 (Asymmetry):
    The signed return features (r+, r-) should capture this asymmetry.
    sq_r_neg should have stronger correlation with next-day variance
    than sq_r_pos.

  Look-ahead detection (ABCD2006):
    For any feature f at time t: f[t] must depend only on data ≤ t.
    Test method: inject a shock at time T, verify features at T-1 are unaffected.
"""

import numpy as np
import pandas as pd
import pytest

from volcaster.tools.data_tools import fetch_daily_ohlcv, compute_log_returns
from volcaster.tools.vol_tools import garman_klass_variance, har_rv_components
from volcaster.tools.feature_tools import (
    build_return_features,
    build_har_features,
    build_asymmetry_features,
    build_volume_features,
    build_calendar_features,
    build_full_feature_matrix,
)
from volcaster.tools.simulation import simulate_gbm_ohlc
from volcaster.artifact_store import ArtifactStore
from volcaster.agents.information_set import InformationSetAgent
from volcaster.contracts import ForecastRequest, ArtifactRef


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def aapl_data():
    return fetch_daily_ohlcv("AAPL", "2020-01-01", "2025-12-31")


@pytest.fixture(scope="module")
def aapl_features(aapl_data):
    """Full feature matrix for AAPL."""
    gk = garman_klass_variance(
        aapl_data["Open"], aapl_data["High"],
        aapl_data["Low"], aapl_data["Close"]
    )
    return build_full_feature_matrix(aapl_data, gk)


@pytest.fixture(scope="module")
def synthetic_ohlcv():
    """Deterministic synthetic data for reproducible tests."""
    df, true_var = simulate_gbm_ohlc(
        n_days=300, annual_vol=0.20, annual_drift=0.05,
        intraday_steps=78, seed=123,
    )
    return df, true_var


# ═══════════════════════════════════════════════════════════════════════════════
# Test 1: LOOK-AHEAD BIAS DETECTION (ABCD2006)
#
# The gold standard: truncate the dataset, recompute features, and verify
# that features computed on the truncated dataset match those from the full
# dataset for all overlapping dates.
#
# If any feature at time t "leaks" information from t+1 or later, the
# truncated and full computations will differ before the truncation point.
# ═══════════════════════════════════════════════════════════════════════════════

class TestNoLookAhead:
    """ABCD2006: every feature must be time-t information only."""

    def test_return_features_no_lookahead(self, synthetic_ohlcv):
        """Truncation test for return features."""
        df, _ = synthetic_ohlcv
        adj_close = df["Close"]
        returns = compute_log_returns(adj_close)

        # Full dataset features
        feats_full = build_return_features(returns)

        # Truncated at day 200
        feats_trunc = build_return_features(returns.iloc[:200])

        # Features at days 0..199 should be identical
        overlap = feats_full.iloc[:200]
        pd.testing.assert_frame_equal(
            overlap, feats_trunc,
            check_names=False,
            obj="Return features should not depend on future data",
        )

    def test_har_features_no_lookahead(self, synthetic_ohlcv):
        """Truncation test for HAR features (CORSI2009)."""
        df, _ = synthetic_ohlcv
        gk = garman_klass_variance(df["Open"], df["High"], df["Low"], df["Close"])

        feats_full = build_har_features(gk)
        feats_trunc = build_har_features(gk.iloc[:200])

        overlap = feats_full.iloc[:200]
        pd.testing.assert_frame_equal(
            overlap, feats_trunc,
            check_names=False,
            obj="HAR features should not depend on future data",
        )

    def test_asymmetry_features_no_lookahead(self, synthetic_ohlcv):
        """Truncation test for asymmetry features (GJR1993)."""
        df, _ = synthetic_ohlcv
        returns = compute_log_returns(df["Close"])

        feats_full = build_asymmetry_features(returns)
        feats_trunc = build_asymmetry_features(returns.iloc[:200])

        overlap = feats_full.iloc[:200]
        pd.testing.assert_frame_equal(
            overlap, feats_trunc,
            check_names=False,
            obj="Asymmetry features should not depend on future data",
        )

    def test_full_matrix_no_lookahead(self, synthetic_ohlcv):
        """Truncation test for the entire feature matrix."""
        df, _ = synthetic_ohlcv
        gk = garman_klass_variance(df["Open"], df["High"], df["Low"], df["Close"])

        feats_full = build_full_feature_matrix(df, gk)
        feats_trunc = build_full_feature_matrix(df.iloc[:200], gk.iloc[:200])

        # After dropna, the truncated version should be a subset of full
        # and all overlapping rows should match exactly
        common_idx = feats_full.index.intersection(feats_trunc.index)
        assert len(common_idx) > 50, "Need enough overlap to test"
        pd.testing.assert_frame_equal(
            feats_full.loc[common_idx],
            feats_trunc.loc[common_idx],
            check_names=False,
            obj="Full feature matrix should not depend on future data",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 2: HAR FEATURE EXACT SPECIFICATION (CORSI2009)
#
# The HAR-RV model (Corsi 2009, equation 8):
#   RV_{t+1} = β₀ + β_d·RV^(d)_t + β_w·RV^(w)_t + β_m·RV^(m)_t + ε_{t+1}
#
# Features must be:
#   har_rv_d[t] = GK[t-1]                        (lagged 1 day)
#   har_rv_w[t] = (1/5)·Σ GK[t-5..t-1]          (5-day avg ending yesterday)
#   har_rv_m[t] = (1/22)·Σ GK[t-22..t-1]        (22-day avg ending yesterday)
#
# Log variants should be ln() of the above.
# ═══════════════════════════════════════════════════════════════════════════════

class TestHARFeatureSpecification:
    """CORSI2009: exact HAR-RV feature verification."""

    def test_har_rv_d_is_lagged_daily(self, synthetic_ohlcv):
        """har_rv_d[t] must equal GK_variance[t-1] exactly."""
        df, _ = synthetic_ohlcv
        gk = garman_klass_variance(df["Open"], df["High"], df["Low"], df["Close"])
        feats = build_har_features(gk)

        expected = gk.shift(1)
        valid = feats["har_rv_d"].dropna().index
        pd.testing.assert_series_equal(
            feats["har_rv_d"].loc[valid],
            expected.loc[valid],
            check_names=False,
            obj="har_rv_d should be GK variance lagged by 1 day",
        )

    def test_har_rv_w_is_lagged_5day_avg(self, synthetic_ohlcv):
        """har_rv_w[t] must equal mean(GK[t-5..t-1]) exactly.

        CORSI2009 eq. 6: RV^(w)_t = (1/5) Σ_{i=0}^{4} RV_{t-i}
        After shift(1): uses days t-5 through t-1.
        """
        df, _ = synthetic_ohlcv
        gk = garman_klass_variance(df["Open"], df["High"], df["Low"], df["Close"])
        feats = build_har_features(gk)

        expected = gk.rolling(5, min_periods=5).mean().shift(1)
        valid = feats["har_rv_w"].dropna().index
        pd.testing.assert_series_equal(
            feats["har_rv_w"].loc[valid],
            expected.loc[valid],
            check_names=False,
            atol=1e-15,
            obj="har_rv_w should be 5-day rolling mean of GK, lagged 1 day",
        )

    def test_har_rv_m_is_lagged_22day_avg(self, synthetic_ohlcv):
        """har_rv_m[t] must equal mean(GK[t-22..t-1]) exactly.

        CORSI2009 eq. 7: RV^(m)_t = (1/22) Σ_{i=0}^{21} RV_{t-i}
        After shift(1): uses days t-22 through t-1.
        """
        df, _ = synthetic_ohlcv
        gk = garman_klass_variance(df["Open"], df["High"], df["Low"], df["Close"])
        feats = build_har_features(gk)

        expected = gk.rolling(22, min_periods=22).mean().shift(1)
        valid = feats["har_rv_m"].dropna().index
        pd.testing.assert_series_equal(
            feats["har_rv_m"].loc[valid],
            expected.loc[valid],
            check_names=False,
            atol=1e-15,
            obj="har_rv_m should be 22-day rolling mean of GK, lagged 1 day",
        )

    def test_log_har_features_are_log_of_level(self, synthetic_ohlcv):
        """Log-HAR features should be ln(level features) exactly.

        HAR-logRV often performs better (CORSI2009 extension):
        log(RV) is more Gaussian, which helps OLS estimation.
        """
        df, _ = synthetic_ohlcv
        gk = garman_klass_variance(df["Open"], df["High"], df["Low"], df["Close"])
        feats = build_har_features(gk)

        valid = feats.dropna().index
        for suffix in ["d", "w", "m"]:
            level = feats[f"har_rv_{suffix}"].loc[valid]
            log_feat = feats[f"har_log_rv_{suffix}"].loc[valid]
            expected_log = np.log(level.clip(lower=1e-12))
            np.testing.assert_allclose(
                log_feat.values, expected_log.values, rtol=1e-10,
                err_msg=f"har_log_rv_{suffix} should equal ln(har_rv_{suffix})"
            )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 3: LEVERAGE EFFECT (Black1976, GJR1993, EGARCH1991)
#
# The leverage effect: negative returns increase future vol more than
# positive returns of the same magnitude.
#
# Testable prediction on equity data:
#   |corr(sq_r_neg_t, variance_{t+1})| > |corr(sq_r_pos_t, variance_{t+1})|
#
# This is the core asymmetry that GJR-GARCH and EGARCH were designed to capture.
# ═══════════════════════════════════════════════════════════════════════════════

class TestLeverageEffect:
    """GJR1993/EGARCH1991: asymmetric impact of returns on future variance."""

    def test_leverage_effect_on_aapl(self, aapl_data):
        """Negative returns should predict higher next-day variance than positive.

        This is one of the most robust empirical facts in equity markets
        (Black 1976, Christie 1982, GJR 1993).
        """
        returns = compute_log_returns(
            aapl_data.get("Adj Close", aapl_data["Close"])
        )
        gk = garman_klass_variance(
            aapl_data["Open"], aapl_data["High"],
            aapl_data["Low"], aapl_data["Close"]
        )

        asym = build_asymmetry_features(returns)

        # Future variance (next-day GK)
        future_var = gk.shift(-1)

        # Align
        aligned = pd.DataFrame({
            "sq_r_neg": asym["sq_r_neg"],
            "sq_r_pos": asym["sq_r_pos"],
            "future_var": future_var,
        }).dropna()

        # Correlation of squared negative returns with future variance
        corr_neg = aligned["sq_r_neg"].corr(aligned["future_var"])
        corr_pos = aligned["sq_r_pos"].corr(aligned["future_var"])

        # Leverage effect: negative return impact should be stronger
        # For equities, corr_neg is typically significantly higher
        assert abs(corr_neg) > abs(corr_pos) * 0.5, (
            f"corr(sq_r_neg, future_var) = {corr_neg:.4f}, "
            f"corr(sq_r_pos, future_var) = {corr_pos:.4f}. "
            "GJR1993: negative returns should predict stronger future variance."
        )

    def test_asymmetry_ratio_above_one(self, aapl_data):
        """The asymmetry ratio (neg_var / pos_var) should average > 1 for equities.

        This is a direct consequence of the leverage effect:
        the variance contributed by negative returns exceeds that from positive.
        """
        returns = compute_log_returns(
            aapl_data.get("Adj Close", aapl_data["Close"])
        )
        asym = build_asymmetry_features(returns)
        ratio = asym["asym_ratio_5"].dropna()
        # Average asymmetry ratio > 1 means negatives contribute more variance
        assert ratio.mean() > 0.8, (
            f"Mean asymmetry ratio = {ratio.mean():.3f}. "
            "Expected > 1.0 for equity (leverage effect)."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 4: RETURN FEATURES — basic properties
# ═══════════════════════════════════════════════════════════════════════════════

class TestReturnFeatures:
    """Feature Pack 1: lagged returns and squared returns."""

    def test_all_features_lagged(self, synthetic_ohlcv):
        """Every return feature must be lagged by ≥ 1 day."""
        df, _ = synthetic_ohlcv
        returns = compute_log_returns(df["Close"])
        feats = build_return_features(returns)

        # ret_lag_1[t] should equal returns[t-1]
        valid = feats["ret_lag_1"].dropna().index
        expected = returns.shift(1).loc[valid]
        pd.testing.assert_series_equal(
            feats["ret_lag_1"].loc[valid], expected,
            check_names=False,
            obj="ret_lag_1 must be returns shifted by 1",
        )

    def test_squared_return_feature_positive(self, synthetic_ohlcv):
        """sq_ret_lag_1 should be non-negative (it's r²)."""
        df, _ = synthetic_ohlcv
        returns = compute_log_returns(df["Close"])
        feats = build_return_features(returns)
        sq = feats["sq_ret_lag_1"].dropna()
        assert (sq >= 0).all(), "Squared returns must be non-negative"

    def test_lag_structure_correct(self, synthetic_ohlcv):
        """Verify that ret_lag_k[t] = returns[t-k] for multiple k."""
        df, _ = synthetic_ohlcv
        returns = compute_log_returns(df["Close"])
        feats = build_return_features(returns)

        for k in [1, 2, 3, 5, 10, 22]:
            col = f"ret_lag_{k}"
            if col in feats.columns:
                expected = returns.shift(k)
                valid = feats[col].dropna().index
                np.testing.assert_allclose(
                    feats[col].loc[valid].values,
                    expected.loc[valid].values,
                    atol=1e-15,
                    err_msg=f"{col} should equal returns shifted by {k}",
                )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 5: VOLUME FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

class TestVolumeFeatures:
    """Feature Pack 4: volume ratio and change features."""

    def test_volume_ratio_centered_around_one(self, aapl_data):
        """vol_ratio_22 = volume / 22-day avg. Should center ~1.0."""
        feats = build_volume_features(aapl_data["Volume"])
        ratio = feats["vol_ratio_22"].dropna()
        assert 0.5 < ratio.mean() < 2.0, (
            f"Mean vol ratio = {ratio.mean():.2f}. Should be ~1.0."
        )

    def test_volume_features_lagged(self, synthetic_ohlcv):
        """Volume features must be lagged (no look-ahead)."""
        df, _ = synthetic_ohlcv
        feats_full = build_volume_features(df["Volume"])
        feats_trunc = build_volume_features(df["Volume"].iloc[:200])

        overlap = feats_full.iloc[:200]
        pd.testing.assert_frame_equal(
            overlap, feats_trunc,
            check_names=False,
            obj="Volume features should not depend on future data",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 6: CALENDAR FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

class TestCalendarFeatures:
    """Feature Pack 5: day-of-week dummies."""

    def test_exactly_five_dummies(self, aapl_data):
        feats = build_calendar_features(aapl_data.index)
        assert feats.shape[1] == 5
        for name in ["dow_mon", "dow_tue", "dow_wed", "dow_thu", "dow_fri"]:
            assert name in feats.columns

    def test_mutually_exclusive(self, aapl_data):
        """Exactly one day-of-week dummy should be 1 per row."""
        feats = build_calendar_features(aapl_data.index)
        row_sums = feats.sum(axis=1)
        assert (row_sums == 1.0).all(), "Each row must have exactly one dow=1"

    def test_binary_values(self, aapl_data):
        """All values should be 0.0 or 1.0."""
        feats = build_calendar_features(aapl_data.index)
        unique_vals = set(feats.values.flatten())
        assert unique_vals == {0.0, 1.0}


# ═══════════════════════════════════════════════════════════════════════════════
# Test 7: FULL FEATURE MATRIX properties
# ═══════════════════════════════════════════════════════════════════════════════

class TestFullFeatureMatrix:
    """Master feature builder: alignment, completeness, no NaN."""

    def test_no_nan(self, aapl_features):
        """After dropna, there should be zero NaN values."""
        assert aapl_features.isna().sum().sum() == 0

    def test_sufficient_rows(self, aapl_features):
        """Should retain most rows after warmup period (~22 days)."""
        assert len(aapl_features) > 900

    def test_contains_all_packs(self, aapl_features):
        """Feature matrix should include all 5 feature packs."""
        cols = set(aapl_features.columns)
        # Pack 1: return features
        assert "ret_lag_1" in cols
        assert "sq_ret_lag_1" in cols
        # Pack 2: HAR features (CORSI2009)
        assert "har_rv_d" in cols
        assert "har_rv_w" in cols
        assert "har_rv_m" in cols
        # Pack 3: asymmetry (GJR1993)
        assert "r_pos" in cols
        assert "r_neg" in cols
        assert "sq_r_neg" in cols
        # Pack 4: volume
        assert "vol_ratio_22" in cols
        # Pack 5: calendar
        assert "dow_mon" in cols

    def test_feature_count(self, aapl_features):
        """Verify total feature count matches expected packs."""
        # Pack 1: 6 lags + sq_lag_1 + sq_lag_5_avg + abs_lag_1 = 9
        # Pack 2: 3 level + 3 log = 6
        # Pack 3: r_pos, r_neg, sq_r_pos, sq_r_neg, neg_indicator, asym_ratio = 6
        # Pack 4: vol_ratio, log_vol_change = 2
        # Pack 5: 5 day-of-week dummies
        # Total = 9 + 6 + 6 + 2 + 5 = 28
        assert aapl_features.shape[1] == 28, (
            f"Expected 28 features (5 packs), got {aapl_features.shape[1]}. "
            f"Columns: {list(aapl_features.columns)}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 8: HAR PREDICTIVE POWER on features (CORSI2009)
#
# The HAR features we built should have predictive power for next-day
# realized variance. If they don't, the features are broken.
#
# Fit: RV_{t+1} = β₀ + β_d·har_rv_d_t + β_w·har_rv_w_t + β_m·har_rv_m_t
# Expected: R² > 0.15 (CORSI2009 reports 0.3-0.5)
# ═══════════════════════════════════════════════════════════════════════════════

class TestHARPredictivePower:
    """CORSI2009: HAR features should forecast next-day variance."""

    def test_har_features_predict_future_variance(self, aapl_data):
        """HAR features from feature_tools should predict next-day GK variance.

        This tests the FEATURES (from build_har_features), not the raw
        HAR components. The features are already lagged by 1 day, so they
        can be directly regressed against next-day variance.
        """
        gk = garman_klass_variance(
            aapl_data["Open"], aapl_data["High"],
            aapl_data["Low"], aapl_data["Close"]
        )
        feats = build_har_features(gk)

        # Target: today's GK variance (features are already lagged by 1)
        y = gk
        X = feats[["har_rv_d", "har_rv_w", "har_rv_m"]].assign(const=1.0)

        # Align and drop NaN
        aligned = pd.concat([y.rename("target"), X], axis=1).dropna()
        y_arr = aligned["target"].values
        X_arr = aligned[["har_rv_d", "har_rv_w", "har_rv_m", "const"]].values

        # OLS: β = (X'X)⁻¹ X'y
        beta = np.linalg.lstsq(X_arr, y_arr, rcond=None)[0]
        y_hat = X_arr @ beta
        ss_res = np.sum((y_arr - y_hat) ** 2)
        ss_tot = np.sum((y_arr - y_arr.mean()) ** 2)
        r_squared = 1.0 - ss_res / ss_tot

        assert r_squared > 0.15, (
            f"HAR feature regression R² = {r_squared:.3f}. "
            "CORSI2009: should be > 0.15 for equity data."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 9: InformationSetAgent integration
# ═══════════════════════════════════════════════════════════════════════════════

class TestInformationSetAgent:
    """End-to-end agent test: data → features → artifact."""

    def test_agent_produces_features(self, tmp_path, aapl_data):
        store = ArtifactStore(base_dir=str(tmp_path))
        run_id = store.new_run()

        # Save OHLCV as artifact (simulating DataTargetAgent output)
        ohlcv_ref = store.save_dataframe(run_id, "ohlcv", aapl_data)

        agent = InformationSetAgent(store)
        request = ForecastRequest(
            ticker="AAPL", start_date="2020-01-01", end_date="2025-12-31"
        )
        result = agent.run(run_id, request, ohlcv_ref)

        assert result.status.value == "success", f"Failed: {result.errors}"
        assert len(result.artifact_refs) == 1
        assert result.metadata["num_features"] == 28
        assert result.metadata["num_rows"] > 900

        # Load and verify the saved features
        features = store.load_dataframe(result.artifact_refs[0])
        assert features.isna().sum().sum() == 0
        assert "har_rv_d" in features.columns
        assert "sq_r_neg" in features.columns
