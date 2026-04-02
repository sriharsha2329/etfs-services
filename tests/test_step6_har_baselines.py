"""Step 6: Validate HAR-RV, HAR-logRV, EWMA, and Historical Average models.

RESEARCH VERIFICATION for the HAR family and baselines.

Mathematical properties tested:

  CORSI2009 — HAR-RV:
    RV_{t+1} = β₀ + β_d·RV^(d)_t + β_w·RV^(w)_t + β_m·RV^(m)_t + ε
    - R² ∈ [0.2, 0.6] on equity data (standard finding in realized vol literature)
    - β_d, β_w, β_m all positive (variance components predict future variance)
    - Multi-step forecasts converge to unconditional mean:
      E[RV] = β₀ / (1 - β_d - β_w - β_m)

  CORSI2009 extension — HAR-logRV:
    log(RV_{t+1}) = β₀ + β_d·log(RV^(d)) + β_w·log(RV^(w)) + β_m·log(RV^(m))
    - R² often higher than HAR-RV (log(RV) is closer to Gaussian)
    - Bias correction: E[RV] = exp(ŷ + σ²_ε/2)
    - All forecasts must be positive (by construction: exp() > 0)

  HL2005 — Baselines:
    EWMA (RiskMetrics λ=0.94): σ²_{t+1} = λ·σ²_t + (1-λ)·r²_t
    - Unit persistence (IGARCH) → martingale: E[σ²_{T+k}] = σ²_{T+1}
    - No estimation needed — parameter-free benchmark

    Historical Average: σ²_{t+1} = mean(σ²_1, ..., σ²_T)
    - Simplest possible forecast — any model that can't beat this is useless
    - Constant forecast → no persistence modeled

  HL2005: GARCH(1,1) is hard to beat. All models here are candidates
    to be evaluated against it. We verify they produce valid forecasts,
    not that they "win."
"""

import numpy as np
import pandas as pd
import pytest

from volcaster.tools.data_tools import compute_log_returns, fetch_daily_ohlcv
from volcaster.tools.vol_tools import garman_klass_variance, har_rv_components
from volcaster.tools.har_tools import (
    HARResult,
    BaselineResult,
    fit_har_rv,
    fit_har_log_rv,
    fit_ewma,
    fit_hist_avg,
    forecast_har_rv,
    forecast_har_log_rv,
    forecast_ewma,
    forecast_hist_avg,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def aapl_data():
    """AAPL OHLCV and derived series for testing."""
    df = fetch_daily_ohlcv("AAPL", "2020-01-01", "2025-12-31")
    adj_close = df.get("Adj Close", df["Close"])
    returns = compute_log_returns(adj_close).dropna()
    gk = garman_klass_variance(df["Open"], df["High"], df["Low"], df["Close"])
    return {
        "ohlcv": df,
        "returns": returns.values,
        "gk": gk.dropna().values,
        "returns_series": returns,
        "gk_series": gk.dropna(),
    }


@pytest.fixture(scope="module")
def synthetic_har_data():
    """Synthetic data with known HAR-like structure.

    Generate daily variance with multi-horizon persistence:
    RV_t = 0.0001 + 0.3·RV_{t-1} + 0.3·RV_w_{t-1} + 0.2·RV_m_{t-1} + noise

    This verifies that OLS can recover the approximate structure.
    """
    rng = np.random.default_rng(42)
    T = 1000
    rv = np.zeros(T)
    rv[0] = 0.0004  # initial variance

    for t in range(1, T):
        rv_d = rv[t - 1]
        rv_w = np.mean(rv[max(0, t - 5):t]) if t >= 5 else rv_d
        rv_m = np.mean(rv[max(0, t - 22):t]) if t >= 22 else rv_d
        rv[t] = 0.0001 + 0.3 * rv_d + 0.3 * rv_w + 0.2 * rv_m + rng.normal(0, 0.00005)
        rv[t] = max(rv[t], 1e-8)  # variance must be positive

    true_params = {"intercept": 0.0001, "beta_d": 0.3, "beta_w": 0.3, "beta_m": 0.2}
    return rv, true_params


# ═══════════════════════════════════════════════════════════════════════════════
# Test 1: HAR-RV — Corsi (2009)
# ═══════════════════════════════════════════════════════════════════════════════

class TestHARRV:
    """CORSI2009: HAR-RV model properties and estimation."""

    def test_r_squared_range(self, aapl_data):
        """CORSI2009: HAR-RV R² on equity data typically ∈ [0.2, 0.6].

        Andersen et al. (2003) report similar ranges. The three-component
        structure captures the heterogeneous memory of volatility.
        """
        result = fit_har_rv(aapl_data["gk"])
        assert 0.10 < result.r_squared < 0.70, (
            f"R² = {result.r_squared:.3f}. "
            "CORSI2009: HAR-RV R² on equity ≈ 0.2-0.6."
        )

    def test_coefficients_positive(self, aapl_data):
        """CORSI2009: β_d, β_w, β_m should all be non-negative.

        All three variance components predict higher future variance.
        This is a standard empirical finding in the realized vol literature.
        """
        result = fit_har_rv(aapl_data["gk"])
        c = result.coefficients
        # β_d should be positive (daily component most important)
        assert c["beta_d"] > 0, f"β_d = {c['beta_d']:.4f}, expected > 0"
        # β_w and β_m usually positive but can be small
        # We check they're not strongly negative (which would be pathological)
        assert c["beta_w"] > -0.1, f"β_w = {c['beta_w']:.4f}, expected ≥ 0"
        assert c["beta_m"] > -0.1, f"β_m = {c['beta_m']:.4f}, expected ≥ 0"

    def test_intercept_positive(self, aapl_data):
        """Intercept should be positive (baseline variance level)."""
        result = fit_har_rv(aapl_data["gk"])
        assert result.coefficients["intercept"] >= 0, (
            f"intercept = {result.coefficients['intercept']:.6e}, expected ≥ 0"
        )

    def test_fitted_values_positive(self, aapl_data):
        """In-sample fitted variances must be positive."""
        result = fit_har_rv(aapl_data["gk"])
        assert (result.fitted_values > 0).all(), (
            "Fitted variance values must all be positive"
        )

    def test_n_obs_correct(self, aapl_data):
        """Number of observations should account for warmup (22 days) and 1-day target."""
        result = fit_har_rv(aapl_data["gk"])
        expected_max = len(aapl_data["gk"]) - 22
        assert result.n_obs <= expected_max
        assert result.n_obs > 0

    def test_loglik_finite(self, aapl_data):
        """Log-likelihood must be finite."""
        result = fit_har_rv(aapl_data["gk"])
        assert np.isfinite(result.loglik), "HAR-RV log-likelihood must be finite"

    def test_forecast_positive(self, aapl_data):
        """All forecasts must be positive variances."""
        result = fit_har_rv(aapl_data["gk"])
        gk = aapl_data["gk"]
        rv_d = gk[-1]
        rv_w = np.mean(gk[-5:])
        rv_m = np.mean(gk[-22:])
        forecasts = forecast_har_rv(result, rv_d, rv_w, rv_m, h=10)
        assert (forecasts > 0).all(), "All forecasts must be positive"

    def test_forecast_mean_reverts(self, aapl_data):
        """CORSI2009: multi-step HAR forecasts converge to unconditional mean.

        E[RV] = β₀ / (1 - β_d - β_w - β_m) for a stationary HAR.
        Long-horizon forecasts should approach this value.
        """
        result = fit_har_rv(aapl_data["gk"])
        c = result.coefficients
        sum_betas = c["beta_d"] + c["beta_w"] + c["beta_m"]

        if 0 < sum_betas < 1.0:
            uncond_mean = c["intercept"] / (1 - sum_betas)
            gk = aapl_data["gk"]
            forecasts = forecast_har_rv(
                result, gk[-1], np.mean(gk[-5:]), np.mean(gk[-22:]), h=200
            )
            # Last forecast should be within 50% of unconditional mean
            ratio = forecasts[-1] / uncond_mean
            assert 0.5 < ratio < 2.0, (
                f"200-step forecast = {forecasts[-1]:.6e}, "
                f"unconditional mean = {uncond_mean:.6e}. "
                "HAR forecasts should mean-revert."
            )

    def test_recover_synthetic_structure(self, synthetic_har_data):
        """OLS should approximately recover HAR structure from synthetic data.

        True: β₀=0.0001, β_d=0.3, β_w=0.3, β_m=0.2, persistence=0.8
        With T=1000 and noise, expect reasonable recovery.
        """
        rv, true = synthetic_har_data
        result = fit_har_rv(rv)

        # Sum of betas (persistence) should be close to 0.8
        est_persistence = (result.coefficients["beta_d"] +
                           result.coefficients["beta_w"] +
                           result.coefficients["beta_m"])
        true_persistence = true["beta_d"] + true["beta_w"] + true["beta_m"]
        assert abs(est_persistence - true_persistence) < 0.20, (
            f"Estimated persistence = {est_persistence:.3f}, "
            f"true = {true_persistence:.1f}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 2: HAR-logRV — Corsi (2009) log variant
# ═══════════════════════════════════════════════════════════════════════════════

class TestHARLogRV:
    """CORSI2009 extension: HAR-logRV often outperforms HAR-RV."""

    def test_r_squared_positive(self, aapl_data):
        """R² in log space should be positive (model captures structure)."""
        result = fit_har_log_rv(aapl_data["gk"])
        assert result.r_squared > 0.10, (
            f"R² = {result.r_squared:.3f}. "
            "HAR-logRV should capture substantial variance structure."
        )

    def test_log_rv_r_squared_vs_level(self, aapl_data):
        """Andersen et al. (2003): log(RV) is closer to Gaussian.

        HAR-logRV often achieves higher R² (in log space) than HAR-RV
        (in level space), because the log transform reduces the influence
        of extreme observations.

        We check that R² in log space is at least comparable.
        """
        level = fit_har_rv(aapl_data["gk"])
        log_model = fit_har_log_rv(aapl_data["gk"])

        # Log-space R² should be at least as good (usually better)
        # Being generous: allow log R² to be slightly lower
        assert log_model.r_squared > level.r_squared * 0.7, (
            f"HAR-logRV R² = {log_model.r_squared:.3f}, "
            f"HAR-RV R² = {level.r_squared:.3f}. "
            "Log variant should be competitive."
        )

    def test_fitted_values_positive(self, aapl_data):
        """Bias-corrected fitted values must be positive.

        exp(ŷ + σ²/2) > 0 by construction — this is a key advantage
        of the log specification (Nelson 1991, same idea as EGARCH).
        """
        result = fit_har_log_rv(aapl_data["gk"])
        assert (result.fitted_values > 0).all(), (
            "HAR-logRV fitted values must be positive (exp > 0)"
        )

    def test_forecast_positive(self, aapl_data):
        """Log-space forecasts, after exp(), must be positive."""
        result = fit_har_log_rv(aapl_data["gk"])
        gk = aapl_data["gk"]
        forecasts = forecast_har_log_rv(
            result, gk[-1], np.mean(gk[-5:]), np.mean(gk[-22:]), h=10
        )
        assert (forecasts > 0).all(), "All forecasts must be positive"

    def test_loglik_finite(self, aapl_data):
        result = fit_har_log_rv(aapl_data["gk"])
        assert np.isfinite(result.loglik)


# ═══════════════════════════════════════════════════════════════════════════════
# Test 3: EWMA Baseline — RiskMetrics (1996), HL2005
# ═══════════════════════════════════════════════════════════════════════════════

class TestEWMA:
    """RiskMetrics EWMA: the parameter-free baseline (HL2005)."""

    def test_ewma_lambda_fixed(self, aapl_data):
        """RiskMetrics: λ=0.94 for daily data, no estimation needed."""
        result = fit_ewma(aapl_data["returns"])
        assert result.params["lambda"] == 0.94

    def test_fitted_values_positive(self, aapl_data):
        """EWMA variance must be positive (weighted sum of positive terms)."""
        result = fit_ewma(aapl_data["returns"])
        assert (result.fitted_values > 0).all()

    def test_ewma_recursion_correct(self):
        """Verify EWMA recursion: σ²_t = λ·σ²_{t-1} + (1-λ)·r²_{t-1}.

        Hand-check on a short series.
        """
        returns = np.array([0.01, -0.02, 0.005, -0.01, 0.015])
        lam = 0.94
        result = fit_ewma(returns, lam=lam)
        sigma2 = result.fitted_values

        # Check recursion manually for t=1,2,3
        for t in range(1, len(returns)):
            expected = lam * sigma2[t - 1] + (1 - lam) * returns[t - 1] ** 2
            assert abs(sigma2[t] - expected) < 1e-15, (
                f"t={t}: σ² = {sigma2[t]:.10e}, expected = {expected:.10e}"
            )

    def test_ewma_forecast_martingale(self, aapl_data):
        """EWMA has unit persistence → multi-step forecasts are constant.

        E[σ²_{T+k}] = σ²_{T+1} for all k ≥ 1 (martingale property).
        This is because EWMA ≡ IGARCH(1,1) with ω=0.
        """
        result = fit_ewma(aapl_data["returns"])
        forecasts = forecast_ewma(result, aapl_data["returns"][-1], h=50)

        # All forecasts after the first should equal the first
        assert np.allclose(forecasts[1:], forecasts[0], rtol=1e-10), (
            "EWMA is a martingale — multi-step forecasts must be constant."
        )

    def test_loglik_finite(self, aapl_data):
        result = fit_ewma(aapl_data["returns"])
        assert np.isfinite(result.loglik)


# ═══════════════════════════════════════════════════════════════════════════════
# Test 4: Historical Average Baseline — HL2005
# ═══════════════════════════════════════════════════════════════════════════════

class TestHistAvg:
    """Historical average: the simplest possible benchmark (HL2005)."""

    def test_mean_correct(self, aapl_data):
        """Forecast = sample mean of daily variance."""
        result = fit_hist_avg(aapl_data["gk"])
        expected_mean = np.mean(aapl_data["gk"])
        assert abs(result.params["mean_var"] - expected_mean) < 1e-12

    def test_fitted_constant(self, aapl_data):
        """All fitted values are the same (unconditional mean)."""
        result = fit_hist_avg(aapl_data["gk"])
        assert np.allclose(result.fitted_values,
                           result.fitted_values[0], rtol=1e-12)

    def test_forecast_constant(self, aapl_data):
        """All h-step forecasts are identical (no dynamics)."""
        result = fit_hist_avg(aapl_data["gk"])
        forecasts = forecast_hist_avg(result, h=100)
        assert len(forecasts) == 100
        assert np.allclose(forecasts, result.params["mean_var"], rtol=1e-12)

    def test_forecast_positive(self, aapl_data):
        result = fit_hist_avg(aapl_data["gk"])
        forecasts = forecast_hist_avg(result, h=10)
        assert (forecasts > 0).all()

    def test_mean_var_reasonable(self, aapl_data):
        """Mean variance should imply reasonable annualized vol (10-60%)."""
        result = fit_hist_avg(aapl_data["gk"])
        ann_vol = np.sqrt(result.params["mean_var"] * 252)
        assert 0.05 < ann_vol < 0.80, (
            f"Annualized vol from mean variance = {ann_vol:.2%}. "
            "Should be reasonable for equity."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 5: Cross-model comparison — HL2005 "hard to beat" principle
# ═══════════════════════════════════════════════════════════════════════════════

class TestModelComparison:
    """HL2005: comparative analysis across model families."""

    def test_all_models_produce_valid_forecasts(self, aapl_data):
        """All models should produce positive, finite forecasts."""
        gk = aapl_data["gk"]
        r = aapl_data["returns"]

        har = fit_har_rv(gk)
        har_log = fit_har_log_rv(gk)
        ewma = fit_ewma(r)
        hist = fit_hist_avg(gk)

        rv_d, rv_w, rv_m = gk[-1], np.mean(gk[-5:]), np.mean(gk[-22:])

        for name, fcast in [
            ("HAR-RV", forecast_har_rv(har, rv_d, rv_w, rv_m, h=5)),
            ("HAR-logRV", forecast_har_log_rv(har_log, rv_d, rv_w, rv_m, h=5)),
            ("EWMA", forecast_ewma(ewma, r[-1], h=5)),
            ("HistAvg", forecast_hist_avg(hist, h=5)),
        ]:
            assert len(fcast) == 5, f"{name}: expected 5 forecasts"
            assert (fcast > 0).all(), f"{name}: all forecasts must be positive"
            assert np.all(np.isfinite(fcast)), f"{name}: forecasts must be finite"

    def test_har_beats_hist_avg_in_sample(self, aapl_data):
        """CORSI2009: HAR-RV should explain more variance than hist avg.

        R² > 0 is equivalent to HAR beating the unconditional mean.
        This is the minimum requirement for the HAR model to be useful.
        """
        result = fit_har_rv(aapl_data["gk"])
        assert result.r_squared > 0.05, (
            f"HAR R² = {result.r_squared:.3f}. "
            "Must beat unconditional mean (R² > 0)."
        )

    def test_forecast_magnitudes_comparable(self, aapl_data):
        """All models should produce forecasts in the same order of magnitude.

        PG2003: While models disagree on specific forecasts, they should
        all be in a reasonable variance range (not off by 100x).
        """
        gk = aapl_data["gk"]
        r = aapl_data["returns"]

        har = fit_har_rv(gk)
        ewma = fit_ewma(r)
        hist = fit_hist_avg(gk)

        rv_d, rv_w, rv_m = gk[-1], np.mean(gk[-5:]), np.mean(gk[-22:])

        f_har = forecast_har_rv(har, rv_d, rv_w, rv_m, h=1)[0]
        f_ewma = forecast_ewma(ewma, r[-1], h=1)[0]
        f_hist = forecast_hist_avg(hist, h=1)[0]

        forecasts = [f_har, f_ewma, f_hist]
        ratio = max(forecasts) / min(forecasts)
        assert ratio < 20.0, (
            f"Forecast spread ratio = {ratio:.1f}. "
            f"HAR={f_har:.6e}, EWMA={f_ewma:.6e}, HistAvg={f_hist:.6e}. "
            "Models should produce comparable magnitudes."
        )
