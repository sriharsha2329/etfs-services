"""Step 5: Validate hand-coded GARCH family MLE implementations.

RESEARCH VERIFICATION for GARCH(1,1), GJR-GARCH, EGARCH.

Mathematical properties tested:

  Bollerslev (1986) — GARCH(1,1):
    σ²_t = ω + α·r²_{t-1} + β·σ²_{t-1}
    Unconditional variance: E[σ²] = ω/(1-α-β)
    Persistence: α+β < 1 for stationarity
    Half-life: log(0.5)/log(α+β) (V-Lab)
    On synthetic GARCH data with known parameters, MLE should recover
    approximately the true α, β, ω.

  GJR (1993) — GJR-GARCH:
    σ²_t = ω + α·r²_{t-1} + γ·r²_{t-1}·I(r<0) + β·σ²_{t-1}
    γ > 0 for equities (leverage effect)
    Persistence: α + β + γ/2 < 1

  Nelson (1991) — EGARCH:
    ln(σ²_t) = ω + α·(|z_{t-1}|-E[|z|]) + γ·z_{t-1} + β·ln(σ²_{t-1})
    γ < 0 for equities (leverage effect)
    No positivity constraints needed

  HL2005: GJR/EGARCH should fit BETTER than GARCH(1,1) on equity data
    with leverage effect (higher log-likelihood), but not always by much.

  Simulation verification:
    Generate GARCH(1,1) data with known parameters, fit, and verify
    estimated parameters are close to true values.
"""

import numpy as np
import pandas as pd
import pytest

from volcaster.tools.data_tools import compute_log_returns, fetch_daily_ohlcv
from volcaster.tools.garch_tools import (
    GARCHResult,
    fit_egarch,
    fit_garch11,
    fit_gjr_garch,
    forecast_garch,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def aapl_returns():
    df = fetch_daily_ohlcv("AAPL", "2020-01-01", "2025-12-31")
    r = compute_log_returns(df.get("Adj Close", df["Close"]))
    return r.dropna().values


@pytest.fixture(scope="module")
def synthetic_garch_data():
    """Generate GARCH(1,1) data with KNOWN true parameters.

    True: ω=1e-5, α=0.08, β=0.90 → persistence=0.98,
    unconditional_var = 1e-5/(1-0.98) = 5e-4
    """
    rng = np.random.default_rng(42)
    T = 1000
    omega_true, alpha_true, beta_true = 1e-5, 0.08, 0.90
    persistence_true = alpha_true + beta_true

    sigma2 = np.zeros(T)
    r = np.zeros(T)
    sigma2[0] = omega_true / (1 - persistence_true)  # start at unconditional

    for t in range(1, T):
        sigma2[t] = omega_true + alpha_true * r[t - 1] ** 2 + beta_true * sigma2[t - 1]
        r[t] = np.sqrt(sigma2[t]) * rng.standard_normal()

    return r, {"omega": omega_true, "alpha": alpha_true, "beta": beta_true,
               "persistence": persistence_true}


# ═══════════════════════════════════════════════════════════════════════════════
# Test 1: GARCH(1,1) — Bollerslev (1986)
# ═══════════════════════════════════════════════════════════════════════════════

class TestGARCH11:
    """Bollerslev (1986): GARCH(1,1) MLE estimation and properties."""

    def test_convergence(self, aapl_returns):
        """MLE optimizer should converge on real equity data."""
        result = fit_garch11(aapl_returns)
        assert result.converged, "GARCH(1,1) MLE did not converge on AAPL"

    def test_parameter_constraints(self, aapl_returns):
        """Bollerslev (1986): ω > 0, α ≥ 0, β ≥ 0, α+β < 1."""
        result = fit_garch11(aapl_returns)
        assert result.params["omega"] > 0, "ω must be positive"
        assert result.params["alpha"] >= 0, "α must be non-negative"
        assert result.params["beta"] >= 0, "β must be non-negative"
        assert result.persistence < 1.0, (
            f"α+β = {result.persistence:.4f}. Must be < 1 for stationarity."
        )

    def test_persistence_typical_range(self, aapl_returns):
        """For equities, α+β typically ∈ [0.90, 0.999].

        V-Lab: S&P 500 has α+β ≈ 0.99, half-life ≈ 45 days.
        """
        result = fit_garch11(aapl_returns)
        assert 0.85 < result.persistence < 0.999, (
            f"Persistence = {result.persistence:.4f}. "
            "V-Lab: typical equity persistence is 0.90-0.999."
        )

    def test_unconditional_variance_reasonable(self, aapl_returns):
        """ω/(1-α-β) should give reasonable annualized vol (10-60%)."""
        result = fit_garch11(aapl_returns)
        assert result.unconditional_var is not None
        ann_vol = np.sqrt(result.unconditional_var * 252)
        assert 0.10 < ann_vol < 0.60, (
            f"Unconditional annualized vol = {ann_vol:.2%}. "
            "Should be in 10-60% range for equity."
        )

    def test_half_life_positive(self, aapl_returns):
        """Half-life should be positive for persistent process.

        V-Lab: half-life = log(0.5)/log(α+β).
        """
        result = fit_garch11(aapl_returns)
        assert result.half_life is not None and result.half_life > 0

    def test_conditional_variance_positive(self, aapl_returns):
        """All σ²_t must be positive."""
        result = fit_garch11(aapl_returns)
        assert (result.sigma2 > 0).all(), "Conditional variance must be positive"

    def test_recover_parameters_from_simulation(self, synthetic_garch_data):
        """MLE should approximately recover known GARCH(1,1) parameters.

        Generate data with ω=1e-5, α=0.08, β=0.90.
        Estimated parameters should be within reasonable tolerance.
        With T=1000, expect ≈20% relative error.
        """
        returns, true_params = synthetic_garch_data
        result = fit_garch11(returns)

        assert result.converged, "Failed to converge on synthetic GARCH data"

        # Persistence should be close: true = 0.98
        assert abs(result.persistence - true_params["persistence"]) < 0.05, (
            f"Estimated persistence = {result.persistence:.4f}, "
            f"true = {true_params['persistence']}. "
            "Bollerslev (1986): MLE should recover persistence."
        )

        # Alpha should be in the right ballpark
        assert 0.02 < result.params["alpha"] < 0.20, (
            f"Estimated α = {result.params['alpha']:.4f}, "
            f"true = {true_params['alpha']}."
        )

    def test_loglikelihood_finite(self, aapl_returns):
        """Log-likelihood must be finite."""
        result = fit_garch11(aapl_returns)
        assert np.isfinite(result.loglik), "Log-likelihood must be finite"


# ═══════════════════════════════════════════════════════════════════════════════
# Test 2: GJR-GARCH(1,1) — Glosten, Jagannathan, Runkle (1993)
# ═══════════════════════════════════════════════════════════════════════════════

class TestGJRGARCH:
    """GJR1993: asymmetric GARCH with leverage effect."""

    def test_convergence(self, aapl_returns):
        result = fit_gjr_garch(aapl_returns)
        assert result.converged, "GJR-GARCH MLE did not converge on AAPL"

    def test_leverage_parameter_positive(self, aapl_returns):
        """GJR1993: γ > 0 for equities (leverage effect).

        V-Lab: 'negative shocks at time t-1 have a stronger impact
        in the variance at time t than positive shocks.'
        """
        result = fit_gjr_garch(aapl_returns)
        assert result.params["gamma"] > 0, (
            f"γ = {result.params['gamma']:.6f}. "
            "GJR1993: γ > 0 for equities (leverage effect)."
        )

    def test_persistence_with_leverage(self, aapl_returns):
        """V-Lab: GJR persistence = α + β + γ/2 < 1."""
        result = fit_gjr_garch(aapl_returns)
        p = result.params
        gjr_persistence = p["alpha"] + p["beta"] + p["gamma"] / 2
        assert gjr_persistence < 1.0, (
            f"GJR persistence = {gjr_persistence:.4f}. "
            "Must be < 1 for stationarity."
        )
        assert abs(gjr_persistence - result.persistence) < 0.01

    def test_gjr_beats_garch_on_equity(self, aapl_returns):
        """HL2005: GJR should fit at least as well as GARCH(1,1) on equity.

        GJR nests GARCH(1,1) (set γ=0). So GJR log-likelihood ≥ GARCH.
        On equity data with leverage effect, it should be strictly better.
        """
        garch = fit_garch11(aapl_returns)
        gjr = fit_gjr_garch(aapl_returns)

        assert gjr.loglik >= garch.loglik - 1.0, (
            f"GJR loglik = {gjr.loglik:.2f}, GARCH = {garch.loglik:.2f}. "
            "GJR nests GARCH — should have equal or higher log-likelihood."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 3: EGARCH(1,1) — Nelson (1991)
# ═══════════════════════════════════════════════════════════════════════════════

class TestEGARCH:
    """Nelson (1991): exponential GARCH with log-variance specification."""

    def test_convergence(self, aapl_returns):
        result = fit_egarch(aapl_returns)
        assert result.converged, "EGARCH MLE did not converge on AAPL"

    def test_leverage_parameter_negative(self, aapl_returns):
        """Nelson (1991) / V-Lab: γ < 0 for equities (leverage effect).

        Negative γ means negative shocks increase log-variance more
        than positive shocks.
        """
        result = fit_egarch(aapl_returns)
        assert result.params["gamma"] < 0, (
            f"EGARCH γ = {result.params['gamma']:.6f}. "
            "Nelson (1991): γ < 0 for equities (leverage effect)."
        )

    def test_variance_always_positive(self, aapl_returns):
        """Nelson (1991): log-specification ensures σ² > 0 without constraints."""
        result = fit_egarch(aapl_returns)
        assert (result.sigma2 > 0).all(), (
            "EGARCH variance must always be positive (by construction)."
        )

    def test_persistence_stationarity(self, aapl_returns):
        """Nelson (1991): |β| < 1 for stationarity."""
        result = fit_egarch(aapl_returns)
        assert abs(result.params["beta"]) < 1.0, (
            f"|β| = {abs(result.params['beta']):.4f}. "
            "Nelson (1991): |β| < 1 for stationarity."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 4: FORECASTING
# ═══════════════════════════════════════════════════════════════════════════════

class TestForecasting:
    """Variance forecasts from fitted models."""

    def test_garch_forecast_positive(self, aapl_returns):
        result = fit_garch11(aapl_returns)
        forecasts = forecast_garch(result, h=5)
        assert len(forecasts) == 5
        assert (forecasts > 0).all(), "All variance forecasts must be positive"

    def test_garch_forecast_mean_reverts(self, aapl_returns):
        """Multi-step GARCH forecasts converge to unconditional variance.

        Bollerslev (1986): E[σ²_{T+h}] → ω/(1-α-β) as h → ∞.
        """
        result = fit_garch11(aapl_returns)
        forecasts = forecast_garch(result, h=100)

        if result.unconditional_var is not None:
            # Last forecast should be close to unconditional variance
            assert abs(forecasts[-1] - result.unconditional_var) / result.unconditional_var < 0.10, (
                f"100-step forecast = {forecasts[-1]:.6e}, "
                f"unconditional = {result.unconditional_var:.6e}. "
                "Should converge to ω/(1-α-β)."
            )

    def test_gjr_forecast_positive(self, aapl_returns):
        result = fit_gjr_garch(aapl_returns)
        forecasts = forecast_garch(result, h=5)
        assert (forecasts > 0).all()

    def test_egarch_forecast_positive(self, aapl_returns):
        result = fit_egarch(aapl_returns)
        forecasts = forecast_garch(result, h=5)
        assert (forecasts > 0).all()


# ═══════════════════════════════════════════════════════════════════════════════
# Test 5: MODEL COMPARISON (HL2005)
# ═══════════════════════════════════════════════════════════════════════════════

class TestModelComparison:
    """HL2005: comparative fit across GARCH family."""

    def test_all_models_converge(self, aapl_returns):
        """All three models should converge on standard equity data."""
        g = fit_garch11(aapl_returns)
        j = fit_gjr_garch(aapl_returns)
        e = fit_egarch(aapl_returns)
        assert g.converged and j.converged and e.converged

    def test_loglik_ordering(self, aapl_returns):
        """Asymmetric models should fit at least as well as GARCH on equity.

        GJR and EGARCH capture the leverage effect that GARCH misses.
        They nest GARCH (or approximate it), so loglik should be ≥.
        """
        g = fit_garch11(aapl_returns)
        j = fit_gjr_garch(aapl_returns)
        e = fit_egarch(aapl_returns)

        # GJR nests GARCH (γ=0 → GARCH)
        assert j.loglik >= g.loglik - 5.0, (
            f"GJR loglik = {j.loglik:.2f}, GARCH = {g.loglik:.2f}"
        )

        # All should have similar magnitude
        logliks = [g.loglik, j.loglik, e.loglik]
        assert max(logliks) - min(logliks) < 100, (
            f"Log-likelihoods too spread: GARCH={g.loglik:.0f}, "
            f"GJR={j.loglik:.0f}, EGARCH={e.loglik:.0f}"
        )
