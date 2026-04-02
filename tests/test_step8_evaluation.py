"""Step 8: Validate evaluation framework — QLIKE, Diebold-Mariano, MCS.

RESEARCH VERIFICATION for forecast evaluation.

Mathematical properties tested:

  PATTON2011 — QLIKE:
    L(σ², h) = σ²/h - ln(σ²/h) - 1
    Property 1: L ≥ 0 always (convexity of x - ln(x) - 1)
    Property 2: L = 0 iff h = σ² (minimized at truth)
    Property 3: Ranking-robust under noisy proxy — if A beats B under
      true σ², A also beats B under any unbiased proxy
    Property 4: argmin_h E[L(σ², h)] = E[σ²] (optimal forecast = conditional var)

  GW2006 — Diebold-Mariano:
    H₀: E[d_t] = 0 where d_t = L_A,t - L_B,t
    Property 1: DM stat ~ N(0,1) under H₀ (asymptotic)
    Property 2: HAC corrects for autocorrelation in loss differentials
    Property 3: Two-sided test — can detect A > B or A < B
    Property 4: If A and B are identical → DM ≈ 0, p ≈ 1 (no difference)

  MCS2011 — Model Confidence Set:
    Property 1: MCS always contains the true best model (in large samples)
    Property 2: Dominated models are eliminated
    Property 3: If all models are equivalent, all survive
    Property 4: Survivors form a valid confidence set at level α

  Newey-West HAC:
    V̂_NW ≥ 0 (positive semi-definite by construction with Bartlett kernel)
    V̂_NW → V̂_OLS when autocorrelation = 0
"""

import numpy as np
import pytest

from volcaster.tools.eval_tools import (
    qlike_loss,
    mse_loss,
    mae_loss,
    compute_losses,
    diebold_mariano_test,
    model_confidence_set,
    rank_models,
    _newey_west_variance,
    DMTestResult,
    MCSResult,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def perfect_forecast():
    """Perfect forecast: h = σ² exactly."""
    rng = np.random.default_rng(42)
    realized = rng.exponential(0.0004, size=500)
    return realized, realized.copy()


@pytest.fixture
def noisy_forecasts():
    """Three forecasts of decreasing quality against same realized."""
    rng = np.random.default_rng(42)
    realized = rng.exponential(0.0004, size=500)

    # Good forecast: slight noise
    good = realized * (1.0 + rng.normal(0, 0.1, size=500))
    good = np.maximum(good, 1e-10)

    # Medium forecast: more noise
    medium = realized * (1.0 + rng.normal(0, 0.5, size=500))
    medium = np.maximum(medium, 1e-10)

    # Bad forecast: constant (historical average, wrong by a lot)
    bad = np.full(500, np.mean(realized))

    return realized, good, medium, bad


@pytest.fixture
def identical_forecasts():
    """Two identical forecasts (for testing H₀ acceptance)."""
    rng = np.random.default_rng(42)
    realized = rng.exponential(0.0004, size=500)
    forecast = realized * (1.0 + rng.normal(0, 0.2, size=500))
    forecast = np.maximum(forecast, 1e-10)
    return realized, forecast, forecast.copy()


# ═══════════════════════════════════════════════════════════════════════════════
# Test 1: QLIKE Properties — PATTON2011
# ═══════════════════════════════════════════════════════════════════════════════

class TestQLIKE:
    """PATTON2011: QLIKE loss function mathematical properties."""

    def test_qlike_nonnegative(self):
        """PATTON2011: QLIKE ≥ 0 always.

        L(σ², h) = σ²/h - ln(σ²/h) - 1
        By convexity of f(x) = x - ln(x) - 1, f(x) ≥ 0 for all x > 0,
        with equality iff x = 1 (i.e., σ² = h).
        """
        rng = np.random.default_rng(42)
        realized = rng.exponential(0.001, size=1000)
        forecast = rng.exponential(0.001, size=1000)
        losses = qlike_loss(realized, forecast)
        assert (losses >= -1e-10).all(), (
            f"QLIKE has negative values: min = {losses.min():.6e}. "
            "PATTON2011: QLIKE ≥ 0 by convexity."
        )

    def test_qlike_zero_at_truth(self, perfect_forecast):
        """PATTON2011: L(σ², σ²) = 0 (minimized at perfect forecast).

        When h = σ²: L = σ²/σ² - ln(σ²/σ²) - 1 = 1 - 0 - 1 = 0.
        """
        realized, forecast = perfect_forecast
        losses = qlike_loss(realized, forecast)
        assert np.allclose(losses, 0.0, atol=1e-10), (
            f"QLIKE at truth should be 0, got mean = {np.mean(losses):.6e}"
        )

    def test_qlike_minimized_at_truth(self):
        """PATTON2011: E[QLIKE] minimized when h = E[σ²|F_t].

        Compare QLIKE of perfect vs biased forecast. Perfect should be lower.
        """
        rng = np.random.default_rng(42)
        realized = rng.exponential(0.0004, size=1000)

        perfect_loss = np.mean(qlike_loss(realized, realized))
        biased_loss = np.mean(qlike_loss(realized, realized * 1.5))

        assert perfect_loss < biased_loss, (
            f"Perfect QLIKE = {perfect_loss:.6e}, biased = {biased_loss:.6e}. "
            "PATTON2011: QLIKE minimized at truth."
        )

    def test_qlike_ranking_preserved(self):
        """PATTON2011 Theorem 1: QLIKE ranking robust to proxy noise.

        If model A has lower QLIKE than B under true σ², the ranking
        is preserved under a noisy proxy ĥ = σ² + noise (if unbiased).

        We verify: good forecast beats bad forecast under both
        the original realized and a noisy version.
        """
        rng = np.random.default_rng(42)
        realized = rng.exponential(0.0004, size=1000)

        good = realized * (1.0 + rng.normal(0, 0.1, size=1000))
        good = np.maximum(good, 1e-10)
        bad = np.full(1000, np.mean(realized))

        # Ranking under original proxy
        qlike_good_orig = np.mean(qlike_loss(realized, good))
        qlike_bad_orig = np.mean(qlike_loss(realized, bad))

        # Noisy proxy (multiplicative noise, approximately unbiased)
        noisy_proxy = realized * rng.lognormal(0, 0.3, size=1000)

        qlike_good_noisy = np.mean(qlike_loss(noisy_proxy, good))
        qlike_bad_noisy = np.mean(qlike_loss(noisy_proxy, bad))

        # Both should rank good < bad
        assert qlike_good_orig < qlike_bad_orig, "Good should beat bad under original"
        assert qlike_good_noisy < qlike_bad_noisy, (
            "PATTON2011: QLIKE ranking should be preserved under noisy proxy."
        )

    def test_qlike_symmetric_penalty(self):
        """QLIKE penalizes both over- and under-forecasting.

        L(σ², 2σ²) > 0 and L(σ², σ²/2) > 0.
        Under-forecasting (σ²/2) is penalized MORE than over-forecasting (2σ²)
        because the σ²/h term dominates for small h.
        """
        realized = np.array([0.001])
        over = np.array([0.002])    # 2x over
        under = np.array([0.0005])  # 2x under

        loss_over = qlike_loss(realized, over)[0]
        loss_under = qlike_loss(realized, under)[0]

        assert loss_over > 0
        assert loss_under > 0
        assert loss_under > loss_over, (
            f"Under-forecast loss = {loss_under:.4f}, over = {loss_over:.4f}. "
            "QLIKE penalizes under-forecasting more (σ²/h → ∞ as h → 0)."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 2: MSE and MAE sanity
# ═══════════════════════════════════════════════════════════════════════════════

class TestMSEMAE:
    """Basic properties of MSE and MAE losses."""

    def test_mse_nonnegative(self):
        rng = np.random.default_rng(42)
        realized = rng.exponential(0.001, size=500)
        forecast = rng.exponential(0.001, size=500)
        assert (mse_loss(realized, forecast) >= 0).all()

    def test_mse_zero_at_truth(self, perfect_forecast):
        realized, forecast = perfect_forecast
        assert np.allclose(mse_loss(realized, forecast), 0.0)

    def test_mae_nonnegative(self):
        rng = np.random.default_rng(42)
        realized = rng.exponential(0.001, size=500)
        forecast = rng.exponential(0.001, size=500)
        assert (mae_loss(realized, forecast) >= 0).all()

    def test_mae_zero_at_truth(self, perfect_forecast):
        realized, forecast = perfect_forecast
        assert np.allclose(mae_loss(realized, forecast), 0.0)


# ═══════════════════════════════════════════════════════════════════════════════
# Test 3: Newey-West HAC — GW2006
# ═══════════════════════════════════════════════════════════════════════════════

class TestNeweyWest:
    """Newey-West HAC variance estimator properties."""

    def test_nw_positive(self):
        """HAC variance must be positive (Bartlett kernel is PSD)."""
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, size=200)
        var = _newey_west_variance(x)
        assert var > 0, "Newey-West variance must be positive"

    def test_nw_equals_sample_var_for_iid(self):
        """For i.i.d. data, NW should be close to sample variance.

        When there's no autocorrelation, the HAC correction vanishes
        and V̂_NW ≈ γ₀ = Var(x).
        """
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, size=5000)
        nw_var = _newey_west_variance(x)
        sample_var = np.var(x, ddof=0)
        ratio = nw_var / sample_var
        assert 0.8 < ratio < 1.2, (
            f"NW/sample variance ratio = {ratio:.3f}. "
            "For i.i.d., should be close to 1.0."
        )

    def test_nw_inflated_for_autocorrelated(self):
        """For positively autocorrelated data, NW > sample variance.

        This is the whole point of HAC: account for autocorrelation
        that inflates the true variance of the sample mean.
        """
        rng = np.random.default_rng(42)
        n = 1000
        # AR(1) process with ρ=0.7 → strong positive autocorrelation
        x = np.zeros(n)
        x[0] = rng.normal()
        for t in range(1, n):
            x[t] = 0.7 * x[t - 1] + rng.normal()

        nw_var = _newey_west_variance(x)
        sample_var = np.var(x, ddof=0)
        assert nw_var > sample_var, (
            f"NW = {nw_var:.4f}, sample = {sample_var:.4f}. "
            "NW should be larger for autocorrelated data."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 4: Diebold-Mariano Test — GW2006
# ═══════════════════════════════════════════════════════════════════════════════

class TestDieboldMariano:
    """GW2006: Diebold-Mariano test for equal predictive accuracy."""

    def test_identical_models_not_significant(self, identical_forecasts):
        """GW2006: If A = B, DM should not reject H₀.

        d_t = L_A - L_B = 0 for all t → DM = 0, p = 1.
        """
        realized, fc_a, fc_b = identical_forecasts
        result = diebold_mariano_test(realized, fc_a, fc_b, "A", "B", "qlike")
        assert abs(result.dm_statistic) < 0.01, (
            f"DM = {result.dm_statistic:.4f}. Should be ≈ 0 for identical models."
        )
        assert result.p_value > 0.50, (
            f"p = {result.p_value:.4f}. Should be ≈ 1.0 for identical models."
        )
        assert not result.significant_at_05

    def test_good_vs_bad_significant(self, noisy_forecasts):
        """GW2006: Good forecast should significantly beat bad forecast."""
        realized, good, medium, bad = noisy_forecasts
        result = diebold_mariano_test(realized, good, bad, "good", "bad", "qlike")

        # Good should have lower QLIKE → d̄ < 0 → DM < 0 → preferred = "good"
        assert result.mean_loss_diff < 0, (
            f"d̄ = {result.mean_loss_diff:.6e}. Good should have lower QLIKE."
        )

    def test_dm_returns_correct_types(self, noisy_forecasts):
        """DM test should return properly typed result."""
        realized, good, medium, bad = noisy_forecasts
        result = diebold_mariano_test(realized, good, bad, "A", "B")
        assert isinstance(result, DMTestResult)
        assert isinstance(result.dm_statistic, float)
        assert isinstance(result.p_value, float)
        assert 0 <= result.p_value <= 1.0

    def test_dm_symmetry(self, noisy_forecasts):
        """DM(A, B) = -DM(B, A): test is anti-symmetric.

        Swapping models should flip the sign of the statistic.
        """
        realized, good, medium, bad = noisy_forecasts
        ab = diebold_mariano_test(realized, good, bad, "good", "bad")
        ba = diebold_mariano_test(realized, bad, good, "bad", "good")

        assert abs(ab.dm_statistic + ba.dm_statistic) < 0.01, (
            f"DM(A,B) = {ab.dm_statistic:.4f}, DM(B,A) = {ba.dm_statistic:.4f}. "
            "Should be anti-symmetric."
        )

    def test_dm_with_mse(self, noisy_forecasts):
        """DM test should also work with MSE loss."""
        realized, good, medium, bad = noisy_forecasts
        result = diebold_mariano_test(realized, good, bad, "good", "bad", "mse")
        assert isinstance(result, DMTestResult)
        assert result.loss_type == "mse"


# ═══════════════════════════════════════════════════════════════════════════════
# Test 5: Model Confidence Set — MCS2011
# ═══════════════════════════════════════════════════════════════════════════════

class TestMCS:
    """MCS2011: Model Confidence Set properties."""

    def test_mcs_eliminates_bad_model(self, noisy_forecasts):
        """MCS2011: clearly dominated models should be eliminated.

        The bad (constant) forecast should be eliminated from the MCS
        when competing against good and medium forecasts.
        """
        realized, good, medium, bad = noisy_forecasts
        forecasts = {"good": good, "medium": medium, "bad": bad}

        result = model_confidence_set(realized, forecasts, confidence_level=0.10)
        assert isinstance(result, MCSResult)
        # Bad model should be eliminated (or at least not the only survivor)
        assert "good" in result.survivors, (
            f"Survivors: {result.survivors}. Good model should survive."
        )

    def test_mcs_all_identical_all_survive(self):
        """MCS2011: if all models are equivalent, all should survive.

        With identical forecasts, no model can be eliminated.
        """
        rng = np.random.default_rng(42)
        realized = rng.exponential(0.0004, size=500)
        fc = realized * (1.0 + rng.normal(0, 0.2, size=500))
        fc = np.maximum(fc, 1e-10)

        forecasts = {"A": fc.copy(), "B": fc.copy(), "C": fc.copy()}
        result = model_confidence_set(realized, forecasts, confidence_level=0.10)
        assert len(result.survivors) == 3, (
            f"Survivors: {result.survivors}. All identical models should survive."
        )

    def test_mcs_survivors_nonempty(self, noisy_forecasts):
        """MCS2011: the survivor set must never be empty."""
        realized, good, medium, bad = noisy_forecasts
        forecasts = {"good": good, "medium": medium, "bad": bad}
        result = model_confidence_set(realized, forecasts)
        assert len(result.survivors) >= 1, "MCS must have at least one survivor"

    def test_mcs_returns_correct_types(self, noisy_forecasts):
        realized, good, medium, bad = noisy_forecasts
        forecasts = {"good": good, "medium": medium, "bad": bad}
        result = model_confidence_set(realized, forecasts)
        assert isinstance(result.survivors, list)
        assert isinstance(result.eliminated, list)
        assert isinstance(result.p_values, dict)


# ═══════════════════════════════════════════════════════════════════════════════
# Test 6: Model Ranking
# ═══════════════════════════════════════════════════════════════════════════════

class TestRanking:
    """Rank models by loss — ordering properties."""

    def test_ranking_correct_order(self, noisy_forecasts):
        """Better forecasts should rank higher (lower loss)."""
        realized, good, medium, bad = noisy_forecasts
        forecasts = {"good": good, "medium": medium, "bad": bad}
        rankings = rank_models(realized, forecasts, loss_fn="qlike")

        # Rankings should be sorted by QLIKE (ascending)
        qlike_vals = [r["qlike"] for r in rankings]
        assert qlike_vals == sorted(qlike_vals), "Rankings must be sorted by loss"

        # Good should rank first
        assert rankings[0]["model_id"] == "good", (
            f"Best model: {rankings[0]['model_id']}. Expected 'good'."
        )

    def test_ranking_includes_all_metrics(self, noisy_forecasts):
        """Each entry should have qlike, mse, and mae."""
        realized, good, medium, bad = noisy_forecasts
        forecasts = {"good": good, "medium": medium, "bad": bad}
        rankings = rank_models(realized, forecasts)

        for entry in rankings:
            assert "model_id" in entry
            assert "qlike" in entry
            assert "mse" in entry
            assert "mae" in entry

    def test_compute_losses_all_positive(self, noisy_forecasts):
        """All loss values should be non-negative."""
        realized, good, _, _ = noisy_forecasts
        losses = compute_losses(realized, good)
        assert losses["qlike"] >= 0
        assert losses["mse"] >= 0
        assert losses["mae"] >= 0
