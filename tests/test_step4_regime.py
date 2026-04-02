"""Step 4: Validate regime classification and literature-regime agent.

RESEARCH VERIFICATION for regime diagnostics per PG2003, HL2005, GJR1993.

Mathematical properties tested:

  GARCH1986 / PG2003 (Volatility clustering):
    Equity returns exhibit volatility clustering — large moves follow
    large moves. The Ljung-Box Q statistic on r² should reject the null
    of no autocorrelation. ρ₁(r²) > 0 for any asset with clustering.

  Black1976 / GJR1993 (Leverage effect):
    For equities, corr(r_t, σ²_{t+1}) < 0. Negative returns predict
    higher future variance. This is one of the most robust empirical
    facts in finance. The GJR ratio (β_neg / β_pos) should be > 1.

  Fat tails:
    Daily equity returns have excess kurtosis > 0 (heavier tails than
    Normal). This is well-documented across all equity markets.
    Typical values: 3-10 for major equities.

  HL2005 (Baseline humility):
    The regime agent must ALWAYS recommend GARCH(1,1) and EWMA as
    baselines, regardless of detected regime. Complexity must earn
    its place.

  Simulation verification:
    - iid Normal returns: no persistence, no asymmetry, calm jumpiness
    - Clustered returns: high persistence detected
"""

import numpy as np
import pandas as pd
import pytest

from volcaster.config import TICKERS
from volcaster.contracts import (
    Asymmetry,
    ForecastRequest,
    Jumpiness,
    ModelFamily,
    Persistence,
    VolLevel,
)
from volcaster.tools.data_tools import compute_log_returns, fetch_daily_ohlcv
from volcaster.tools.vol_tools import garman_klass_variance
from volcaster.tools.regime_tools import (
    build_regime_profile,
    classify_vol_level,
    estimate_asymmetry,
    estimate_jumpiness,
    estimate_persistence,
)
from volcaster.tools.simulation import simulate_gbm_ohlc, simulate_gbm_returns
from volcaster.artifact_store import ArtifactStore
from volcaster.agents.literature_regime import LiteratureRegimeAgent


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def aapl_data():
    return fetch_daily_ohlcv("AAPL", "2020-01-01", "2025-12-31")


@pytest.fixture(scope="module")
def aapl_returns(aapl_data):
    return compute_log_returns(aapl_data.get("Adj Close", aapl_data["Close"]))


@pytest.fixture(scope="module")
def aapl_gk(aapl_data):
    return garman_klass_variance(
        aapl_data["Open"], aapl_data["High"],
        aapl_data["Low"], aapl_data["Close"]
    )


@pytest.fixture(scope="module")
def iid_returns():
    """iid Normal returns — NO clustering, NO asymmetry, thin tails."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-01", periods=1000)
    r = pd.Series(rng.normal(0, 0.01, size=1000), index=dates)
    return r


@pytest.fixture(scope="module")
def clustered_returns():
    """Synthetic returns with volatility clustering (GARCH-like).

    Generate returns where the variance itself is autocorrelated:
    σ²_t = 0.00001 + 0.10·r²_{t-1} + 0.85·σ²_{t-1}
    r_t = σ_t · z_t,  z_t ~ N(0,1)

    This gives α+β = 0.95 (high persistence).
    """
    rng = np.random.default_rng(42)
    T = 1000
    omega, alpha, beta = 1e-5, 0.10, 0.85
    sigma2 = np.zeros(T)
    r = np.zeros(T)
    sigma2[0] = omega / (1 - alpha - beta)  # unconditional variance

    for t in range(1, T):
        sigma2[t] = omega + alpha * r[t - 1] ** 2 + beta * sigma2[t - 1]
        r[t] = np.sqrt(sigma2[t]) * rng.standard_normal()

    dates = pd.bdate_range("2020-01-01", periods=T)
    return pd.Series(r, index=dates)


# ═══════════════════════════════════════════════════════════════════════════════
# Test 1: PERSISTENCE detection (GARCH1986, PG2003)
# ═══════════════════════════════════════════════════════════════════════════════

class TestPersistence:
    """GARCH1986: equity returns exhibit volatility clustering."""

    def test_aapl_has_clustering(self, aapl_returns):
        """AAPL should show significant volatility clustering.

        Ljung-Box test on r² should reject H₀ (no autocorrelation)
        at any reasonable significance level.
        """
        result = estimate_persistence(aapl_returns)
        assert result["ljung_box_pvalue"] < 0.01, (
            f"LB p-value = {result['ljung_box_pvalue']:.4f}. "
            "Equity returns always show volatility clustering (GARCH1986)."
        )

    def test_aapl_positive_autocorrelation(self, aapl_returns):
        """ρ₁(r²) > 0 for any asset with volatility clustering."""
        result = estimate_persistence(aapl_returns)
        assert result["rho1_sq"] > 0.05, (
            f"ρ₁(r²) = {result['rho1_sq']:.4f}. "
            "Should be positive for equity data."
        )

    def test_aapl_classified_high_persistence(self, aapl_returns):
        """Most equities have medium-to-high persistence."""
        result = estimate_persistence(aapl_returns)
        assert result["persistence"] in (Persistence.MEDIUM, Persistence.HIGH), (
            f"AAPL persistence = {result['persistence'].value}. "
            "Equity data typically shows medium-to-high persistence."
        )

    def test_iid_no_clustering(self, iid_returns):
        """iid Normal returns should show NO volatility clustering.

        ρ₁(r²) ≈ 0 (within sampling noise), LB test should NOT reject.
        """
        result = estimate_persistence(iid_returns)
        assert abs(result["rho1_sq"]) < 0.10, (
            f"ρ₁(r²) = {result['rho1_sq']:.4f} for iid returns. "
            "Should be near zero."
        )

    def test_clustered_high_persistence(self, clustered_returns):
        """Synthetic GARCH(α=0.10, β=0.85) should detect significant persistence.

        True α+β = 0.95. Theoretical ρ₁(ε²) from Bollerslev (1986):

          ρ₁(ε²) = α(1 − β² − αβ) / (1 − β² − 2αβ)

        For α=0.10, β=0.85: ρ₁ = 0.10×(1−0.7225−0.085)/(1−0.7225−0.17)
                            = 0.01925/0.1075 ≈ 0.179

        Reference: lbelzile.github.io/timeseRies — exact ACF formula for
        GARCH(1,1) squared residuals with geometric decay ρ_h = (α+β)^{h-1}·ρ₁.

        With T=1000, sample ρ₁ has estimation noise ≈ 1/√T ≈ 0.03.
        So observed ρ₁ ∈ [0.15, 0.21] is consistent with theory.

        Key assertions:
          1. ρ₁(r²) > 0 (clustering detected)
          2. Ljung-Box rejects (statistically significant)
          3. Classification is at least MEDIUM
        """
        result = estimate_persistence(clustered_returns)

        # Theoretical ρ₁ ≈ 0.179, finite-sample noise ≈ 0.03
        alpha, beta = 0.10, 0.85
        rho1_theoretical = alpha * (1 - beta**2 - alpha*beta) / (1 - beta**2 - 2*alpha*beta)
        assert result["rho1_sq"] > rho1_theoretical * 0.5, (
            f"ρ₁(r²) = {result['rho1_sq']:.4f}, "
            f"theoretical = {rho1_theoretical:.4f}. "
            "Bollerslev (1986): ρ₁ = α(1-β²-αβ)/(1-β²-2αβ)"
        )

        # Ljung-Box must reject — clustering is present
        assert result["ljung_box_pvalue"] < 0.01, (
            f"LB p-value = {result['ljung_box_pvalue']:.4f}. "
            "Must reject H₀ of no autocorrelation for GARCH process."
        )

        # At least MEDIUM persistence
        assert result["persistence"] in (Persistence.MEDIUM, Persistence.HIGH), (
            f"Persistence = {result['persistence'].value}. "
            "α+β = 0.95 → at least MEDIUM persistence."
        )

    def test_half_life_reasonable(self, aapl_returns):
        """Half-life should be > 0 for persistent processes."""
        result = estimate_persistence(aapl_returns)
        assert result["half_life_approx"] > 0, "Half-life must be positive"


# ═══════════════════════════════════════════════════════════════════════════════
# Test 2: ASYMMETRY / leverage effect (Black1976, GJR1993)
# ═══════════════════════════════════════════════════════════════════════════════

class TestAsymmetry:
    """GJR1993: leverage effect in equity returns."""

    def test_aapl_negative_return_var_corr(self, aapl_returns, aapl_gk):
        """corr(r_t, σ²_{t+1}) < 0 for equities (leverage effect).

        Black (1976): "Why does a drop in the value of a firm's stock
        cause its volatility to go up?"
        """
        result = estimate_asymmetry(aapl_returns, aapl_gk)
        assert result["return_var_corr"] < 0, (
            f"corr(r, σ²) = {result['return_var_corr']:.4f}. "
            "Should be negative for equities (Black 1976 leverage effect)."
        )

    def test_aapl_gjr_ratio_above_one(self, aapl_returns, aapl_gk):
        """GJR ratio (β_neg / β_pos) > 1: negative returns have larger
        impact on future variance than positive returns.

        GJR1993: σ²_{t+1} = ω + α·ε² + γ·ε²·I(ε<0) + β·σ²
        If γ > 0, negative shocks increase vol more.
        """
        result = estimate_asymmetry(aapl_returns, aapl_gk)
        assert result["gjr_ratio"] > 1.0, (
            f"GJR ratio = {result['gjr_ratio']:.3f}. "
            "Should be > 1 for equities (GJR1993)."
        )

    def test_aapl_asymmetry_detected(self, aapl_returns, aapl_gk):
        """AAPL should be classified as MILD or STRONG asymmetry."""
        result = estimate_asymmetry(aapl_returns, aapl_gk)
        assert result["asymmetry"] in (Asymmetry.MILD, Asymmetry.STRONG), (
            f"Asymmetry = {result['asymmetry'].value}. "
            "Equities typically show mild-to-strong leverage effect."
        )

    def test_iid_no_asymmetry(self, iid_returns):
        """iid returns should show no leverage effect."""
        # Create a fake variance proxy (just r² lagged)
        var_proxy = (iid_returns ** 2).rolling(5).mean()
        result = estimate_asymmetry(iid_returns, var_proxy)
        # For iid, the correlation should be near zero
        assert abs(result["return_var_corr"]) < 0.15, (
            f"corr(r, σ²) = {result['return_var_corr']:.4f} for iid. "
            "Should be near zero."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 3: JUMPINESS / fat tails
# ═══════════════════════════════════════════════════════════════════════════════

class TestJumpiness:
    """ABDL2003: fat tails are universal in financial returns."""

    def test_aapl_fat_tails(self, aapl_returns):
        """Equity returns have excess kurtosis > 0 (heavier than Normal).

        This is one of the most documented stylized facts in finance.
        Typical excess kurtosis for daily equity returns: 3-15.
        """
        result = estimate_jumpiness(aapl_returns)
        assert result["excess_kurtosis"] > 1.0, (
            f"Excess kurtosis = {result['excess_kurtosis']:.2f}. "
            "Equity returns are always fat-tailed."
        )

    def test_aapl_tail_fraction_exceeds_normal(self, aapl_returns):
        """Fraction of |r| > 3σ should exceed Normal expectation (0.27%).

        Fat tails mean more extreme events than Gaussian predicts.
        """
        result = estimate_jumpiness(aapl_returns)
        assert result["tail_fraction_3sigma"] > result["normal_expected_3sigma"], (
            f"Tail fraction = {result['tail_fraction_3sigma']:.4f}, "
            f"Normal = {result['normal_expected_3sigma']:.4f}. "
            "Equity tails should be heavier than Normal."
        )

    def test_aapl_negative_skew(self, aapl_returns):
        """Equity returns typically have slight negative skewness."""
        result = estimate_jumpiness(aapl_returns)
        assert result["skewness"] < 0.5, (
            f"Skewness = {result['skewness']:.3f}. "
            "Equities rarely have strong positive skew."
        )

    def test_iid_normal_calm(self, iid_returns):
        """iid Normal returns should be classified as CALM or NORMAL."""
        result = estimate_jumpiness(iid_returns)
        assert result["jumpiness"] in (Jumpiness.CALM, Jumpiness.NORMAL), (
            f"Jumpiness = {result['jumpiness'].value} for iid Normal. "
            "Should not be classified as JUMPY."
        )
        # Excess kurtosis should be near 0 for Normal
        assert abs(result["excess_kurtosis"]) < 1.5, (
            f"Excess kurtosis = {result['excess_kurtosis']:.2f} for iid Normal. "
            "Should be near 0."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 4: VOL LEVEL classification
# ═══════════════════════════════════════════════════════════════════════════════

class TestVolLevel:
    """PG2003: current vol level is context for model selection."""

    def test_vol_level_valid(self, aapl_gk):
        result = classify_vol_level(aapl_gk)
        assert result["vol_level"] in (VolLevel.LOW, VolLevel.NORMAL, VolLevel.HIGH)
        assert 0 <= result["percentile_rank"] <= 100

    def test_annualized_vol_reasonable(self, aapl_gk):
        """AAPL annualized vol should be 10-60% (realistic for equities)."""
        result = classify_vol_level(aapl_gk)
        assert 0.10 < result["annualized_vol_recent"] < 0.60, (
            f"Ann vol = {result['annualized_vol_recent']:.2%}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 5: FULL REGIME PROFILE
# ═══════════════════════════════════════════════════════════════════════════════

class TestRegimeProfile:
    """Complete regime profile for AAPL."""

    def test_profile_all_fields(self, aapl_returns, aapl_gk):
        profile = build_regime_profile(aapl_returns, aapl_gk, "AAPL")
        assert "persistence" in profile
        assert "asymmetry" in profile
        assert "jumpiness" in profile
        assert "vol_level" in profile
        assert profile["ticker"] == "AAPL"

    def test_profile_consistent(self, aapl_returns, aapl_gk):
        """All sub-components should return valid enum values."""
        profile = build_regime_profile(aapl_returns, aapl_gk, "AAPL")
        assert isinstance(profile["persistence"]["persistence"], Persistence)
        assert isinstance(profile["asymmetry"]["asymmetry"], Asymmetry)
        assert isinstance(profile["jumpiness"]["jumpiness"], Jumpiness)
        assert isinstance(profile["vol_level"]["vol_level"], VolLevel)


# ═══════════════════════════════════════════════════════════════════════════════
# Test 6: LITERATURE-REGIME AGENT (HL2005: baselines always included)
# ═══════════════════════════════════════════════════════════════════════════════

class TestLiteratureRegimeAgent:
    """Agent-level tests: regime → recommendations pipeline."""

    def test_agent_always_recommends_baselines(self, tmp_path, aapl_data):
        """HL2005: GARCH(1,1) and EWMA must ALWAYS be in recommendations.

        'Does anything beat a GARCH(1,1)?' — the answer is 'sometimes',
        but you must include it to find out.
        """
        store = ArtifactStore(base_dir=str(tmp_path))
        run_id = store.new_run()

        from volcaster.tools.vol_tools import build_all_variance_targets
        targets = build_all_variance_targets(aapl_data)

        ohlcv_ref = store.save_dataframe(run_id, "ohlcv", aapl_data)
        targets_ref = store.save_dataframe(run_id, "variance_targets", targets)

        agent = LiteratureRegimeAgent(store)
        request = ForecastRequest(
            ticker="AAPL", start_date="2020-01-01", end_date="2025-12-31"
        )
        result = agent.run(run_id, request, ohlcv_ref, targets_ref)

        assert result.status.value == "success", f"Failed: {result.errors}"

        recommended = result.metadata["recommended_families"]
        assert "ewma" in recommended, "HL2005: EWMA baseline must be recommended"
        assert "garch" in recommended, "HL2005: GARCH(1,1) must be recommended"
        assert "hist_avg" in recommended, "HL2005: historical average must be recommended"

    def test_agent_detects_asymmetry_for_equity(self, tmp_path, aapl_data):
        """Equities should trigger asymmetric model recommendations."""
        store = ArtifactStore(base_dir=str(tmp_path))
        run_id = store.new_run()

        from volcaster.tools.vol_tools import build_all_variance_targets
        targets = build_all_variance_targets(aapl_data)

        ohlcv_ref = store.save_dataframe(run_id, "ohlcv", aapl_data)
        targets_ref = store.save_dataframe(run_id, "variance_targets", targets)

        agent = LiteratureRegimeAgent(store)
        request = ForecastRequest(
            ticker="AAPL", start_date="2020-01-01", end_date="2025-12-31"
        )
        result = agent.run(run_id, request, ohlcv_ref, targets_ref)

        recommended = result.metadata["recommended_families"]
        asymmetry = result.metadata["asymmetry"]

        # AAPL should show asymmetry → GJR recommended
        if asymmetry in ("mild", "strong"):
            assert "gjr" in recommended, (
                f"Asymmetry = {asymmetry} but GJR not recommended. "
                "GJR1993: leverage effect demands asymmetric models."
            )

    def test_agent_produces_rationale(self, tmp_path, aapl_data):
        """Every recommendation must have paper-backed rationale."""
        store = ArtifactStore(base_dir=str(tmp_path))
        run_id = store.new_run()

        from volcaster.tools.vol_tools import build_all_variance_targets
        targets = build_all_variance_targets(aapl_data)

        ohlcv_ref = store.save_dataframe(run_id, "ohlcv", aapl_data)
        targets_ref = store.save_dataframe(run_id, "variance_targets", targets)

        agent = LiteratureRegimeAgent(store)
        request = ForecastRequest(
            ticker="AAPL", start_date="2020-01-01", end_date="2025-12-31"
        )
        result = agent.run(run_id, request, ohlcv_ref, targets_ref)

        rationale = result.metadata["rationale"]
        assert len(rationale) >= 2, "Must have at least 2 rationale items"
        # Every rationale should cite a paper
        for r in rationale:
            has_paper = any(
                paper in r
                for paper in ["HL2005", "PG2003", "GJR1993", "EGARCH1991", "CORSI2009"]
            )
            assert has_paper, f"Rationale without paper citation: '{r}'"
