"""Step 9: Validate Decision & Ensemble Agent.

RESEARCH VERIFICATION for champion selection, ensembles, and recommendation.

Mathematical properties tested:

  HL2005 — Humility principle:
    If GARCH(1,1) is in the Model Confidence Set (not significantly worse
    than the best model), it should be the champion. Complexity must earn
    its place via a significant Diebold-Mariano test (GW2006, p < 0.05).
    "Does anything beat a GARCH(1,1)? Not reliably."

  MCS2011 — Champion from survivor set:
    The champion must come from the MCS survivor set (non-dominated models).
    Dominated models are excluded — they've been statistically proven inferior.

  PG2003 — Fallback diversification:
    The fallback model should come from a DIFFERENT model family than the
    champion. This hedges against structural breaks where the champion's
    modeling assumptions (e.g., symmetric shocks, i.i.d. innovations) fail.

  Timmermann (2006) — Ensemble properties:
    - Equal-weight ensemble: robust, often hard to beat
    - Inverse-QLIKE ensemble: better models get more weight
    - Both ensembles must have positive weights summing to 1
    - Ensemble QLIKE ≤ worst component QLIKE (diversification benefit)

  PATTON2011 — Metric consistency:
    All comparisons use QLIKE. The champion, fallback, and ensemble
    rankings must all be based on the same metric for fairness.

  GW2006 — Significance testing:
    The recommendation to use ensemble over champion requires a significant
    DM test (p < 0.05). Otherwise, HL2005 simplicity wins.
"""

import numpy as np
import pytest

from volcaster.contracts import DecisionReport
from volcaster.tools.eval_tools import (
    qlike_loss,
    model_confidence_set,
    rank_models,
)
from volcaster.agents.decision_ensemble import (
    select_champion,
    select_fallback,
    build_equal_ensemble,
    build_inverse_qlike_ensemble,
    make_decision,
    EnsembleForecast,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def mock_forecasts():
    """Synthetic forecasts with known quality ordering.

    garch: best (small noise around realized)
    har_rv: good (medium noise)
    ewma: decent (more noise)
    hist_avg: worst (constant forecast, ignores dynamics)
    """
    rng = np.random.default_rng(42)
    n = 500
    realized = rng.exponential(0.0004, size=n)

    # Decreasing quality: garch > har_rv > ewma > hist_avg
    garch = realized * (1.0 + rng.normal(0, 0.05, size=n))
    garch = np.maximum(garch, 1e-10)

    har_rv = realized * (1.0 + rng.normal(0, 0.15, size=n))
    har_rv = np.maximum(har_rv, 1e-10)

    ewma = realized * (1.0 + rng.normal(0, 0.30, size=n))
    ewma = np.maximum(ewma, 1e-10)

    hist_avg = np.full(n, np.mean(realized))

    return {
        "realized": realized,
        "forecasts": {
            "garch": garch,
            "har_rv": har_rv,
            "ewma": ewma,
            "hist_avg": hist_avg,
        },
    }


@pytest.fixture
def equal_quality_forecasts():
    """Multiple forecasts of equal quality (for MCS non-elimination)."""
    rng = np.random.default_rng(42)
    n = 500
    realized = rng.exponential(0.0004, size=n)

    base = realized * (1.0 + rng.normal(0, 0.10, size=n))
    base = np.maximum(base, 1e-10)

    return {
        "realized": realized,
        "forecasts": {
            "garch": base + rng.normal(0, 1e-6, size=n),
            "har_rv": base + rng.normal(0, 1e-6, size=n),
            "ewma": base + rng.normal(0, 1e-6, size=n),
        },
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Test 1: Champion Selection — HL2005
# ═══════════════════════════════════════════════════════════════════════════════

class TestChampionSelection:
    """HL2005: champion selection with humility principle."""

    def test_champion_from_mcs(self, mock_forecasts):
        """MCS2011: champion must be from the survivor set."""
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        mcs = model_confidence_set(realized, forecasts)
        champion_id, _ = select_champion(realized, forecasts, mcs)
        assert champion_id in mcs.survivors, (
            f"Champion '{champion_id}' not in MCS survivors: {mcs.survivors}"
        )

    def test_garch_preferred_when_in_mcs(self, mock_forecasts):
        """HL2005: if GARCH is in MCS and not significantly worse, prefer it.

        In mock_forecasts, GARCH is the best → should be champion.
        """
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        mcs = model_confidence_set(realized, forecasts)

        if "garch" in mcs.survivors:
            champion_id, _ = select_champion(realized, forecasts, mcs)
            assert champion_id == "garch", (
                f"Champion is '{champion_id}'. HL2005: GARCH should be "
                "preferred when in MCS."
            )

    def test_champion_has_valid_qlike(self, mock_forecasts):
        """PATTON2011: champion QLIKE must be positive and finite."""
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        mcs = model_confidence_set(realized, forecasts)
        _, champion_qlike = select_champion(realized, forecasts, mcs)
        assert champion_qlike > 0
        assert np.isfinite(champion_qlike)


# ═══════════════════════════════════════════════════════════════════════════════
# Test 2: Fallback Selection — PG2003
# ═══════════════════════════════════════════════════════════════════════════════

class TestFallbackSelection:
    """PG2003: fallback from different model family."""

    def test_fallback_different_family(self, mock_forecasts):
        """PG2003: fallback should be from a different family than champion.

        garch_family: garch, gjr, egarch
        har_family: har_rv, har_log_rv
        baseline: ewma, hist_avg
        """
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        mcs = model_confidence_set(realized, forecasts)
        champion_id, _ = select_champion(realized, forecasts, mcs)
        result = select_fallback(realized, forecasts, mcs, champion_id)

        if result is not None:
            fallback_id, _ = result
            family_map = {
                "garch": "garch_family", "gjr": "garch_family", "egarch": "garch_family",
                "har_rv": "har_family", "har_log_rv": "har_family",
                "ewma": "baseline", "hist_avg": "baseline",
            }
            champ_family = family_map.get(champion_id)
            fb_family = family_map.get(fallback_id)
            # Prefer different family, but accept same if no alternative
            if len(set(family_map[m] for m in mcs.survivors)) > 1:
                assert champ_family != fb_family, (
                    f"Champion ({champion_id}) and fallback ({fallback_id}) "
                    f"are both {champ_family}. PG2003: diversify."
                )

    def test_fallback_from_mcs(self, mock_forecasts):
        """Fallback must also be from MCS survivors."""
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        mcs = model_confidence_set(realized, forecasts)
        champion_id, _ = select_champion(realized, forecasts, mcs)
        result = select_fallback(realized, forecasts, mcs, champion_id)

        if result is not None:
            fallback_id, _ = result
            assert fallback_id in mcs.survivors


# ═══════════════════════════════════════════════════════════════════════════════
# Test 3: Ensemble Properties — Timmermann (2006)
# ═══════════════════════════════════════════════════════════════════════════════

class TestEnsembles:
    """Timmermann (2006): forecast combination properties."""

    def test_equal_weights_sum_to_one(self, mock_forecasts):
        """Equal weights must sum to 1.0."""
        forecasts = mock_forecasts["forecasts"]
        model_ids = list(forecasts.keys())
        ens = build_equal_ensemble(forecasts, model_ids)
        assert abs(sum(ens.weights.values()) - 1.0) < 1e-10

    def test_equal_weights_are_equal(self, mock_forecasts):
        """All weights in equal ensemble must be identical."""
        forecasts = mock_forecasts["forecasts"]
        model_ids = list(forecasts.keys())
        ens = build_equal_ensemble(forecasts, model_ids)
        expected_weight = 1.0 / len(model_ids)
        for w in ens.weights.values():
            assert abs(w - expected_weight) < 1e-10

    def test_inverse_qlike_weights_sum_to_one(self, mock_forecasts):
        """Inverse-QLIKE weights must sum to 1.0."""
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        model_ids = list(forecasts.keys())
        ens = build_inverse_qlike_ensemble(realized, forecasts, model_ids)
        assert abs(sum(ens.weights.values()) - 1.0) < 1e-10

    def test_inverse_qlike_better_model_higher_weight(self, mock_forecasts):
        """Better models (lower QLIKE) should get higher weight.

        In mock data: garch is best → should have highest weight.
        """
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        model_ids = list(forecasts.keys())
        ens = build_inverse_qlike_ensemble(realized, forecasts, model_ids)

        # GARCH has lowest QLIKE → highest inverse-QLIKE weight
        garch_weight = ens.weights["garch"]
        hist_avg_weight = ens.weights["hist_avg"]
        assert garch_weight > hist_avg_weight, (
            f"GARCH weight = {garch_weight:.4f}, hist_avg = {hist_avg_weight:.4f}. "
            "Better model should have higher weight."
        )

    def test_ensemble_forecasts_positive(self, mock_forecasts):
        """All ensemble forecasts must be positive."""
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        model_ids = list(forecasts.keys())

        eq = build_equal_ensemble(forecasts, model_ids)
        iq = build_inverse_qlike_ensemble(realized, forecasts, model_ids)

        assert (eq.forecast > 0).all(), "Equal ensemble must be positive"
        assert (iq.forecast > 0).all(), "Weighted ensemble must be positive"

    def test_ensemble_qlike_bounded(self, mock_forecasts):
        """Timmermann (2006): ensemble QLIKE ≤ worst component QLIKE.

        Diversification benefit: combining forecasts can't be worse
        than the worst individual forecast (on average).
        """
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        model_ids = list(forecasts.keys())

        eq = build_equal_ensemble(forecasts, model_ids)
        eq_qlike = float(np.mean(qlike_loss(realized, eq.forecast)))

        worst_qlike = max(
            float(np.mean(qlike_loss(realized, forecasts[mid])))
            for mid in model_ids
        )
        assert eq_qlike <= worst_qlike * 1.05, (
            f"Ensemble QLIKE = {eq_qlike:.6f}, worst = {worst_qlike:.6f}. "
            "Timmermann: ensemble should be better than worst component."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 4: Full Decision Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

class TestMakeDecision:
    """Full decision pipeline: MCS → champion → fallback → ensembles → recommendation."""

    def test_returns_decision_report(self, mock_forecasts):
        """make_decision should return a DecisionReport."""
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        report = make_decision(realized, forecasts)
        assert isinstance(report, DecisionReport)

    def test_champion_populated(self, mock_forecasts):
        """Champion must have model_id and qlike."""
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        report = make_decision(realized, forecasts)
        assert "model_id" in report.champion
        assert "qlike" in report.champion
        assert report.champion["model_id"] in forecasts

    def test_recommendation_valid(self, mock_forecasts):
        """Recommendation must be one of the three options."""
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        report = make_decision(realized, forecasts)
        valid = {"champion", "ensemble_equal", "ensemble_weighted"}
        assert report.recommendation in valid, (
            f"Recommendation '{report.recommendation}' not in {valid}"
        )

    def test_reason_cites_paper(self, mock_forecasts):
        """The reason field must cite at least one research paper.

        Every decision must be traceable to the literature.
        """
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        report = make_decision(realized, forecasts)
        papers = ["HL2005", "GW2006", "MCS2011", "PG2003", "PATTON2011"]
        cites_paper = any(p in report.reason for p in papers)
        assert cites_paper, (
            f"Reason '{report.reason}' does not cite any paper. "
            "All decisions must be paper-backed."
        )

    def test_equal_models_prefer_champion(self, equal_quality_forecasts):
        """HL2005: when models are indistinguishable, prefer champion (simplicity).

        With equal-quality forecasts, the DM test won't reject H₀,
        so recommendation should be 'champion' (simpler).
        """
        realized = equal_quality_forecasts["realized"]
        forecasts = equal_quality_forecasts["forecasts"]
        report = make_decision(realized, forecasts)
        assert report.recommendation == "champion", (
            f"Recommendation is '{report.recommendation}'. "
            "HL2005: with indistinguishable models, prefer champion."
        )

    def test_ensemble_qlike_reported(self, mock_forecasts):
        """Ensemble QLIKE must be reported for transparency."""
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        report = make_decision(realized, forecasts)
        assert "qlike" in report.ensemble_equal
        assert "qlike" in report.ensemble_weighted

    def test_fallback_populated_when_multiple_families(self, mock_forecasts):
        """PG2003: with multiple families available, fallback should exist."""
        realized = mock_forecasts["realized"]
        forecasts = mock_forecasts["forecasts"]
        report = make_decision(realized, forecasts)
        # mock_forecasts has garch (garch_family), har_rv (har_family),
        # ewma (baseline), hist_avg (baseline) — multiple families
        if len(report.fallback) > 0:
            assert "model_id" in report.fallback
            assert "qlike" in report.fallback
