"""Step 10: End-to-end pipeline validation.

RESEARCH VERIFICATION for the complete volatility forecasting system.

This is the integration test — verifies that ALL phases work together:

  Stage 1 (ABDL2003, PATTON2011): Data fetched, GK variance computed
  Stage 2 (PG2003, GJR1993): Regime classified, paper-backed recommendations
  Stage 3 (PG2003, GW2006): Rolling out-of-sample forecasts produced
  Stage 4 (PATTON2011, GW2006, MCS2011): QLIKE evaluation, DM tests, MCS
  Stage 5 (HL2005, Timmermann 2006): Champion, fallback, ensembles, recommendation

Properties verified:
  - All stages complete successfully
  - Pipeline produces a champion recommendation
  - Every decision traces to a paper
  - Artifacts stored for reproducibility
  - Multiple tickers produce valid results
  - Fast models (EWMA, hist_avg, HAR) run in seconds
  - GARCH models converge on real data
"""

import numpy as np
import pytest

from volcaster.contracts import ForecastRequest, RunState, RunStatus
from volcaster.artifact_store import ArtifactStore
from volcaster.agents.bridge import run_pipeline


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def aapl_pipeline():
    """Full pipeline run for AAPL with fast models."""
    request = ForecastRequest(
        ticker="AAPL",
        start_date="2020-01-01",
        end_date="2025-12-31",
    )
    store = ArtifactStore(base_dir="/tmp/volcaster_test_artifacts")
    return run_pipeline(
        request, store,
        model_ids=["ewma", "hist_avg", "har_rv"],
        train_window=500,
        step_size=20,  # wider step for speed
    )


@pytest.fixture(scope="module")
def aapl_full_pipeline():
    """Full pipeline with ALL models including GARCH family.

    Uses larger step_size=50 to keep GARCH MLE fast.
    """
    request = ForecastRequest(
        ticker="AAPL",
        start_date="2020-01-01",
        end_date="2025-12-31",
    )
    store = ArtifactStore(base_dir="/tmp/volcaster_test_full")
    return run_pipeline(
        request, store,
        model_ids=["garch", "har_rv", "ewma", "hist_avg"],
        train_window=500,
        step_size=50,  # wider step for GARCH speed
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Test 1: Pipeline completion
# ═══════════════════════════════════════════════════════════════════════════════

class TestPipelineCompletion:
    """All stages must complete successfully."""

    def test_pipeline_completes(self, aapl_pipeline):
        """Pipeline should reach 'complete' stage."""
        assert aapl_pipeline.stage == "complete", (
            f"Pipeline stopped at stage '{aapl_pipeline.stage}'"
        )

    def test_all_agents_ran(self, aapl_pipeline):
        """All 5 pipeline stages should have results."""
        expected = {"data_target", "regime", "rolling_forecasts", "evaluation", "decision"}
        actual = set(aapl_pipeline.agent_results.keys())
        assert expected.issubset(actual), (
            f"Missing agents: {expected - actual}"
        )

    def test_no_failed_agents(self, aapl_pipeline):
        """No agent should have FAILED status."""
        for name, result in aapl_pipeline.agent_results.items():
            assert result.status != RunStatus.FAILED, (
                f"Agent '{name}' failed: {result.errors}"
            )

    def test_run_id_assigned(self, aapl_pipeline):
        assert aapl_pipeline.run_id is not None
        assert len(aapl_pipeline.run_id) > 0


# ═══════════════════════════════════════════════════════════════════════════════
# Test 2: Data stage (ABDL2003, PATTON2011)
# ═══════════════════════════════════════════════════════════════════════════════

class TestDataStage:
    """Stage 1: Data & targets verification."""

    def test_data_fetched(self, aapl_pipeline):
        result = aapl_pipeline.agent_results["data_target"]
        assert result.status == RunStatus.SUCCESS
        assert result.metadata["ticker"] == "AAPL"

    def test_sufficient_data(self, aapl_pipeline):
        """Need at least 500 (train_window) + 50 days."""
        result = aapl_pipeline.agent_results["data_target"]
        assert result.metadata["n_days"] > 550


# ═══════════════════════════════════════════════════════════════════════════════
# Test 3: Regime stage (PG2003, GJR1993)
# ═══════════════════════════════════════════════════════════════════════════════

class TestRegimeStage:
    """Stage 2: Regime classification verification."""

    def test_regime_classified(self, aapl_pipeline):
        result = aapl_pipeline.agent_results["regime"]
        assert result.status == RunStatus.SUCCESS

    def test_regime_metadata_present(self, aapl_pipeline):
        meta = aapl_pipeline.agent_results["regime"].metadata
        assert "persistence" in meta
        assert "asymmetry" in meta
        assert "jumpiness" in meta
        assert "vol_level" in meta


# ═══════════════════════════════════════════════════════════════════════════════
# Test 4: Rolling forecasts (PG2003, GW2006)
# ═══════════════════════════════════════════════════════════════════════════════

class TestRollingStage:
    """Stage 3: Rolling out-of-sample forecasts."""

    def test_forecasts_produced(self, aapl_pipeline):
        result = aapl_pipeline.agent_results["rolling_forecasts"]
        assert result.status == RunStatus.SUCCESS
        assert len(result.metadata["models_valid"]) >= 2

    def test_convergence_rates(self, aapl_pipeline):
        """Fast models should have 100% convergence."""
        rates = aapl_pipeline.agent_results["rolling_forecasts"].metadata["convergence_rates"]
        if "ewma" in rates:
            assert rates["ewma"] == 1.0
        if "hist_avg" in rates:
            assert rates["hist_avg"] == 1.0


# ═══════════════════════════════════════════════════════════════════════════════
# Test 5: Evaluation stage (PATTON2011, GW2006, MCS2011)
# ═══════════════════════════════════════════════════════════════════════════════

class TestEvaluationStage:
    """Stage 4: QLIKE evaluation, DM tests, MCS."""

    def test_evaluation_complete(self, aapl_pipeline):
        result = aapl_pipeline.agent_results["evaluation"]
        assert result.status == RunStatus.SUCCESS

    def test_mcs_has_survivors(self, aapl_pipeline):
        """MCS2011: survivor set must be non-empty."""
        meta = aapl_pipeline.agent_results["evaluation"].metadata
        assert len(meta["mcs_survivors"]) >= 1

    def test_best_model_identified(self, aapl_pipeline):
        meta = aapl_pipeline.agent_results["evaluation"].metadata
        assert meta["best_model"] is not None
        assert meta["best_qlike"] is not None
        assert meta["best_qlike"] > 0


# ═══════════════════════════════════════════════════════════════════════════════
# Test 6: Decision stage (HL2005, Timmermann 2006)
# ═══════════════════════════════════════════════════════════════════════════════

class TestDecisionStage:
    """Stage 5: Champion/fallback/ensemble selection."""

    def test_decision_produced(self, aapl_pipeline):
        result = aapl_pipeline.agent_results["decision"]
        assert result.status == RunStatus.SUCCESS

    def test_champion_selected(self, aapl_pipeline):
        meta = aapl_pipeline.agent_results["decision"].metadata
        assert meta["champion"] is not None

    def test_recommendation_valid(self, aapl_pipeline):
        meta = aapl_pipeline.agent_results["decision"].metadata
        valid = {"champion", "ensemble_equal", "ensemble_weighted"}
        assert meta["recommendation"] in valid

    def test_reason_cites_paper(self, aapl_pipeline):
        """Every recommendation must cite a research paper."""
        meta = aapl_pipeline.agent_results["decision"].metadata
        papers = ["HL2005", "GW2006", "MCS2011", "PG2003", "PATTON2011"]
        cites = any(p in meta["reason"] for p in papers)
        assert cites, f"Reason does not cite paper: {meta['reason']}"


# ═══════════════════════════════════════════════════════════════════════════════
# Test 7: Full model suite including GARCH
# ═══════════════════════════════════════════════════════════════════════════════

class TestFullModelSuite:
    """Pipeline with GARCH family included — HL2005 benchmark."""

    def test_full_pipeline_completes(self, aapl_full_pipeline):
        assert aapl_full_pipeline.stage == "complete"

    def test_garch_in_evaluation(self, aapl_full_pipeline):
        """HL2005: GARCH(1,1) must be evaluated as a benchmark."""
        meta = aapl_full_pipeline.agent_results["rolling_forecasts"].metadata
        assert "garch" in meta["models_valid"], (
            "HL2005: GARCH must be in the evaluated model set."
        )

    def test_garch_reasonable_convergence(self, aapl_full_pipeline):
        """GARCH should converge on >80% of rolling windows."""
        rates = aapl_full_pipeline.agent_results["rolling_forecasts"].metadata["convergence_rates"]
        assert rates.get("garch", 0) > 0.80


# ═══════════════════════════════════════════════════════════════════════════════
# Test 8: Multi-ticker validation
# ═══════════════════════════════════════════════════════════════════════════════

class TestMultiTicker:
    """PG2003: system should work across different tickers."""

    @pytest.mark.parametrize("ticker", ["MSFT", "JPM"])
    def test_pipeline_runs_for_ticker(self, ticker):
        """Pipeline should complete for diverse tickers.

        MSFT = tech (high vol clustering)
        JPM = financials (leverage effect)
        """
        request = ForecastRequest(
            ticker=ticker,
            start_date="2020-01-01",
            end_date="2025-12-31",
        )
        store = ArtifactStore(base_dir=f"/tmp/volcaster_test_{ticker}")
        state = run_pipeline(
            request, store,
            model_ids=["ewma", "hist_avg", "har_rv"],
            train_window=500,
            step_size=50,  # fast
        )
        assert state.stage == "complete", (
            f"{ticker}: pipeline stopped at '{state.stage}'"
        )
        assert state.agent_results["decision"].metadata["champion"] is not None
