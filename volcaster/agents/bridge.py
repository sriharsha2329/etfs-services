"""Bridge Agent — orchestrates the full volatility forecasting pipeline.

Derived from:
  PG2003: The forecasting problem requires proper sequencing of
    data preparation → regime classification → model fitting →
    evaluation → decision. Each step depends on the previous.

  HL2005: Every run must include baselines (EWMA, hist_avg, GARCH).
    The pipeline ensures this by design — model set is fixed.

  PATTON2011: Evaluation must use QLIKE as primary metric, with
    consistent proxy across all models.

Pipeline stages:
  1. data_target    — Fetch OHLCV, build variance targets
  2. regime         — Classify regime, recommend model families
  3. rolling_eval   — Rolling out-of-sample forecasts for all models
  4. evaluation     — QLIKE ranking, DM tests, Model Confidence Set
  5. decision       — Champion/fallback/ensemble selection

The Bridge does NOT contain model logic — it delegates to agents and
tools. Its job is sequencing, error handling, and state management.
"""

import time
from datetime import datetime, timezone

from volcaster.artifact_store import ArtifactStore
from volcaster.contracts import (
    AgentResult,
    DecisionReport,
    EvaluationReport,
    ForecastRequest,
    RunState,
    RunStatus,
)
from volcaster.tools.data_tools import compute_log_returns, fetch_daily_ohlcv
from volcaster.tools.vol_tools import garman_klass_variance
from volcaster.tools.regime_tools import build_regime_profile
from volcaster.tools.forecast_engine import rolling_forecast_all
from volcaster.tools.eval_tools import (
    compute_losses,
    diebold_mariano_test,
    model_confidence_set,
    rank_models,
)
from volcaster.agents.decision_ensemble import make_decision


def run_pipeline(
    request: ForecastRequest,
    store: ArtifactStore | None = None,
    model_ids: list[str] | None = None,
    train_window: int = 500,
    step_size: int = 5,
) -> RunState:
    """Execute the full volatility forecasting pipeline.

    Derived from PG2003, HL2005, PATTON2011.

    Stages:
    1. Data & targets (ABDL2003, PATTON2011)
    2. Regime classification (PG2003, GJR1993)
    3. Rolling forecasts for all models (PG2003, GW2006)
    4. Evaluation: QLIKE ranking, DM tests, MCS (PATTON2011, GW2006, MCS2011)
    5. Decision: champion, fallback, ensembles (HL2005, Timmermann 2006)

    Returns RunState with all agent results and artifacts.
    """
    if store is None:
        store = ArtifactStore()

    run_id = store.new_run()
    now = datetime.now(timezone.utc).isoformat()

    state = RunState(
        run_id=run_id,
        request=request,
        stage="init",
        created_at=now,
        updated_at=now,
    )

    if model_ids is None:
        model_ids = [
            "garch", "gjr", "egarch",
            "har_rv", "har_log_rv",
            "ewma", "hist_avg",
        ]

    # ─── Stage 1: Data & Targets ───────────────────────────────────────
    state.stage = "data_target"
    t0 = time.time()

    try:
        ohlcv = fetch_daily_ohlcv(request.ticker, request.start_date, request.end_date)
    except Exception as e:
        state.agent_results["data_target"] = AgentResult(
            agent_name="data_target",
            status=RunStatus.FAILED,
            errors=[f"Data fetch failed: {e}"],
            elapsed_seconds=time.time() - t0,
        )
        state.stage = "failed"
        return state

    adj_close = ohlcv.get("Adj Close", ohlcv["Close"])
    returns = compute_log_returns(adj_close).dropna()
    gk = garman_klass_variance(
        ohlcv["Open"], ohlcv["High"], ohlcv["Low"], ohlcv["Close"]
    ).dropna()

    # Align returns and GK variance
    common_idx = returns.index.intersection(gk.index)
    returns = returns.loc[common_idx]
    gk = gk.loc[common_idx]

    # Save data artifacts
    ohlcv_ref = store.save_dataframe(run_id, "ohlcv", ohlcv)

    state.agent_results["data_target"] = AgentResult(
        agent_name="data_target",
        status=RunStatus.SUCCESS,
        artifact_refs=[ohlcv_ref],
        metadata={
            "ticker": request.ticker,
            "n_days": len(returns),
            "annualized_vol": float(gk.mean() * 252) ** 0.5,
        },
        elapsed_seconds=time.time() - t0,
    )

    # ─── Stage 2: Regime Classification ────────────────────────────────
    state.stage = "regime"
    t0 = time.time()

    try:
        regime_profile = build_regime_profile(returns, gk, request.ticker)
        regime_ref = store.save_json(run_id, "regime_profile", regime_profile)

        state.agent_results["regime"] = AgentResult(
            agent_name="regime",
            status=RunStatus.SUCCESS,
            artifact_refs=[regime_ref],
            metadata={
                "persistence": regime_profile["persistence"]["persistence"].value,
                "asymmetry": regime_profile["asymmetry"]["asymmetry"].value,
                "jumpiness": regime_profile["jumpiness"]["jumpiness"].value,
                "vol_level": regime_profile["vol_level"]["vol_level"].value,
            },
            elapsed_seconds=time.time() - t0,
        )
    except Exception as e:
        state.agent_results["regime"] = AgentResult(
            agent_name="regime",
            status=RunStatus.PARTIAL,
            errors=[f"Regime classification failed: {e}"],
            elapsed_seconds=time.time() - t0,
        )

    # ─── Stage 3: Rolling Forecasts ────────────────────────────────────
    state.stage = "rolling_forecasts"
    t0 = time.time()

    r_arr = returns.values
    gk_arr = gk.values

    if len(r_arr) < train_window + 50:
        state.agent_results["rolling_forecasts"] = AgentResult(
            agent_name="rolling_forecasts",
            status=RunStatus.FAILED,
            errors=[f"Not enough data: {len(r_arr)} days, need {train_window + 50}"],
            elapsed_seconds=time.time() - t0,
        )
        state.stage = "failed"
        return state

    rolling_results = rolling_forecast_all(
        r_arr, gk_arr,
        model_ids=model_ids,
        train_window=train_window,
        step_size=step_size,
    )

    # Filter to models that produced valid forecasts
    valid_models = {
        mid: rr for mid, rr in rolling_results.items()
        if len(rr.forecasts) > 0
    }

    state.agent_results["rolling_forecasts"] = AgentResult(
        agent_name="rolling_forecasts",
        status=RunStatus.SUCCESS if len(valid_models) >= 2 else RunStatus.PARTIAL,
        metadata={
            "models_attempted": list(rolling_results.keys()),
            "models_valid": list(valid_models.keys()),
            "convergence_rates": {
                mid: rr.convergence_rate for mid, rr in rolling_results.items()
            },
            "n_forecast_windows": {
                mid: rr.n_windows for mid, rr in rolling_results.items()
            },
        },
        elapsed_seconds=time.time() - t0,
    )

    if len(valid_models) < 2:
        state.stage = "failed"
        return state

    # ─── Stage 4: Evaluation ───────────────────────────────────────────
    state.stage = "evaluation"
    t0 = time.time()

    # Use the first valid model's realized values (all should be aligned)
    first_valid = next(iter(valid_models.values()))
    realized = first_valid.realized
    forecast_dict = {mid: rr.forecasts for mid, rr in valid_models.items()}

    # PATTON2011: QLIKE ranking
    rankings = rank_models(realized, forecast_dict, loss_fn="qlike")

    # MCS2011: Model Confidence Set
    mcs = model_confidence_set(realized, forecast_dict, confidence_level=0.10)

    # GW2006: Pairwise DM tests (top pairs)
    dm_tests = []
    ranked_ids = [r["model_id"] for r in rankings]
    if len(ranked_ids) >= 2:
        # Test best vs each other
        best_id = ranked_ids[0]
        for other_id in ranked_ids[1:]:
            dm = diebold_mariano_test(
                realized,
                forecast_dict[best_id],
                forecast_dict[other_id],
                model_a=best_id,
                model_b=other_id,
                loss_fn="qlike",
            )
            dm_tests.append({
                "model_a": best_id,
                "model_b": other_id,
                "dm_stat": dm.dm_statistic,
                "p_value": dm.p_value,
                "preferred": dm.preferred,
            })

    eval_report = EvaluationReport(
        primary_metric="qlike",
        rankings=rankings,
        survivor_set=mcs.survivors,
        dominated=mcs.eliminated,
        dm_tests=dm_tests,
    )

    eval_ref = store.save_json(run_id, "evaluation_report", {
        "rankings": rankings,
        "mcs_survivors": mcs.survivors,
        "mcs_eliminated": mcs.eliminated,
        "dm_tests": dm_tests,
    })

    state.agent_results["evaluation"] = AgentResult(
        agent_name="evaluation",
        status=RunStatus.SUCCESS,
        artifact_refs=[eval_ref],
        metadata={
            "n_models_evaluated": len(forecast_dict),
            "mcs_survivors": mcs.survivors,
            "best_model": rankings[0]["model_id"] if rankings else None,
            "best_qlike": rankings[0]["qlike"] if rankings else None,
        },
        elapsed_seconds=time.time() - t0,
    )

    # ─── Stage 5: Decision ─────────────────────────────────────────────
    state.stage = "decision"
    t0 = time.time()

    decision = make_decision(realized, forecast_dict)

    decision_ref = store.save_json(run_id, "decision_report", {
        "champion": decision.champion,
        "fallback": decision.fallback,
        "ensemble_equal": decision.ensemble_equal,
        "ensemble_weighted": decision.ensemble_weighted,
        "recommendation": decision.recommendation,
        "reason": decision.reason,
    })

    state.agent_results["decision"] = AgentResult(
        agent_name="decision",
        status=RunStatus.SUCCESS,
        artifact_refs=[decision_ref],
        metadata={
            "champion": decision.champion.get("model_id"),
            "recommendation": decision.recommendation,
            "reason": decision.reason,
        },
        elapsed_seconds=time.time() - t0,
    )

    state.stage = "complete"
    state.updated_at = datetime.now(timezone.utc).isoformat()

    return state
