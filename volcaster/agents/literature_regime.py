"""Literature & Regime Agent — classifies regime, recommends model families.

Derived from:
  PG2003: "best model" is context-dependent. Forecast performance depends on
    horizon, frequency, proxy, evaluation setup, AND the current regime.
    This agent formalizes the "worked here, failed there" structure of the
    literature into actionable regime → model-family mappings.

  HL2005: GARCH(1,1) is hard to beat in many settings. Do not worship
    complexity. Always include baselines. Only add leverage/jump models
    when the regime diagnostics justify them.

  GJR1993 / EGARCH1991: If asymmetry is detected, plain GARCH and HAR
    are misspecified. Recommend asymmetric models.

  CORSI2009: If persistence is high and multi-horizon, HAR family is
    well-suited (captures daily/weekly/monthly components).

Key design rule (from the spec):
  This agent does NOT declare winners. It only provides priors —
  context-conditional recommendations that the Candidate Model Factory
  uses to build the candidate set.
"""

import time

from volcaster.artifact_store import ArtifactStore
from volcaster.contracts import (
    AgentResult,
    ArtifactRef,
    Asymmetry,
    ForecastRequest,
    Jumpiness,
    ModelFamily,
    Persistence,
    RegimeProfile,
    RunStatus,
    VolLevel,
)
from volcaster.tools.data_tools import compute_log_returns
from volcaster.tools.regime_tools import build_regime_profile
from volcaster.tools.vol_tools import garman_klass_variance


class LiteratureRegimeAgent:
    """Classifies the current regime and recommends model families.

    Does NOT declare winners — only provides paper-backed priors.
    """

    def __init__(self, store: ArtifactStore):
        self.store = store

    def run(
        self,
        run_id: str,
        request: ForecastRequest,
        ohlcv_ref: ArtifactRef,
        targets_ref: ArtifactRef,
    ) -> AgentResult:
        t0 = time.time()

        try:
            ohlcv = self.store.load_dataframe(ohlcv_ref)
            targets = self.store.load_dataframe(targets_ref)
        except Exception as e:
            return AgentResult(
                agent_name="literature_regime",
                status=RunStatus.FAILED,
                errors=[f"Failed to load data: {e}"],
                elapsed_seconds=time.time() - t0,
            )

        # Compute regime profile
        returns = targets["returns"] if "returns" in targets.columns else compute_log_returns(ohlcv["Close"])
        gk = targets["garman_klass"] if "garman_klass" in targets.columns else garman_klass_variance(
            ohlcv["Open"], ohlcv["High"], ohlcv["Low"], ohlcv["Close"]
        )

        profile_raw = build_regime_profile(returns, gk, request.ticker)

        # Map to model family recommendations (paper-backed)
        recommended, avoid, rationale = self._recommend_families(profile_raw)

        # Build structured RegimeProfile
        regime = RegimeProfile(
            ticker=request.ticker,
            persistence=profile_raw["persistence"]["persistence"],
            asymmetry=profile_raw["asymmetry"]["asymmetry"],
            jumpiness=profile_raw["jumpiness"]["jumpiness"],
            current_level=profile_raw["vol_level"]["vol_level"],
            recommended_families=recommended,
            avoid_families=avoid,
            derived_from=["PG2003", "HL2005", "GJR1993", "CORSI2009"],
        )

        # Save artifacts
        refs = []
        refs.append(self.store.save_json(run_id, "regime_profile", profile_raw))
        refs.append(self.store.save_json(run_id, "regime_recommendations", {
            "ticker": request.ticker,
            "recommended": [f.value for f in recommended],
            "avoid": [f.value for f in avoid],
            "rationale": rationale,
            "regime_summary": {
                "persistence": regime.persistence.value,
                "asymmetry": regime.asymmetry.value,
                "jumpiness": regime.jumpiness.value,
                "vol_level": regime.current_level.value,
            },
        }))

        return AgentResult(
            agent_name="literature_regime",
            status=RunStatus.SUCCESS,
            artifact_refs=refs,
            metadata={
                "persistence": regime.persistence.value,
                "asymmetry": regime.asymmetry.value,
                "jumpiness": regime.jumpiness.value,
                "vol_level": regime.current_level.value,
                "recommended_families": [f.value for f in recommended],
                "avoid_families": [f.value for f in avoid],
                "rationale": rationale,
            },
            elapsed_seconds=time.time() - t0,
        )

    def _recommend_families(
        self, profile: dict
    ) -> tuple[list[ModelFamily], list[ModelFamily], list[str]]:
        """Map regime profile to model family recommendations.

        Paper-backed decision logic:

        HL2005: Always include GARCH(1,1) and EWMA as baselines.
        CORSI2009: High persistence → HAR family (multi-horizon structure).
        GJR1993: Asymmetry present → GJR/EGARCH over plain GARCH.
        PG2003: No single model dominates universally.

        Returns (recommended, avoid, rationale_list).
        """
        persistence = profile["persistence"]["persistence"]
        asymmetry = profile["asymmetry"]["asymmetry"]
        jumpiness = profile["jumpiness"]["jumpiness"]

        recommended = []
        avoid = []
        rationale = []

        # HL2005: ALWAYS include baselines — complexity must earn its place
        recommended.append(ModelFamily.EWMA)
        recommended.append(ModelFamily.HIST_AVG)
        rationale.append("HL2005: always include simple baselines")

        # GARCH(1,1) is the default benchmark (HL2005)
        recommended.append(ModelFamily.GARCH)
        rationale.append("HL2005: GARCH(1,1) is hard to beat — include as benchmark")

        # High persistence → HAR family captures multi-horizon structure
        if persistence in (Persistence.MEDIUM, Persistence.HIGH):
            recommended.append(ModelFamily.HAR)
            rationale.append(
                "CORSI2009: high persistence detected "
                f"(ρ₁(r²) = {profile['persistence']['rho1_sq']:.3f}) "
                "→ HAR captures daily/weekly/monthly components"
            )

        # Asymmetry → leverage-aware models
        if asymmetry == Asymmetry.STRONG:
            recommended.append(ModelFamily.GJR)
            recommended.append(ModelFamily.EGARCH)
            rationale.append(
                "GJR1993/EGARCH1991: strong leverage effect detected "
                f"(corr(r,σ²) = {profile['asymmetry']['return_var_corr']:.3f}, "
                f"GJR ratio = {profile['asymmetry']['gjr_ratio']:.2f}) "
                "→ asymmetric models needed"
            )
        elif asymmetry == Asymmetry.MILD:
            recommended.append(ModelFamily.GJR)
            rationale.append(
                "GJR1993: mild asymmetry detected "
                f"(corr(r,σ²) = {profile['asymmetry']['return_var_corr']:.3f}) "
                "→ GJR-GARCH recommended"
            )

        # Low persistence → avoid complex multi-component models
        if persistence == Persistence.LOW:
            avoid.append(ModelFamily.HAR)
            rationale.append(
                "PG2003: low persistence — HAR's multi-horizon structure "
                "unlikely to help"
            )

        # No asymmetry → EGARCH adds unnecessary complexity
        if asymmetry == Asymmetry.NONE:
            avoid.append(ModelFamily.EGARCH)
            rationale.append(
                "HL2005: no asymmetry detected — EGARCH's log-specification "
                "adds complexity without benefit"
            )

        # Deduplicate
        recommended = list(dict.fromkeys(recommended))
        avoid = [f for f in dict.fromkeys(avoid) if f not in recommended]

        return recommended, avoid, rationale
