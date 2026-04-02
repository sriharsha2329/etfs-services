"""Decision & Ensemble Agent — selects champion, builds ensembles.

Derived from:
  HL2005: "Does Anything Beat a GARCH(1,1)?"
    The humility principle: prefer the simpler model unless a more complex
    model is SIGNIFICANTLY better (via Diebold-Mariano test, GW2006).
    GARCH(1,1) is the universal benchmark. If GARCH is in the Model
    Confidence Set, it should be the default champion unless beaten.
    "Complexity must earn its place."

  MCS2011 (Hansen, Lunde, Nason): The Model Confidence Set identifies
    models that are NOT significantly worse than the best. The champion
    is chosen from the MCS survivors. Models outside the MCS are dominated
    and excluded from ensembles.

  PG2003 (Poon & Granger): No single model dominates universally across
    all horizons, frequencies, and regimes. Ensembles hedge against
    model uncertainty. Context determines whether champion or ensemble
    is appropriate.

  Timmermann (2006): "Forecast Combinations"
    Equal-weight ensemble is surprisingly hard to beat because it is
    robust to estimation error in combination weights. Inverse-loss
    weighting can help when model quality varies substantially.

  PATTON2011: QLIKE is the primary metric (robust to imperfect proxy).
    All comparisons use QLIKE. MSE reported for transparency but NOT
    used for decision-making.

Decision protocol:
  1. Run MCS to identify survivor set (non-dominated models).
  2. Champion: lowest QLIKE in MCS. But if GARCH is in MCS and not
     significantly worse (DM test, GW2006), prefer GARCH (HL2005).
  3. Fallback: second-best from a DIFFERENT model family (PG2003:
     hedge against structural breaks).
  4. Equal-weight ensemble: mean of MCS survivor forecasts (Timmermann 2006).
  5. Inverse-QLIKE ensemble: weight ∝ 1/QLIKE (performance-weighted).
  6. Recommendation: champion unless ensemble SIGNIFICANTLY beats it
     (DM test at 5%). HL2005: simplicity wins ties.

This agent does NOT declare winners by fiat — it presents evidence
and makes a transparent, paper-backed recommendation.
"""

import numpy as np
from dataclasses import dataclass, field

from volcaster.contracts import DecisionReport
from volcaster.tools.eval_tools import (
    qlike_loss,
    compute_losses,
    diebold_mariano_test,
    model_confidence_set,
    rank_models,
    MCSResult,
)


# Model family mapping for fallback diversity (PG2003)
_FAMILY_MAP = {
    "garch": "garch_family",
    "gjr": "garch_family",
    "egarch": "garch_family",
    "har_rv": "har_family",
    "har_log_rv": "har_family",
    "ewma": "baseline",
    "hist_avg": "baseline",
}


@dataclass
class EnsembleForecast:
    """Combined forecast from multiple models.

    Timmermann (2006): forecast combination methods.
    """
    forecast: np.ndarray
    weights: dict[str, float]
    method: str   # "equal" or "inverse_qlike"


def select_champion(
    realized: np.ndarray,
    forecasts: dict[str, np.ndarray],
    mcs: MCSResult,
) -> tuple[str, float]:
    """Select the champion model from MCS survivors.

    HL2005 humility rule:
      If GARCH(1,1) is in the MCS (i.e., not significantly worse than
      the best model), prefer GARCH as champion UNLESS another model
      is significantly better at the 5% level via DM test (GW2006).

    This implements "complexity must earn its place" — the burden of
    proof is on the more complex model.

    Returns (champion_id, champion_qlike).
    """
    # Rank MCS survivors by QLIKE (PATTON2011: primary metric)
    survivor_forecasts = {mid: forecasts[mid] for mid in mcs.survivors}
    rankings = rank_models(realized, survivor_forecasts, loss_fn="qlike")

    best = rankings[0]

    # HL2005 humility: prefer GARCH if it's in the MCS
    garch_in_mcs = "garch" in mcs.survivors
    if garch_in_mcs and best["model_id"] != "garch":
        # GARCH is in MCS but not ranked first. Test: is the best
        # SIGNIFICANTLY better than GARCH? (GW2006 DM test)
        dm = diebold_mariano_test(
            realized,
            forecasts[best["model_id"]],
            forecasts["garch"],
            model_a=best["model_id"],
            model_b="garch",
            loss_fn="qlike",
        )
        if not dm.significant_at_05:
            # Cannot distinguish best from GARCH → prefer GARCH (HL2005)
            garch_qlike = next(
                r["qlike"] for r in rankings if r["model_id"] == "garch"
            )
            return "garch", garch_qlike

    return best["model_id"], best["qlike"]


def select_fallback(
    realized: np.ndarray,
    forecasts: dict[str, np.ndarray],
    mcs: MCSResult,
    champion_id: str,
) -> tuple[str, float] | None:
    """Select fallback model — second-best MCS survivor, different family.

    PG2003: No single model dominates universally. A fallback from a
    different model family hedges against structural breaks where the
    champion's modeling assumptions fail.

    Family groups: garch_family (garch, gjr, egarch),
    har_family (har_rv, har_log_rv), baseline (ewma, hist_avg).

    Returns (fallback_id, fallback_qlike) or None if no suitable fallback.
    """
    champion_family = _FAMILY_MAP.get(champion_id, "unknown")

    # Rank survivors excluding champion
    candidates = [mid for mid in mcs.survivors if mid != champion_id]
    if not candidates:
        return None

    # Sort by QLIKE (PATTON2011)
    candidate_losses = []
    for mid in candidates:
        qlike = float(np.mean(qlike_loss(realized, forecasts[mid])))
        candidate_losses.append((mid, qlike))
    candidate_losses.sort(key=lambda x: x[1])

    # Prefer different family (PG2003: diversification)
    for mid, ql in candidate_losses:
        if _FAMILY_MAP.get(mid, "unknown") != champion_family:
            return mid, ql

    # All same family — pick best remaining
    return candidate_losses[0]


def build_equal_ensemble(
    forecasts: dict[str, np.ndarray],
    model_ids: list[str],
) -> EnsembleForecast:
    """Equal-weight ensemble of selected models.

    Timmermann (2006): "Forecast Combinations"
    Simple averaging is robust to estimation error in combination weights.
    Often outperforms more sophisticated weighting schemes because it
    avoids overfitting the weights to in-sample performance.

    ĥ_ens = (1/n) Σ_{i=1}^{n} h_i

    where n = number of models and h_i is model i's forecast.
    """
    n = len(model_ids)
    weights = {mid: 1.0 / n for mid in model_ids}
    combined = np.mean([forecasts[mid] for mid in model_ids], axis=0)

    return EnsembleForecast(
        forecast=combined,
        weights=weights,
        method="equal",
    )


def build_inverse_qlike_ensemble(
    realized: np.ndarray,
    forecasts: dict[str, np.ndarray],
    model_ids: list[str],
) -> EnsembleForecast:
    """Inverse-QLIKE weighted ensemble (performance-weighted combination).

    Weight proportional to 1/QLIKE — better models (lower QLIKE) get
    higher weight. Analogous to inverse-variance weighting in meta-analysis.

    w_i = (1/QLIKE_i) / Σ_j (1/QLIKE_j)
    ĥ_weighted = Σ_i w_i · h_i

    PATTON2011: QLIKE is the appropriate loss for weighting because
    it preserves the forecast ranking under noisy proxies.
    """
    qlike_scores = {}
    for mid in model_ids:
        qlike_scores[mid] = float(np.mean(qlike_loss(realized, forecasts[mid])))

    # Inverse QLIKE weights
    inv_ql = {mid: 1.0 / max(ql, 1e-10) for mid, ql in qlike_scores.items()}
    total = sum(inv_ql.values())
    weights = {mid: v / total for mid, v in inv_ql.items()}

    combined = np.zeros_like(forecasts[model_ids[0]])
    for mid in model_ids:
        combined += weights[mid] * forecasts[mid]

    return EnsembleForecast(
        forecast=combined,
        weights=weights,
        method="inverse_qlike",
    )


def make_decision(
    realized: np.ndarray,
    forecasts: dict[str, np.ndarray],
    confidence_level: float = 0.10,
) -> DecisionReport:
    """Full decision pipeline: MCS → champion → fallback → ensembles → recommendation.

    Derived from: HL2005, MCS2011, PG2003, PATTON2011, Timmermann (2006), GW2006.

    Protocol:
    1. MCS2011: identify non-dominated models (survivor set)
    2. HL2005: select champion (prefer GARCH if in MCS)
    3. PG2003: select fallback from different family
    4. Timmermann (2006): build equal-weight and inverse-QLIKE ensembles
    5. GW2006: DM test champion vs ensemble
    6. HL2005: recommend champion unless ensemble SIGNIFICANTLY beats it

    The recommendation is transparent: the reason field cites the specific
    paper and statistical test behind the decision.
    """
    # Step 1: Model Confidence Set (MCS2011)
    mcs = model_confidence_set(
        realized, forecasts,
        confidence_level=confidence_level,
        loss_fn="qlike",
    )

    # Step 2: Champion selection (HL2005 humility)
    champion_id, champion_qlike = select_champion(realized, forecasts, mcs)

    # Step 3: Fallback selection (PG2003 diversification)
    fallback_result = select_fallback(realized, forecasts, mcs, champion_id)
    fallback_id = fallback_result[0] if fallback_result else None
    fallback_qlike = fallback_result[1] if fallback_result else None

    # Step 4: Ensembles from MCS survivors (Timmermann 2006)
    survivors = mcs.survivors
    if len(survivors) >= 2:
        eq_ensemble = build_equal_ensemble(forecasts, survivors)
        iq_ensemble = build_inverse_qlike_ensemble(realized, forecasts, survivors)

        eq_qlike = float(np.mean(qlike_loss(realized, eq_ensemble.forecast)))
        iq_qlike = float(np.mean(qlike_loss(realized, iq_ensemble.forecast)))
    else:
        eq_ensemble = None
        iq_ensemble = None
        eq_qlike = champion_qlike
        iq_qlike = champion_qlike

    # Step 5 & 6: Recommendation (HL2005 + GW2006)
    # Default: champion (HL2005: simplicity wins ties)
    recommendation = "champion"
    reason = f"HL2005: champion ({champion_id}) selected with QLIKE={champion_qlike:.6f}."

    if eq_ensemble is not None:
        # Find best ensemble
        best_ens_qlike = min(eq_qlike, iq_qlike)
        best_ens_type = "ensemble_equal" if eq_qlike <= iq_qlike else "ensemble_weighted"

        if best_ens_qlike < champion_qlike:
            # Ensemble has lower QLIKE — but is it SIGNIFICANT? (GW2006)
            best_ens_fc = eq_ensemble.forecast if best_ens_type == "ensemble_equal" else iq_ensemble.forecast
            dm = diebold_mariano_test(
                realized,
                forecasts[champion_id],
                best_ens_fc,
                model_a="champion",
                model_b="ensemble",
                loss_fn="qlike",
            )

            if dm.significant_at_05 and dm.mean_loss_diff > 0:
                # Ensemble SIGNIFICANTLY beats champion
                recommendation = best_ens_type
                reason = (
                    f"GW2006: {best_ens_type} significantly beats champion "
                    f"({champion_id}) — DM stat={dm.dm_statistic:.3f}, "
                    f"p={dm.p_value:.4f}. "
                    f"Ensemble QLIKE={best_ens_qlike:.6f} vs "
                    f"champion QLIKE={champion_qlike:.6f}."
                )
            else:
                # Cannot distinguish — prefer champion (HL2005)
                reason = (
                    f"HL2005: champion ({champion_id}) not significantly worse "
                    f"than {best_ens_type} — DM p={dm.p_value:.3f}. "
                    f"Prefer simplicity. "
                    f"MCS survivors: {survivors}."
                )

    return DecisionReport(
        champion={"model_id": champion_id, "qlike": champion_qlike},
        fallback=(
            {"model_id": fallback_id, "qlike": fallback_qlike}
            if fallback_id else {}
        ),
        ensemble_equal={
            "qlike": eq_qlike,
            "weights": eq_ensemble.weights if eq_ensemble else {},
        },
        ensemble_weighted={
            "qlike": iq_qlike,
            "weights": iq_ensemble.weights if iq_ensemble else {},
        },
        recommendation=recommendation,
        reason=reason,
    )
