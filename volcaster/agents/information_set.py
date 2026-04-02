"""Information-Set Agent — builds feature packs from data.

Derived from: ABCD2006 (information sets matter), CORSI2009 (HAR features).

This agent decides what the models are allowed to see. All features are
lagged to prevent leakage.
"""

import time

from volcaster.artifact_store import ArtifactStore
from volcaster.contracts import AgentResult, ArtifactRef, ForecastRequest, RunStatus
from volcaster.tools.feature_tools import build_full_feature_matrix


class InformationSetAgent:
    """Builds feature matrices from OHLCV data."""

    def __init__(self, store: ArtifactStore):
        self.store = store

    def run(self, run_id: str, request: ForecastRequest, ohlcv_ref: ArtifactRef) -> AgentResult:
        t0 = time.time()

        try:
            ohlcv = self.store.load_dataframe(ohlcv_ref)
        except Exception as e:
            return AgentResult(
                agent_name="information_set",
                status=RunStatus.FAILED,
                errors=[f"Failed to load OHLCV: {e}"],
                elapsed_seconds=time.time() - t0,
            )

        # Build variance proxy for HAR features (CORSI2009)
        from volcaster.tools.vol_tools import garman_klass_variance
        daily_var = garman_klass_variance(
            ohlcv["Open"], ohlcv["High"], ohlcv["Low"], ohlcv["Close"]
        )
        features = build_full_feature_matrix(ohlcv, daily_var)
        features_ref = self.store.save_dataframe(run_id, "features", features)

        return AgentResult(
            agent_name="information_set",
            status=RunStatus.SUCCESS,
            artifact_refs=[features_ref],
            metadata={
                "num_features": len(features.columns),
                "num_rows": len(features),
                "feature_names": list(features.columns),
                "warmup_rows_dropped": len(ohlcv) - len(features),
            },
            elapsed_seconds=time.time() - t0,
        )
