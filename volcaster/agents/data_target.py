"""Data & Target Agent — fetches data, validates quality, builds variance targets.

Derived from:
  ABDL2003: Target construction — realized variance from high-frequency data.
            When intraday unavailable, range-based proxies (Parkinson, Garman-Klass,
            Rogers-Satchell, Yang-Zhang) are more efficient than squared returns.

  PATTON2011: Proxy choice affects model ranking. QLIKE is robust to noisy
              proxies; MSE is not. System defaults to Garman-Klass as primary
              proxy because it's the minimum-variance OHLC estimator.

Key design decisions:
  1. Everything is in VARIANCE space (σ²), not volatility (σ).
     GARCH models forecast variance, QLIKE operates on variance.
  2. Multiple proxies are built so the evaluation agent can check
     robustness of rankings across proxies (PATTON2011 recommendation).
  3. HAR components (daily/weekly/monthly) are pre-computed here
     because they're needed by both the Information-Set and Model agents.
"""

import time

from volcaster.artifact_store import ArtifactStore
from volcaster.contracts import AgentResult, ArtifactRef, ForecastRequest, RunStatus
from volcaster.tools.data_tools import check_data_quality, fetch_daily_ohlcv
from volcaster.tools.vol_tools import build_all_variance_targets


class DataTargetAgent:
    """Fetches price data, validates quality, and builds variance targets."""

    def __init__(self, store: ArtifactStore):
        self.store = store

    def run(self, run_id: str, request: ForecastRequest) -> AgentResult:
        t0 = time.time()
        refs: list[ArtifactRef] = []

        # 1. Fetch OHLCV
        try:
            df = fetch_daily_ohlcv(request.ticker, request.start_date, request.end_date)
        except Exception as e:
            return AgentResult(
                agent_name="data_target",
                status=RunStatus.FAILED,
                errors=[f"Data fetch failed for {request.ticker}: {e}"],
                elapsed_seconds=time.time() - t0,
            )

        # 2. Quality check
        quality = check_data_quality(df, request.ticker)
        refs.append(self.store.save_json(run_id, "data_quality", quality))

        if not quality["ok"]:
            return AgentResult(
                agent_name="data_target",
                status=RunStatus.FAILED,
                artifact_refs=refs,
                errors=[f"Data quality failed: {quality}"],
                elapsed_seconds=time.time() - t0,
            )

        # 3. Save raw OHLCV
        refs.append(self.store.save_dataframe(run_id, "ohlcv", df))

        # 4. Build all variance targets
        targets = build_all_variance_targets(df)
        refs.append(self.store.save_dataframe(run_id, "variance_targets", targets))

        # 5. Compute proxy quality diagnostics
        # Cross-correlations between proxies tell us how noisy each is
        proxy_cols = ["sq_return", "parkinson", "garman_klass", "rogers_satchell"]
        available = [c for c in proxy_cols if c in targets.columns]
        proxy_corr = targets[available].corr().to_dict()

        diagnostics = {
            "ticker": request.ticker,
            "total_trading_days": quality["total_days"],
            "target_rows_after_warmup": len(targets),
            "daily_proxies_available": available,
            "primary_proxy": "garman_klass",  # minimum variance OHLC estimator
            "proxy_correlations": proxy_corr,
            "has_har_components": all(c in targets.columns for c in ["rv_d", "rv_w", "rv_m"]),
            "annualized_vol_gk": float(
                (targets["garman_klass"].mean() * 252) ** 0.5
            ) if "garman_klass" in targets.columns else None,
            "variance_mean_gk": float(targets["garman_klass"].mean()) if "garman_klass" in targets.columns else None,
        }
        refs.append(self.store.save_json(run_id, "target_diagnostics", diagnostics))

        return AgentResult(
            agent_name="data_target",
            status=RunStatus.SUCCESS,
            artifact_refs=refs,
            metadata=diagnostics,
            elapsed_seconds=time.time() - t0,
        )
