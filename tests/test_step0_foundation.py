"""Step 0: Verify foundation — contracts, artifact store, config."""

import pandas as pd
import numpy as np

from volcaster.config import TICKERS, RESEARCH_ANCHORS
from volcaster.contracts import (
    ForecastRequest, ArtifactRef, AgentResult, RegimeProfile,
    ModelSpec, RunState, TargetType, EvalMetric, Horizon,
    ModelFamily, Persistence, Asymmetry, Jumpiness, VolLevel, RunStatus,
)
from volcaster.artifact_store import ArtifactStore


def test_tickers_defined():
    assert len(TICKERS) == 10
    assert "AAPL" in TICKERS


def test_research_anchors():
    assert "PG2003" in RESEARCH_ANCHORS
    assert "PATTON2011" in RESEARCH_ANCHORS
    assert "CORSI2009" in RESEARCH_ANCHORS
    assert len(RESEARCH_ANCHORS) >= 14


def test_contracts_instantiate():
    req = ForecastRequest(ticker="RELIANCE.BO")
    assert req.horizon == Horizon.D1
    assert req.eval_metric == EvalMetric.QLIKE
    assert req.target_type is None

    ref = ArtifactRef(artifact_id="abc", artifact_type="dataframe", path="/tmp/x.parquet")
    assert ref.shape is None

    result = AgentResult(agent_name="test", status=RunStatus.SUCCESS)
    assert result.errors == []

    regime = RegimeProfile(
        ticker="RELIANCE.BO",
        persistence=Persistence.HIGH,
        asymmetry=Asymmetry.MILD,
        jumpiness=Jumpiness.NORMAL,
        current_level=VolLevel.NORMAL,
    )
    assert regime.recommended_families == []

    spec = ModelSpec(model_id="garch_1_1", family=ModelFamily.GARCH)
    assert spec.params == {}

    state = RunState(run_id="test-001", request=req)
    assert state.stage == "init"


def test_artifact_store_roundtrip(tmp_path):
    store = ArtifactStore(base_dir=str(tmp_path))
    run_id = store.new_run()

    # DataFrame round-trip
    df = pd.DataFrame({"close": [100.0, 101.5, 99.8], "volume": [1e6, 1.1e6, 9e5]})
    ref = store.save_dataframe(run_id, "prices", df)
    assert ref.artifact_type == "dataframe"
    assert ref.shape == (3, 2)
    loaded = store.load_dataframe(ref)
    pd.testing.assert_frame_equal(df, loaded)

    # JSON round-trip
    data = {"model": "garch", "params": {"p": 1, "q": 1}, "aic": -1234.5}
    ref_j = store.save_json(run_id, "model_params", data)
    loaded_j = store.load_json(ref_j)
    assert loaded_j["model"] == "garch"
    assert loaded_j["params"]["p"] == 1

    # Model round-trip (simple dict as proxy)
    model = {"coef": [0.1, 0.85], "type": "garch"}
    ref_m = store.save_model(run_id, "fitted_garch", model)
    loaded_m = store.load_model(ref_m)
    assert loaded_m["coef"] == [0.1, 0.85]

    # List artifacts
    artifacts = store.list_artifacts(run_id)
    assert len(artifacts) == 3


def test_artifact_store_multiple_runs(tmp_path):
    store = ArtifactStore(base_dir=str(tmp_path))
    r1 = store.new_run()
    r2 = store.new_run()
    assert r1 != r2

    store.save_json(r1, "meta", {"run": 1})
    store.save_json(r2, "meta", {"run": 2})

    assert store.load_json(store.list_artifacts(r1)[0])["run"] == 1
    assert store.load_json(store.list_artifacts(r2)[0])["run"] == 2
