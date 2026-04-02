"""Step 2: Validate Forecast Framing Agent."""

import pytest

from volcaster.agents.forecast_framing import ForecastFramingAgent
from volcaster.contracts import EvalMetric, Horizon, TargetType
from volcaster.config import TICKERS


agent = ForecastFramingAgent()


def test_default_framing():
    req = agent.frame("AAPL")
    assert req.ticker == "AAPL"
    assert req.horizon == Horizon.D1
    assert req.target_type == TargetType.GARMAN_KLASS
    assert req.eval_metric == EvalMetric.QLIKE
    assert req.start_date != ""
    assert req.end_date != ""


def test_multi_day_horizon_uses_close_to_close():
    req = agent.frame("MSFT", horizon=Horizon.D5)
    assert req.target_type == TargetType.CLOSE_TO_CLOSE


def test_explicit_target_preserved():
    req = agent.frame("NVDA", target_type=TargetType.PARKINSON)
    assert req.target_type == TargetType.PARKINSON


def test_explicit_metric_preserved():
    req = agent.frame("JPM", eval_metric=EvalMetric.MSE)
    assert req.eval_metric == EvalMetric.MSE


def test_invalid_ticker_raises():
    with pytest.raises(ValueError, match="Unknown ticker"):
        agent.frame("FAKEXYZ")


@pytest.mark.parametrize("ticker", list(TICKERS.keys()))
def test_all_tickers_frame(ticker):
    req = agent.frame(ticker)
    assert req.ticker == ticker
    assert req.target_type is not None
    assert req.eval_metric is not None
