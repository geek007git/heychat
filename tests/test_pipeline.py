import pandas as pd
import pytest

from stockai.config import FetchSpec
from stockai.errors import DataFetchError
from stockai.pipeline import future_index, run


class TestRun:
    def test_produces_a_complete_run(self, fake_fetcher):
        result = run("aapl", model="linear", horizon=5, fetcher=fake_fetcher)
        assert result.ticker == "AAPL"  # uppercased
        assert result.model_name == "linear"
        assert len(result.future) == 5
        assert result.backtest.metrics.n == result.baseline.metrics.n

    def test_forecast_index_continues_the_history(self, fake_fetcher):
        result = run("AAPL", horizon=3, fetcher=fake_fetcher)
        assert result.future.index[0] > result.history.index[-1]
        assert result.future.index.is_monotonic_increasing

    def test_baseline_is_always_naive(self, fake_fetcher):
        result = run("AAPL", model="sma", fetcher=fake_fetcher)
        assert result.baseline.model_name == "naive"

    def test_beats_baseline_is_a_bool(self, fake_fetcher):
        result = run("AAPL", fetcher=fake_fetcher)
        assert isinstance(result.beats_baseline, bool)

    def test_summary_is_json_serialisable(self, fake_fetcher):
        import json

        summary = run("AAPL", horizon=2, fetcher=fake_fetcher).summary()
        assert json.loads(json.dumps(summary))["ticker"] == "AAPL"
        assert len(summary["forecast"]) == 2

    def test_accepts_a_predictor_instance(self, fake_fetcher):
        from stockai.models import MovingAveragePredictor

        result = run("AAPL", model=MovingAveragePredictor(window=3), fetcher=fake_fetcher)
        assert result.model_name == "sma"

    def test_unknown_model_raises(self, fake_fetcher):
        with pytest.raises(KeyError):
            run("AAPL", model="magic", fetcher=fake_fetcher)

    def test_invalid_period_raises(self, fake_fetcher):
        with pytest.raises(ValueError, match="period"):
            run("AAPL", period="never", fetcher=fake_fetcher)

    def test_fetch_failure_propagates(self):
        def broken(spec: FetchSpec):
            raise DataFetchError("boom")

        with pytest.raises(DataFetchError, match="boom"):
            run("AAPL", fetcher=broken)

    def test_fetcher_receives_the_spec(self, ohlcv):
        seen = {}

        def spy(spec: FetchSpec):
            seen["spec"] = spec
            return ohlcv

        run("tsla", period="1y", interval="1wk", fetcher=spy)
        assert seen["spec"] == FetchSpec(ticker="TSLA", period="1y", interval="1wk")


class TestFutureIndex:
    def test_business_days_for_datetime_index(self):
        history = pd.Series([1.0, 2.0], index=pd.bdate_range("2024-01-01", periods=2))
        index = future_index(history, 3)
        assert len(index) == 3
        assert (index > history.index[-1]).all()
        assert (index.dayofweek < 5).all()

    def test_range_index_fallback(self):
        history = pd.Series([1.0, 2.0, 3.0])
        assert list(future_index(history, 2)) == [3, 4]
