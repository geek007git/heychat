import numpy as np
import pandas as pd
import pytest

from stockai.errors import ModelError
from stockai.models import (
    AVAILABLE_MODELS,
    LinearLagPredictor,
    MovingAveragePredictor,
    NaivePredictor,
    build_model,
)


class TestRegistry:
    @pytest.mark.parametrize("name", AVAILABLE_MODELS)
    def test_every_registered_model_builds_and_fits(self, name, close):
        model = build_model(name)
        assert model.fit(close) is model
        assert np.isfinite(model.predict_next(close))

    def test_unknown_model_lists_alternatives(self):
        with pytest.raises(KeyError, match="Available"):
            build_model("transformer")


class TestNaive:
    def test_predicts_last_value(self, close):
        model = NaivePredictor().fit(close)
        assert model.predict_next(close) == pytest.approx(close.iloc[-1])

    def test_forecast_is_flat(self, close):
        values = NaivePredictor().fit(close).forecast(close, 4)
        assert values == pytest.approx([close.iloc[-1]] * 4)


class TestMovingAverage:
    def test_predicts_window_mean(self):
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        model = MovingAveragePredictor(window=3).fit(series)
        assert model.predict_next(series) == pytest.approx(4.0)

    def test_rejects_bad_window(self):
        with pytest.raises(ValueError, match="at least 1"):
            MovingAveragePredictor(window=0)

    def test_too_short_history_raises(self):
        model = MovingAveragePredictor(window=10)
        with pytest.raises(ModelError, match="at least 10"):
            model.fit(pd.Series([1.0, 2.0]))


class TestLinearLag:
    def test_recovers_a_constant_growth_rate(self):
        # 1% compounding growth: the next close should be ~1% above the last.
        series = pd.Series(100.0 * 1.01 ** np.arange(60))
        model = LinearLagPredictor(lags=3).fit(series)
        assert model.predict_next(series) == pytest.approx(series.iloc[-1] * 1.01, rel=1e-3)

    def test_predict_before_fit_raises(self, close):
        with pytest.raises(ModelError, match="Call fit"):
            LinearLagPredictor().predict_next(close)

    def test_rejects_non_positive_prices(self):
        series = pd.Series([1.0, 2.0, 0.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        with pytest.raises(ModelError, match="positive"):
            LinearLagPredictor(lags=2).fit(series)

    def test_too_short_history_raises(self):
        with pytest.raises(ModelError, match="at least"):
            LinearLagPredictor(lags=5).fit(pd.Series([1.0, 2.0, 3.0]))

    @pytest.mark.parametrize("lags,ridge", [(0, 1e-4), (3, -1.0)])
    def test_rejects_bad_hyperparameters(self, lags, ridge):
        with pytest.raises(ValueError):
            LinearLagPredictor(lags=lags, ridge=ridge)

    def test_forecast_stays_finite_and_bounded(self, close):
        model = LinearLagPredictor().fit(close)
        values = model.forecast(close, 20)
        assert len(values) == 20
        assert all(np.isfinite(v) and v > 0 for v in values)


class TestForecastContract:
    @pytest.mark.parametrize("name", AVAILABLE_MODELS)
    def test_forecast_length(self, name, close):
        model = build_model(name).fit(close)
        assert len(model.forecast(close, 7)) == 7

    @pytest.mark.parametrize("name", AVAILABLE_MODELS)
    def test_forecast_does_not_mutate_input(self, name, close):
        before = close.copy(deep=True)
        build_model(name).fit(close).forecast(close, 5)
        pd.testing.assert_series_equal(close, before)

    def test_zero_horizon_rejected(self, close):
        model = NaivePredictor().fit(close)
        with pytest.raises(ValueError, match="at least 1"):
            model.forecast(close, 0)

    @pytest.mark.parametrize("name", AVAILABLE_MODELS)
    def test_prediction_never_sees_the_future(self, name, close):
        """The same history must give the same prediction, whatever follows it.

        This is the regression test for the original implementation, which
        "predicted" by shifting the actual future price backwards.
        """
        head = close.iloc[:80]
        model = build_model(name).fit(head)
        first = model.predict_next(head)
        # Append wildly different futures; the prediction must not budge.
        for multiplier in (0.5, 2.0):
            tampered = pd.concat([head, close.iloc[80:] * multiplier])
            assert model.predict_next(tampered.iloc[:80]) == pytest.approx(first)


class TestDefensiveGuards:
    """Guards that fit()'s length check normally prevents reaching."""

    def test_design_matrix_rejects_too_few_returns(self):
        model = LinearLagPredictor(lags=5)
        with pytest.raises(ModelError, match="Not enough history"):
            model._design_matrix(np.zeros(4))

    def test_singular_system_is_reported_as_model_error(self, close, monkeypatch):
        def singular(*args, **kwargs):
            raise np.linalg.LinAlgError("singular matrix")

        monkeypatch.setattr(np.linalg, "solve", singular)
        with pytest.raises(ModelError, match="Failed to fit linear"):
            LinearLagPredictor().fit(close)

    def test_predict_next_rejects_short_recent_history(self, close):
        model = LinearLagPredictor(lags=5).fit(close)
        # Bypass fit's guard to hit predict_next's own check.
        model.min_observations = 1
        with pytest.raises(ModelError, match="recent returns"):
            model.predict_next(close.iloc[:3])
