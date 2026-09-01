import numpy as np
import pandas as pd
import pytest

from stockai.errors import ModelError
from stockai.models import NaivePredictor, compute_metrics, walk_forward
from stockai.models.linear import LinearLagPredictor


class TestMetrics:
    def test_perfect_predictions_score_zero(self):
        actual = pd.Series([10.0, 11.0, 12.0])
        m = compute_metrics(actual, actual.copy())
        assert m.mae == 0.0
        assert m.rmse == 0.0
        assert m.mape == 0.0
        assert m.n == 3

    def test_known_errors(self):
        actual = pd.Series([10.0, 20.0])
        predicted = pd.Series([12.0, 18.0])
        m = compute_metrics(actual, predicted)
        assert m.mae == pytest.approx(2.0)
        assert m.rmse == pytest.approx(2.0)
        assert m.mape == pytest.approx(15.0)  # (20% + 10%) / 2

    def test_zero_actuals_are_skipped_not_divided_by(self):
        m = compute_metrics(pd.Series([0.0, 10.0]), pd.Series([1.0, 11.0]))
        assert np.isfinite(m.mape)
        assert m.mape == pytest.approx(10.0)

    def test_all_zero_actuals_give_nan_mape(self):
        m = compute_metrics(pd.Series([0.0, 0.0]), pd.Series([1.0, 1.0]))
        assert np.isnan(m.mape)

    def test_directional_accuracy(self):
        previous = pd.Series([10.0, 10.0, 10.0, 10.0])
        actual = pd.Series([11.0, 9.0, 11.0, 9.0])
        predicted = pd.Series([12.0, 8.0, 8.0, 8.0])  # right, right, wrong, right
        m = compute_metrics(actual, predicted, previous)
        assert m.directional_accuracy == pytest.approx(75.0)

    def test_directional_is_nan_without_previous(self):
        m = compute_metrics(pd.Series([1.0]), pd.Series([1.0]))
        assert np.isnan(m.directional_accuracy)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            compute_metrics(pd.Series([1.0, 2.0]), pd.Series([1.0]))

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            compute_metrics(pd.Series(dtype="float64"), pd.Series(dtype="float64"))

    def test_as_dict_is_json_friendly(self):
        d = compute_metrics(pd.Series([1.0]), pd.Series([1.0])).as_dict()
        assert set(d) == {"mae", "rmse", "mape", "directional_accuracy", "n"}


class TestWalkForward:
    def test_shapes_and_alignment(self, close):
        result = walk_forward(close, NaivePredictor(), test_fraction=0.25)
        expected = int(len(close) * 0.25)
        assert result.metrics.n == expected
        assert len(result.predictions) == expected
        assert result.predictions.index.equals(result.actuals.index)
        assert result.model_name == "naive"

    def test_naive_predictions_equal_the_previous_close(self, close):
        result = walk_forward(close, NaivePredictor(), test_fraction=0.2)
        expected = close.shift(1).loc[result.predictions.index]
        pd.testing.assert_series_equal(result.predictions, expected, check_names=False)

    def test_refit_every_reduces_fits_without_changing_shape(self, close):
        class CountingNaive(NaivePredictor):
            fits = 0

            def fit(self, series):
                CountingNaive.fits += 1
                return super().fit(series)

        every_step = walk_forward(close, CountingNaive(), test_fraction=0.2)
        one_pass = CountingNaive.fits
        CountingNaive.fits = 0
        batched = walk_forward(close, CountingNaive(), test_fraction=0.2, refit_every=5)
        assert CountingNaive.fits < one_pass
        assert len(batched.predictions) == len(every_step.predictions)

    def test_series_too_short_raises(self):
        with pytest.raises(ModelError, match="to backtest"):
            walk_forward(pd.Series([1.0, 2.0, 3.0]), LinearLagPredictor(lags=5))

    @pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
    def test_invalid_test_fraction_raises(self, close, fraction):
        with pytest.raises(ValueError, match="between 0 and 1"):
            walk_forward(close, NaivePredictor(), test_fraction=fraction)

    def test_invalid_refit_every_raises(self, close):
        with pytest.raises(ValueError, match="at least 1"):
            walk_forward(close, NaivePredictor(), refit_every=0)

    def test_metrics_are_finite(self, close):
        result = walk_forward(close, LinearLagPredictor(), test_fraction=0.2)
        for value in (result.metrics.mae, result.metrics.rmse, result.metrics.mape):
            assert np.isfinite(value)
