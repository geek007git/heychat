import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg", force=True)

from stockai.viz import plot_forecast  # noqa: E402


@pytest.fixture
def series(close):
    return close


def test_writes_a_png(tmp_path, series):
    target = tmp_path / "chart.png"
    result = plot_forecast(series, ticker="AAPL", output=target)
    assert result == target
    assert target.stat().st_size > 1000


def test_creates_missing_parent_directories(tmp_path, series):
    target = tmp_path / "a" / "b" / "chart.png"
    plot_forecast(series, ticker="AAPL", output=target)
    assert target.exists()


def test_accepts_a_string_path(tmp_path, series):
    target = tmp_path / "chart.png"
    result = plot_forecast(series, ticker="AAPL", output=str(target))
    assert result.exists()


def test_renders_all_three_layers(tmp_path, series):
    split = len(series) - 20
    backtest = series.iloc[split:] * 1.01
    future = pd.Series(
        [series.iloc[-1]] * 3,
        index=pd.bdate_range(series.index[-1], periods=4, inclusive="right"),
    )
    target = tmp_path / "full.png"
    plot_forecast(
        series,
        backtest_predictions=backtest,
        future=future,
        ticker="AAPL",
        model_name="linear",
        output=target,
    )
    assert target.exists()


def test_empty_optional_layers_are_skipped(tmp_path, series):
    target = tmp_path / "bare.png"
    plot_forecast(
        series,
        backtest_predictions=pd.Series(dtype="float64"),
        future=pd.Series(dtype="float64"),
        output=target,
    )
    assert target.exists()


def test_show_path_closes_figure_without_leaking(monkeypatch, series):
    import matplotlib.pyplot as plt

    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))
    before = len(plt.get_fignums())
    assert plot_forecast(series, show=True) is None
    assert calls == [1]
    assert len(plt.get_fignums()) == before  # no figure left open
