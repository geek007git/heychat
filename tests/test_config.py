import dataclasses

import pytest

from stockai.config import FetchSpec


def test_defaults_are_valid():
    spec = FetchSpec(ticker="AAPL")
    assert spec.period == "6mo"
    assert spec.interval == "1d"


@pytest.mark.parametrize("ticker", ["", "   "])
def test_rejects_blank_ticker(ticker):
    with pytest.raises(ValueError, match="non-empty"):
        FetchSpec(ticker=ticker)


def test_rejects_unknown_period():
    with pytest.raises(ValueError, match="period"):
        FetchSpec(ticker="AAPL", period="7mo")


def test_rejects_unknown_interval():
    with pytest.raises(ValueError, match="interval"):
        FetchSpec(ticker="AAPL", interval="3s")


def test_spec_is_frozen():
    spec = FetchSpec(ticker="AAPL")
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.ticker = "TSLA"
