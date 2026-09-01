"""Cover the live-download path by injecting a stub ``yfinance`` module.

This exercises fetch_history's real logic — argument passing, error wrapping,
normalisation — without any network access or the dependency installed.
"""

from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

from stockai.config import FetchSpec
from stockai.data.fetcher import fetch_history
from stockai.errors import DataFetchError


@pytest.fixture
def stub_yfinance(monkeypatch):
    """Install a fake ``yfinance`` whose ``download`` is scripted per test."""

    def install(download):
        module = types.ModuleType("yfinance")
        module.download = download
        monkeypatch.setitem(sys.modules, "yfinance", module)
        return module

    return install


def test_returns_normalised_history(stub_yfinance, ohlcv):
    calls = {}

    def download(ticker, **kwargs):
        calls["ticker"] = ticker
        calls["kwargs"] = kwargs
        return ohlcv

    stub_yfinance(download)
    out = fetch_history(FetchSpec(ticker="AAPL", period="1y", interval="1d"))

    assert calls["ticker"] == "AAPL"
    assert calls["kwargs"]["period"] == "1y"
    assert calls["kwargs"]["interval"] == "1d"
    # auto_adjust keeps splits/dividends from showing up as fake price jumps.
    assert calls["kwargs"]["auto_adjust"] is True
    assert calls["kwargs"]["progress"] is False
    assert out["Close"].notna().all()


def test_network_error_is_wrapped(stub_yfinance):
    def download(ticker, **kwargs):
        raise ConnectionError("DNS failure")

    stub_yfinance(download)
    with pytest.raises(DataFetchError, match="Download failed for 'AAPL'"):
        fetch_history(FetchSpec(ticker="AAPL"))


def test_empty_response_is_wrapped(stub_yfinance):
    stub_yfinance(lambda ticker, **kwargs: pd.DataFrame())
    with pytest.raises(DataFetchError, match="No price history"):
        fetch_history(FetchSpec(ticker="ZZZZ"))


def test_multiindex_response_is_flattened(stub_yfinance, ohlcv):
    wide = ohlcv.copy()
    wide.columns = pd.MultiIndex.from_product([wide.columns, ["AAPL"]])
    stub_yfinance(lambda ticker, **kwargs: wide)
    out = fetch_history(FetchSpec(ticker="AAPL"))
    assert "Close" in out.columns


def test_missing_dependency_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "yfinance", None)
    real_import = (
        __builtins__["__import__"]
        if isinstance(__builtins__, dict)
        else __builtins__.__import__
    )

    def blocked(name, *args, **kwargs):
        if name == "yfinance":
            raise ImportError("No module named 'yfinance'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", blocked)
    with pytest.raises(DataFetchError, match="pip install yfinance"):
        fetch_history(FetchSpec(ticker="AAPL"))
