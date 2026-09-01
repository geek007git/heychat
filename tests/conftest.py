"""Shared fixtures. No test in this suite touches the network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stockai.config import FetchSpec


def make_ohlcv(n: int = 120, seed: int = 7, start: float = 100.0) -> pd.DataFrame:
    """Build a deterministic synthetic OHLCV frame on business days."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(loc=0.0004, scale=0.012, size=n)
    close = start * np.exp(np.cumsum(returns))
    index = pd.bdate_range("2024-01-01", periods=n, name="Date")
    return pd.DataFrame(
        {
            "Open": close * 0.998,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, size=n),
        },
        index=index,
    )


@pytest.fixture
def ohlcv_factory():
    """Expose :func:`make_ohlcv` to tests that need custom shapes."""
    return make_ohlcv


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


@pytest.fixture
def close(ohlcv: pd.DataFrame) -> pd.Series:
    return ohlcv["Close"]


@pytest.fixture
def fake_fetcher(ohlcv: pd.DataFrame):
    """A drop-in replacement for ``fetch_history`` that returns synthetic data."""

    def _fetch(spec: FetchSpec) -> pd.DataFrame:
        return ohlcv

    return _fetch
