import numpy as np
import pandas as pd
import pytest

from stockai.data import normalise_history
from stockai.errors import DataFetchError


def test_passes_through_clean_frame(ohlcv):
    out = normalise_history(ohlcv, "AAPL")
    assert list(out.columns) == list(ohlcv.columns)
    assert len(out) == len(ohlcv)


def test_flattens_multiindex_columns(ohlcv):
    wide = ohlcv.copy()
    wide.columns = pd.MultiIndex.from_product([wide.columns, ["AAPL"]])
    out = normalise_history(wide, "AAPL")
    assert "Close" in out.columns
    assert not isinstance(out.columns, pd.MultiIndex)


def test_flattens_multiindex_with_ticker_first(ohlcv):
    wide = ohlcv.copy()
    wide.columns = pd.MultiIndex.from_product([["AAPL"], wide.columns])
    out = normalise_history(wide, "AAPL")
    assert "Close" in out.columns


def test_sorts_index_ascending(ohlcv):
    out = normalise_history(ohlcv.iloc[::-1], "AAPL")
    assert out.index.is_monotonic_increasing


def test_drops_rows_with_missing_close(ohlcv):
    dirty = ohlcv.copy()
    dirty.iloc[3, dirty.columns.get_loc("Close")] = np.nan
    out = normalise_history(dirty, "AAPL")
    assert len(out) == len(dirty) - 1
    assert out["Close"].notna().all()


def test_empty_frame_raises():
    with pytest.raises(DataFetchError, match="No price history"):
        normalise_history(pd.DataFrame(), "NOPE")


def test_none_raises():
    with pytest.raises(DataFetchError):
        normalise_history(None, "NOPE")


def test_missing_close_column_raises(ohlcv):
    with pytest.raises(DataFetchError, match="no 'Close' column"):
        normalise_history(ohlcv.drop(columns=["Close"]), "AAPL")


def test_all_close_unusable_raises(ohlcv_factory):
    frame = ohlcv_factory(n=5)
    frame["Close"] = "n/a"
    with pytest.raises(DataFetchError, match="no usable closes"):
        normalise_history(frame, "AAPL")


def test_does_not_mutate_input(ohlcv):
    before = ohlcv.copy(deep=True)
    normalise_history(ohlcv, "AAPL")
    pd.testing.assert_frame_equal(ohlcv, before)
