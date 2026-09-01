"""Download and normalise OHLCV price history.

``yfinance`` is imported lazily inside :func:`fetch_history` so that the rest
of the package — and the whole test suite — works without it installed.
"""

from __future__ import annotations

import logging

import pandas as pd

from stockai.config import FetchSpec
from stockai.errors import DataFetchError

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


def normalise_history(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Return `raw` as a tidy, single-level, ascending OHLCV frame.

    yfinance returns a column MultiIndex when given more than one ticker, and
    occasionally for a single one too. Downstream code should never have to
    care, so flatten it here and validate what we actually need.

    Raises:
        DataFetchError: if the frame is empty or lacks a usable ``Close``.
    """
    if raw is None or raw.empty:
        raise DataFetchError(f"No price history returned for {ticker!r}.")

    df = raw.copy()

    if isinstance(df.columns, pd.MultiIndex):
        # Prefer the level that holds the OHLCV names; drop the ticker level.
        for level in range(df.columns.nlevels):
            names = set(df.columns.get_level_values(level))
            if names & set(REQUIRED_COLUMNS):
                df.columns = df.columns.get_level_values(level)
                break
        else:
            df.columns = df.columns.get_level_values(0)

    df = df.loc[:, ~df.columns.duplicated()]

    if "Close" not in df.columns:
        raise DataFetchError(
            f"Price history for {ticker!r} has no 'Close' column "
            f"(got: {', '.join(map(str, df.columns))})."
        )

    df = df.sort_index()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Close"])

    if df.empty:
        raise DataFetchError(f"Price history for {ticker!r} has no usable closes.")

    logger.debug("Normalised %d rows for %s", len(df), ticker)
    return df


def fetch_history(spec: FetchSpec) -> pd.DataFrame:
    """Fetch price history described by `spec`.

    Raises:
        DataFetchError: if yfinance is missing, the download fails, or the
            response contains no usable closing prices.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise DataFetchError(
            "yfinance is required to download prices. Install it with `pip install yfinance`."
        ) from exc

    logger.info("Fetching %s (period=%s, interval=%s)", spec.ticker, spec.period, spec.interval)
    try:
        raw = yf.download(
            spec.ticker,
            period=spec.period,
            interval=spec.interval,
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:  # yfinance raises a wide variety of network errors
        raise DataFetchError(f"Download failed for {spec.ticker!r}: {exc}") from exc

    return normalise_history(raw, spec.ticker)
