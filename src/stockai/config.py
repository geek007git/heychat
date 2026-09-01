"""Tunable defaults, kept in one place so the CLI and library agree."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_PERIOD = "6mo"
DEFAULT_INTERVAL = "1d"
DEFAULT_HORIZON = 5
DEFAULT_LAGS = 5
DEFAULT_TEST_FRACTION = 0.2

#: Periods accepted by the Yahoo Finance backend.
VALID_PERIODS = (
    "1d",
    "5d",
    "1mo",
    "3mo",
    "6mo",
    "1y",
    "2y",
    "5y",
    "10y",
    "ytd",
    "max",
)

#: Intervals accepted by the Yahoo Finance backend.
VALID_INTERVALS = (
    "1m",
    "2m",
    "5m",
    "15m",
    "30m",
    "60m",
    "90m",
    "1h",
    "1d",
    "5d",
    "1wk",
    "1mo",
    "3mo",
)


@dataclass(frozen=True)
class FetchSpec:
    """What history to download for a ticker."""

    ticker: str
    period: str = DEFAULT_PERIOD
    interval: str = DEFAULT_INTERVAL

    def __post_init__(self) -> None:
        if not self.ticker or not self.ticker.strip():
            raise ValueError("ticker must be a non-empty string")
        if self.period not in VALID_PERIODS:
            raise ValueError(f"period {self.period!r} is not one of {', '.join(VALID_PERIODS)}")
        if self.interval not in VALID_INTERVALS:
            raise ValueError(
                f"interval {self.interval!r} is not one of {', '.join(VALID_INTERVALS)}"
            )
