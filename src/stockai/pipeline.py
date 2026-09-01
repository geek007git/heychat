"""The fetch -> backtest -> forecast pipeline.

This module is the library's front door: the CLI is a thin argument parser on
top of :func:`run`, and tests exercise it directly by injecting a fetcher.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from stockai.config import (
    DEFAULT_HORIZON,
    DEFAULT_INTERVAL,
    DEFAULT_PERIOD,
    DEFAULT_TEST_FRACTION,
    FetchSpec,
)
from stockai.data import fetch_history
from stockai.models import Backtest, build_model, walk_forward
from stockai.models.base import Predictor

logger = logging.getLogger(__name__)

Fetcher = Callable[[FetchSpec], pd.DataFrame]


@dataclass(frozen=True)
class ForecastRun:
    """Everything one invocation produced."""

    ticker: str
    model_name: str
    history: pd.Series
    backtest: Backtest
    baseline: Backtest
    future: pd.Series

    @property
    def beats_baseline(self) -> bool:
        """Whether the chosen model's backtest MAE beat the naive baseline's."""
        return self.backtest.metrics.mae < self.baseline.metrics.mae

    def summary(self) -> dict[str, object]:
        """A JSON-serialisable summary of the run."""
        return {
            "ticker": self.ticker,
            "model": self.model_name,
            "last_close": float(self.history.iloc[-1]),
            "last_date": str(self.history.index[-1].date())
            if hasattr(self.history.index[-1], "date")
            else str(self.history.index[-1]),
            "metrics": self.backtest.metrics.as_dict(),
            "baseline_metrics": self.baseline.metrics.as_dict(),
            "beats_baseline": self.beats_baseline,
            "forecast": {
                str(index.date()) if hasattr(index, "date") else str(index): float(value)
                for index, value in self.future.items()
            },
        }


def future_index(history: pd.Series, horizon: int) -> pd.Index:
    """Build `horizon` labels continuing `history`'s index.

    For a DatetimeIndex this projects business days forward, which matches
    daily market data closely enough for a chart without pulling in a market
    calendar dependency.
    """
    last = history.index[-1]
    if isinstance(history.index, pd.DatetimeIndex):
        return pd.bdate_range(start=last, periods=horizon + 1, inclusive="right")
    return pd.RangeIndex(start=len(history), stop=len(history) + horizon)


def run(
    ticker: str,
    *,
    period: str = DEFAULT_PERIOD,
    interval: str = DEFAULT_INTERVAL,
    model: str | Predictor = "linear",
    horizon: int = DEFAULT_HORIZON,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    fetcher: Fetcher | None = None,
) -> ForecastRun:
    """Fetch history for `ticker`, backtest `model`, and forecast `horizon` steps.

    Args:
        ticker: Symbol to analyse, e.g. ``"AAPL"``.
        period: How much history to pull.
        interval: Bar size.
        model: Registered model name, or a ready-made :class:`Predictor`.
        horizon: Number of steps to forecast beyond the last observation.
        test_fraction: Share of history held out for the backtest.
        fetcher: Injection point for tests and alternative data sources.
            Resolved at call time, so it defaults to the live downloader.

    Raises:
        DataFetchError: if history cannot be retrieved.
        ModelError: if the history is too short for the model.
        KeyError: if `model` names an unregistered model.
    """
    spec = FetchSpec(ticker=ticker.upper().strip(), period=period, interval=interval)
    # Resolved here rather than as a default argument so the module attribute
    # stays patchable and callers can inject a different source.
    frame = (fetcher or fetch_history)(spec)
    history = frame["Close"].astype("float64")

    predictor = build_model(model) if isinstance(model, str) else model
    logger.info("Backtesting %s on %s", predictor.name, spec.ticker)
    backtest = walk_forward(history, predictor, test_fraction=test_fraction)

    baseline_model = build_model("naive")
    baseline = walk_forward(history, baseline_model, test_fraction=test_fraction)

    predictor.fit(history)
    values = predictor.forecast(history, horizon)
    future = pd.Series(
        values, index=future_index(history, horizon), name=f"{predictor.name}_forecast"
    )

    return ForecastRun(
        ticker=spec.ticker,
        model_name=predictor.name,
        history=history,
        backtest=backtest,
        baseline=baseline,
        future=future,
    )
