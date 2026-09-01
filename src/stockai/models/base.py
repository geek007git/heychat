"""Model interface shared by every predictor.

The contract is deliberately narrow: a model is fitted on a closing-price
series and can then predict the *next* value given a history that ends at
"now". That shape is what makes walk-forward backtesting and recursive
multi-step forecasting possible without leaking future data — the flaw in the
original ``Close.shift(-1)`` implementation, which simply reported tomorrow's
real price as its "prediction".
"""

from __future__ import annotations

import abc

import pandas as pd

from stockai.errors import ModelError


class Predictor(abc.ABC):
    """Base class for one-step-ahead closing-price predictors."""

    #: Short identifier used by the CLI and in plot labels.
    name: str = "predictor"

    #: Minimum number of observations the model needs before it can be fitted.
    min_observations: int = 2

    @abc.abstractmethod
    def fit(self, close: pd.Series) -> Predictor:
        """Fit on `close` and return ``self``."""

    @abc.abstractmethod
    def predict_next(self, close: pd.Series) -> float:
        """Predict the value that follows the end of `close`."""

    def forecast(self, close: pd.Series, horizon: int) -> list[float]:
        """Recursively forecast `horizon` steps beyond the end of `close`.

        Each prediction is appended to the working history and fed back in, so
        step *n* only ever sees real data plus the model's own earlier output.
        """
        if horizon < 1:
            raise ValueError("horizon must be at least 1")

        history = pd.Series(close, dtype="float64").copy()
        out: list[float] = []
        for _ in range(horizon):
            value = float(self.predict_next(history))
            out.append(value)
            # Positional index keeps this independent of the calendar; the
            # caller re-attaches real future dates.
            history = pd.concat([history, pd.Series([value])], ignore_index=True)
        return out

    def _check_length(self, close: pd.Series) -> pd.Series:
        """Validate and clean `close`, raising :class:`ModelError` if unusable."""
        series = pd.Series(close, dtype="float64").dropna()
        if len(series) < self.min_observations:
            raise ModelError(
                f"{self.name} needs at least {self.min_observations} observations, "
                f"got {len(series)}."
            )
        return series
