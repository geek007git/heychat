"""Baselines that any real model has to beat."""

from __future__ import annotations

import pandas as pd

from stockai.models.base import Predictor


class NaivePredictor(Predictor):
    """Predict that tomorrow's close equals today's (a random walk).

    On daily equity prices this is a genuinely strong baseline. If a fancier
    model cannot beat it on the backtest, the fancier model is not adding
    anything.
    """

    name = "naive"
    min_observations = 1

    def fit(self, close: pd.Series) -> NaivePredictor:
        self._check_length(close)
        return self

    def predict_next(self, close: pd.Series) -> float:
        return float(self._check_length(close).iloc[-1])


class MovingAveragePredictor(Predictor):
    """Predict the mean of the last `window` closes."""

    name = "sma"

    def __init__(self, window: int = 5) -> None:
        if window < 1:
            raise ValueError("window must be at least 1")
        self.window = window
        self.min_observations = window

    def fit(self, close: pd.Series) -> MovingAveragePredictor:
        self._check_length(close)
        return self

    def predict_next(self, close: pd.Series) -> float:
        series = self._check_length(close)
        return float(series.iloc[-self.window :].mean())
