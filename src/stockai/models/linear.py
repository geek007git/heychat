"""A small, dependency-light linear model on lagged returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stockai.config import DEFAULT_LAGS
from stockai.errors import ModelError
from stockai.models.base import Predictor


class LinearLagPredictor(Predictor):
    """Ridge-regularised least squares on the last `lags` log returns.

    Modelling *returns* rather than raw prices matters: price levels are
    non-stationary, so regressing price on lagged price mostly rediscovers
    "tomorrow ≈ today" with badly scaled coefficients. Fitting returns keeps
    the design matrix stationary and the coefficients interpretable.

    The prediction is converted back to a price level with
    ``last_close * exp(predicted_log_return)``.
    """

    name = "linear"

    def __init__(self, lags: int = DEFAULT_LAGS, ridge: float = 1e-4) -> None:
        if lags < 1:
            raise ValueError("lags must be at least 1")
        if ridge < 0:
            raise ValueError("ridge must be non-negative")
        self.lags = lags
        self.ridge = ridge
        # Need lags+1 returns to build one training row, and one extra price
        # to turn prices into returns at all.
        self.min_observations = lags + 3
        self.coefficients_: np.ndarray | None = None

    @staticmethod
    def _log_returns(series: pd.Series) -> np.ndarray:
        values = series.to_numpy(dtype="float64")
        if np.any(values <= 0):
            raise ModelError(
                "LinearLagPredictor requires strictly positive prices (it models log returns)."
            )
        return np.diff(np.log(values))

    def _design_matrix(self, returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Build (X, y) where each row of X is `lags` returns predicting the next."""
        rows = len(returns) - self.lags
        if rows < 1:
            raise ModelError(
                f"Not enough history for {self.lags} lags: need "
                f"{self.lags + 2} prices, have {len(returns) + 1}."
            )
        X = np.lib.stride_tricks.sliding_window_view(returns, self.lags)[:rows]
        y = returns[self.lags :]
        # Prepend an intercept column.
        X = np.column_stack([np.ones(rows), X])
        return X, y

    def fit(self, close: pd.Series) -> LinearLagPredictor:
        series = self._check_length(close)
        X, y = self._design_matrix(self._log_returns(series))

        # Closed-form ridge solution; the intercept is left unpenalised.
        penalty = self.ridge * np.eye(X.shape[1])
        penalty[0, 0] = 0.0
        try:
            self.coefficients_ = np.linalg.solve(X.T @ X + penalty, X.T @ y)
        except np.linalg.LinAlgError as exc:
            raise ModelError(f"Failed to fit {self.name}: {exc}") from exc
        return self

    def predict_next(self, close: pd.Series) -> float:
        if self.coefficients_ is None:
            raise ModelError("Call fit() before predict_next().")

        series = self._check_length(close)
        returns = self._log_returns(series)
        if len(returns) < self.lags:
            raise ModelError(f"Need {self.lags} recent returns to predict, got {len(returns)}.")

        features = np.concatenate([[1.0], returns[-self.lags :]])
        predicted_return = float(features @ self.coefficients_)
        # Guard against an exploding recursive forecast on pathological fits.
        predicted_return = float(np.clip(predicted_return, -0.5, 0.5))
        return float(series.iloc[-1] * np.exp(predicted_return))
