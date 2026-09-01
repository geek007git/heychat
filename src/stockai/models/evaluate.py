"""Walk-forward backtesting and error metrics.

A prediction without an error bar is just a decoration, so the CLI always
reports how the chosen model scored against a naive baseline on data it had
not seen when it made each call.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from stockai.config import DEFAULT_TEST_FRACTION
from stockai.errors import ModelError
from stockai.models.base import Predictor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Metrics:
    """Error metrics for a set of one-step-ahead predictions."""

    mae: float
    rmse: float
    mape: float
    directional_accuracy: float
    n: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "mae": self.mae,
            "rmse": self.rmse,
            "mape": self.mape,
            "directional_accuracy": self.directional_accuracy,
            "n": self.n,
        }


@dataclass(frozen=True)
class Backtest:
    """Result of a walk-forward evaluation."""

    predictions: pd.Series
    actuals: pd.Series
    metrics: Metrics
    model_name: str


def compute_metrics(
    actuals: pd.Series, predictions: pd.Series, previous: pd.Series | None = None
) -> Metrics:
    """Score `predictions` against `actuals`.

    Args:
        actuals: Realised values.
        predictions: Model output, index-aligned with `actuals`.
        previous: The value known at prediction time, used for directional
            accuracy. Falls back to ``nan`` accuracy when omitted.
    """
    y = actuals.to_numpy(dtype="float64")
    p = predictions.to_numpy(dtype="float64")
    if len(y) != len(p):
        raise ValueError("actuals and predictions must be the same length")
    if len(y) == 0:
        raise ValueError("cannot compute metrics on an empty series")

    errors = p - y
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))

    # Skip zero actuals rather than dividing by them.
    nonzero = y != 0
    mape = (
        float(np.mean(np.abs(errors[nonzero] / y[nonzero])) * 100.0)
        if nonzero.any()
        else float("nan")
    )

    if previous is not None and len(previous) == len(y):
        base = previous.to_numpy(dtype="float64")
        # Ties count as "down", so a flat predictor such as the naive baseline
        # scores the share of down moves rather than a misleading 50%.
        actual_up = y > base
        predicted_up = p > base
        directional = float(np.mean(actual_up == predicted_up) * 100.0)
    else:
        directional = float("nan")

    return Metrics(mae=mae, rmse=rmse, mape=mape, directional_accuracy=directional, n=len(y))


def walk_forward(
    close: pd.Series,
    model: Predictor,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    refit_every: int = 1,
) -> Backtest:
    """Backtest `model` one step at a time over the tail of `close`.

    At every step the model sees only prices strictly before the point it is
    predicting, which is what makes the resulting metrics meaningful.

    Args:
        close: Full closing-price history, ascending by date.
        model: Predictor to evaluate. It is refitted in place as the window grows.
        test_fraction: Share of the series held out for testing (0 < f < 1).
        refit_every: Refit after this many steps; ``1`` refits every step.

    Raises:
        ModelError: if the series is too short to hold out a test window.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1 (exclusive)")
    if refit_every < 1:
        raise ValueError("refit_every must be at least 1")

    series = pd.Series(close, dtype="float64").dropna()
    n_test = max(1, int(len(series) * test_fraction))
    split = len(series) - n_test

    if split < model.min_observations:
        raise ModelError(
            f"Need at least {model.min_observations + n_test} observations to "
            f"backtest {model.name}, got {len(series)}."
        )

    predictions: list[float] = []
    for step, position in enumerate(range(split, len(series))):
        window = series.iloc[:position]
        if step % refit_every == 0:
            model.fit(window)
        predictions.append(float(model.predict_next(window)))

    actuals = series.iloc[split:]
    predicted = pd.Series(predictions, index=actuals.index, name=f"{model.name}_pred")
    previous = series.shift(1).iloc[split:]

    logger.debug("Backtested %s over %d steps", model.name, len(predicted))
    return Backtest(
        predictions=predicted,
        actuals=actuals,
        metrics=compute_metrics(actuals, predicted, previous),
        model_name=model.name,
    )
