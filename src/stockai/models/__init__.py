"""Predictors, plus a registry so the CLI can name them as strings."""

from __future__ import annotations

from collections.abc import Callable

from stockai.models.base import Predictor
from stockai.models.evaluate import Backtest, Metrics, compute_metrics, walk_forward
from stockai.models.linear import LinearLagPredictor
from stockai.models.naive import MovingAveragePredictor, NaivePredictor

#: Name -> zero-argument factory. Keep the keys stable; they are a CLI surface.
REGISTRY: dict[str, Callable[[], Predictor]] = {
    "naive": NaivePredictor,
    "sma": MovingAveragePredictor,
    "linear": LinearLagPredictor,
}

AVAILABLE_MODELS = tuple(REGISTRY)


def build_model(name: str) -> Predictor:
    """Instantiate the predictor registered under `name`.

    Raises:
        KeyError: if `name` is not a registered model.
    """
    try:
        factory = REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"Unknown model {name!r}. Available: {', '.join(AVAILABLE_MODELS)}."
        ) from None
    return factory()


__all__ = [
    "AVAILABLE_MODELS",
    "REGISTRY",
    "Backtest",
    "LinearLagPredictor",
    "Metrics",
    "MovingAveragePredictor",
    "NaivePredictor",
    "Predictor",
    "build_model",
    "compute_metrics",
    "walk_forward",
]
