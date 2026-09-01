"""stockai — fetch historical prices, forecast them, and plot the result."""

from stockai.errors import DataFetchError, ModelError, StockAIError

__version__ = "0.2.0"

__all__ = ["StockAIError", "DataFetchError", "ModelError", "__version__"]
