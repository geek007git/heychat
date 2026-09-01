"""Exception hierarchy for stockai.

Library code raises these instead of printing and returning ``None`` so that
callers can decide how to report failures. Only the CLI turns them into
human-readable messages.
"""


class StockAIError(Exception):
    """Base class for every error raised by this package."""


class DataFetchError(StockAIError):
    """Price history could not be retrieved, or came back unusable."""


class ModelError(StockAIError):
    """A model could not be fitted or asked for a prediction."""
