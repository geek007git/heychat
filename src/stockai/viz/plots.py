"""Matplotlib rendering for a forecast run.

The backend is chosen at call time, not import time: selecting ``Agg`` on
import would make interactive use impossible, while assuming a GUI backend
would crash on a headless server. :func:`plot_forecast` picks based on whether
it was asked to write a file or open a window.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def plot_forecast(
    history: pd.Series,
    backtest_predictions: pd.Series | None = None,
    future: pd.Series | None = None,
    *,
    ticker: str = "",
    model_name: str = "",
    output: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot history, backtest predictions and the forward forecast.

    Args:
        history: Actual closing prices.
        backtest_predictions: One-step-ahead predictions over the test window.
        future: Forecast beyond the end of `history`.
        ticker: Symbol, used in the title.
        model_name: Model identifier, used in the legend.
        output: If given, save the figure here instead of opening a window.
        show: Open an interactive window. Ignored when `output` is set.

    Returns:
        The path written, or ``None`` when the figure was only displayed.
    """
    import matplotlib

    if output is not None:
        matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.plot(history.index, history.to_numpy(), label="Actual close", linewidth=1.6)

    if backtest_predictions is not None and not backtest_predictions.empty:
        ax.plot(
            backtest_predictions.index,
            backtest_predictions.to_numpy(),
            label=f"{model_name} backtest" if model_name else "Backtest",
            linewidth=1.4,
            linestyle="--",
        )
        ax.axvline(
            backtest_predictions.index[0],
            color="grey",
            linewidth=1.0,
            linestyle=":",
            alpha=0.8,
        )
        ax.annotate(
            "test window starts",
            xy=(backtest_predictions.index[0], ax.get_ylim()[0]),
            xytext=(4, 8),
            textcoords="offset points",
            fontsize=8,
            color="grey",
        )

    if future is not None and not future.empty:
        # Join the forecast to the last real observation so the line is continuous.
        bridge = pd.concat([history.iloc[-1:], future])
        ax.plot(
            bridge.index,
            bridge.to_numpy(),
            label=f"{model_name} forecast" if model_name else "Forecast",
            linewidth=1.8,
            marker="o",
            markersize=3.5,
        )

    ax.set_title(f"{ticker} closing price and forecast".strip())
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()

    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info("Wrote plot to %s", path)
        return path

    if show:  # pragma: no cover - requires a display
        plt.show()
    plt.close(fig)
    return None
