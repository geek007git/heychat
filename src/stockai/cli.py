"""Command-line interface.

Everything here is presentation: parse arguments, call
:func:`stockai.pipeline.run`, format the result, and translate exceptions into
exit codes. No forecasting logic lives in this module.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence

from stockai import __version__
from stockai.config import (
    DEFAULT_HORIZON,
    DEFAULT_INTERVAL,
    DEFAULT_PERIOD,
    DEFAULT_TEST_FRACTION,
    VALID_INTERVALS,
    VALID_PERIODS,
)
from stockai.errors import StockAIError
from stockai.models import AVAILABLE_MODELS
from stockai.pipeline import ForecastRun, run

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INTERRUPTED = 130

logger = logging.getLogger("stockai")


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="stockai",
        description=(
            "Fetch historical closing prices, backtest a forecasting model on "
            "held-out data, and forecast the next few sessions."
        ),
        epilog="Educational tool. Not investment advice.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("ticker", nargs="?", help="Ticker symbol, e.g. AAPL")
    parser.add_argument(
        "-m",
        "--model",
        choices=AVAILABLE_MODELS,
        default="linear",
        help="Forecasting model to use",
    )
    parser.add_argument(
        "-p",
        "--period",
        choices=VALID_PERIODS,
        default=DEFAULT_PERIOD,
        metavar="PERIOD",
        help="How much history to download",
    )
    parser.add_argument(
        "-i",
        "--interval",
        choices=VALID_INTERVALS,
        default=DEFAULT_INTERVAL,
        metavar="INTERVAL",
        help="Bar size",
    )
    parser.add_argument(
        "-n",
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON,
        help="Number of steps to forecast",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=DEFAULT_TEST_FRACTION,
        help="Share of history held out for the backtest",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="Save the plot to this file instead of opening a window",
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip plotting entirely")
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print the result as JSON instead of a table",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    parser.add_argument("--version", action="version", version=f"stockai {__version__}")
    return parser


def format_report(result: ForecastRun) -> str:
    """Render `result` as a human-readable report."""
    metrics = result.backtest.metrics
    baseline = result.baseline.metrics
    lines = [
        "",
        f"{result.ticker} - {result.model_name} model",
        "-" * 46,
        f"Last close        {result.history.iloc[-1]:>12,.2f}",
        f"History           {len(result.history):>12,} bars",
        "",
        f"Backtest ({metrics.n} held-out steps, one-step-ahead)",
        f"  MAE             {metrics.mae:>12,.3f}   (naive {baseline.mae:,.3f})",
        f"  RMSE            {metrics.rmse:>12,.3f}   (naive {baseline.rmse:,.3f})",
        f"  MAPE            {metrics.mape:>11,.2f}%   (naive {baseline.mape:,.2f}%)",
        f"  Direction       {metrics.directional_accuracy:>11,.1f}%   "
        f"(naive {baseline.directional_accuracy:,.1f}%)",
        "",
        "  "
        + (
            "Beats the naive random-walk baseline."
            if result.beats_baseline
            else "Does NOT beat the naive random-walk baseline; treat with suspicion."
        ),
        "",
        "Forecast",
    ]
    for index, value in result.future.items():
        label = index.date() if hasattr(index, "date") else index
        lines.append(f"  {label}    {value:>12,.2f}")
    lines += ["", "Educational tool. Not investment advice.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    ticker = args.ticker
    if not ticker:
        try:
            ticker = input("Enter stock ticker (e.g. AAPL, TSLA): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return EXIT_INTERRUPTED
    if not ticker:
        print("No ticker given.", file=sys.stderr)
        return EXIT_ERROR

    try:
        result = run(
            ticker,
            period=args.period,
            interval=args.interval,
            model=args.model,
            horizon=args.horizon,
            test_fraction=args.test_fraction,
        )
    except KeyboardInterrupt:
        print()
        return EXIT_INTERRUPTED
    except (StockAIError, ValueError, KeyError) as exc:
        # KeyError's repr adds quotes; str() on our message is already readable.
        message = exc.args[0] if exc.args else str(exc)
        print(f"Error: {message}", file=sys.stderr)
        logger.debug("Failed run", exc_info=True)
        return EXIT_ERROR

    if args.as_json:
        print(json.dumps(result.summary(), indent=2))
    else:
        print(format_report(result))

    if not args.no_plot:
        try:
            from stockai.viz import plot_forecast

            path = plot_forecast(
                result.history,
                backtest_predictions=result.backtest.predictions,
                future=result.future,
                ticker=result.ticker,
                model_name=result.model_name,
                output=args.output,
                show=args.output is None,
            )
            if path is not None and not args.as_json:
                print(f"Plot saved to {path}\n")
        except ImportError as exc:
            print(f"Plotting unavailable ({exc}). Use --no-plot.", file=sys.stderr)

    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
