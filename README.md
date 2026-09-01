# stockai

A small, honest stock-price forecasting tool: download historical closes,
**backtest** a model on data it has not seen, compare it against a naive
baseline, and plot the forecast.

> Educational project. Not investment advice.

## Why the backtest matters

The original version of this project "predicted" prices with
`df['Close'].shift(-1)` — that is, it reported *tomorrow's actual price* as its
prediction. It looked flawless on a chart and was worth nothing on real unseen
data.

Everything here is built to make that class of mistake impossible:

- A model's only prediction method is `predict_next(history)`, which returns the
  value **following** the end of `history`. It is never handed the answer.
- Multi-step forecasts recurse on the model's own output, not on real future data.
- Every run is scored by walk-forward backtesting on a held-out tail, and printed
  next to a naive random-walk baseline. If the model does not beat the baseline,
  the report says so out loud.

## Install

```bash
git clone https://github.com/geek007git/heychat.git
cd heychat
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Requires Python 3.10+.

## Usage

```bash
stockai AAPL                        # backtest, forecast 5 days, open a plot
stockai TSLA -m naive -n 10         # different model, longer horizon
stockai MSFT -p 2y -o msft.png      # 2 years of history, save the chart
stockai NVDA --json --no-plot       # machine-readable output, no chart
stockai                             # prompts for a ticker
```

Also runnable without installing: `python -m stockai AAPL`.

```
AAPL - linear model
----------------------------------------------
Last close              191.63
History                    200 bars

Backtest (40 held-out steps, one-step-ahead)
  MAE                    2.093   (naive 2.074)
  RMSE                   2.585   (naive 2.584)
  MAPE                   1.18%   (naive 1.17%)
  Direction              47.5%   (naive 35.0%)

  Does NOT beat the naive random-walk baseline; treat with suspicion.

Forecast
  2024-10-07          191.51
  ...
```

That output is typical, and it is the point: on daily equity closes, a random
walk is very hard to beat. A tool that always claims to beat it is lying.

### Options

| Flag | Default | Meaning |
| --- | --- | --- |
| `-m, --model` | `linear` | `naive`, `sma`, or `linear` |
| `-p, --period` | `6mo` | History to download (`1mo` … `max`) |
| `-i, --interval` | `1d` | Bar size (`1m` … `3mo`) |
| `-n, --horizon` | `5` | Steps to forecast |
| `--test-fraction` | `0.2` | Share of history held out for the backtest |
| `-o, --output` | – | Save the plot instead of opening a window |
| `--no-plot` | off | Skip plotting |
| `--json` | off | JSON instead of a table |
| `-v, --verbose` | off | Debug logging |

## Models

| Name | Description |
| --- | --- |
| `naive` | Tomorrow equals today (random walk). The baseline to beat. |
| `sma` | Mean of the last *n* closes. |
| `linear` | Ridge-regularised least squares on the last *n* **log returns**, converted back to a price. Returns are modelled rather than price levels because price levels are non-stationary. |

## Library use

```python
from stockai.pipeline import run

result = run("AAPL", model="linear", horizon=5)
print(result.backtest.metrics.mae, result.beats_baseline)
print(result.future)
```

Errors are raised, not printed: `DataFetchError` and `ModelError`, both under
`StockAIError`. Only the CLI converts them into messages and exit codes.

`run()` takes a `fetcher` callable, so you can plug in your own data source:

```python
run("AAPL", fetcher=lambda spec: my_dataframe)   # any OHLCV DataFrame
```

## Layout

```
src/stockai/
├── cli.py            argument parsing, report formatting, exit codes
├── pipeline.py       fetch -> backtest -> forecast orchestration
├── config.py         defaults and the validated FetchSpec
├── errors.py         exception hierarchy
├── data/fetcher.py   yfinance download + column normalisation
├── models/
│   ├── base.py       Predictor ABC and recursive forecasting
│   ├── naive.py      naive and moving-average baselines
│   ├── linear.py     ridge regression on lagged log returns
│   └── evaluate.py   walk-forward backtest and metrics
└── viz/plots.py      matplotlib rendering (headless-safe)
```

Each layer depends only on the ones below it, so models are testable without
network access and the pipeline is testable without matplotlib.

## Development

```bash
pytest                      # 100 tests, all offline
pytest --cov=stockai
ruff check . && ruff format .
```

No test touches the network: fixtures generate deterministic synthetic OHLCV
data, and the fetcher is injected. `yfinance` is imported lazily, so the suite
runs even without it installed.

## Extending

Add a model by subclassing `Predictor` and registering it:

```python
# src/stockai/models/mine.py
from stockai.models.base import Predictor

class MyPredictor(Predictor):
    name = "mine"
    min_observations = 30

    def fit(self, close):
        self._check_length(close)
        ...
        return self

    def predict_next(self, close):
        return float(...)          # must not look past the end of `close`
```

Then add `"mine": MyPredictor` to `REGISTRY` in `src/stockai/models/__init__.py`.
It is picked up by the CLI, the backtester, and the shared contract tests in
`tests/test_models.py` - including the one that asserts a model cannot see the
future.

## License

MIT — see [LICENSE](LICENSE).
