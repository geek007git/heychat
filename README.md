# heychat | Stock Data Plotting Prototype

A Python prototype that prompts for a ticker, fetches six months of daily price data with yfinance, and plots closing prices alongside a placeholder series.

| File | Role |
| --- | --- |
| [`main.py`](main.py) | Interactive ticker prompt and orchestration |
| [`stock_fetcher.py`](stock_fetcher.py) | Historical market-data download |
| [`predictor.py`](predictor.py) | Placeholder based on shifting the historical close series |
| [`plot_utils.py`](plot_utils.py) | Matplotlib comparison chart |

## Current status

The checked-in entry point imports from `model`, `data`, and `utils`, but the modules currently live at the repository root. Running `python main.py` from a fresh checkout therefore fails until the import paths or project layout are reconciled. Runtime dependencies used by the source include yfinance, NumPy, and matplotlib.

The placeholder uses the *next observed close*, so it is suitable only for demonstrating the plotting flow. It is not a forecast, trading signal, or validated model.
