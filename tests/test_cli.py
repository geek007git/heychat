import json

import pytest

from stockai import cli
from stockai.config import FetchSpec
from stockai.errors import DataFetchError


@pytest.fixture(autouse=True)
def stub_network(monkeypatch, ohlcv):
    """Point the CLI's pipeline at synthetic data instead of Yahoo Finance."""

    def fake_fetch(spec: FetchSpec):
        return ohlcv

    monkeypatch.setattr("stockai.pipeline.fetch_history", fake_fetch)


@pytest.fixture(autouse=True)
def headless(monkeypatch):
    """Force a non-interactive backend so no test can block on a GUI window."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda *a, **k: None)


class TestParser:
    def test_defaults(self):
        args = cli.build_parser().parse_args(["AAPL"])
        assert args.model == "linear"
        assert args.horizon == 5
        assert args.as_json is False

    def test_short_flags(self):
        args = cli.build_parser().parse_args(
            ["MSFT", "-m", "naive", "-p", "1y", "-n", "3", "-o", "out.png"]
        )
        assert (args.model, args.period, args.horizon, args.output) == (
            "naive",
            "1y",
            3,
            "out.png",
        )

    def test_rejects_unknown_model(self, capsys):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(["AAPL", "-m", "nope"])


class TestMain:
    def test_happy_path_text_output(self, capsys):
        assert cli.main(["AAPL", "--no-plot"]) == cli.EXIT_OK
        out = capsys.readouterr().out
        assert "AAPL" in out
        assert "Backtest" in out
        assert "Not investment advice" in out

    def test_json_output_parses(self, capsys):
        assert cli.main(["AAPL", "--no-plot", "--json", "-n", "2"]) == cli.EXIT_OK
        payload = json.loads(capsys.readouterr().out)
        assert payload["ticker"] == "AAPL"
        assert len(payload["forecast"]) == 2
        assert "mae" in payload["metrics"]

    def test_saves_plot_to_file(self, tmp_path, capsys):
        target = tmp_path / "nested" / "plot.png"
        assert cli.main(["AAPL", "-o", str(target)]) == cli.EXIT_OK
        assert target.exists() and target.stat().st_size > 0
        assert "Plot saved" in capsys.readouterr().out

    def test_prompts_when_ticker_omitted(self, monkeypatch, capsys):
        monkeypatch.setattr("builtins.input", lambda _: "  tsla  ")
        assert cli.main(["--no-plot"]) == cli.EXIT_OK
        assert "TSLA" in capsys.readouterr().out

    def test_blank_prompt_is_an_error(self, monkeypatch, capsys):
        monkeypatch.setattr("builtins.input", lambda _: "")
        assert cli.main(["--no-plot"]) == cli.EXIT_ERROR
        assert "No ticker" in capsys.readouterr().err

    def test_eof_at_prompt_is_not_a_crash(self, monkeypatch):
        def raise_eof(_):
            raise EOFError

        monkeypatch.setattr("builtins.input", raise_eof)
        assert cli.main(["--no-plot"]) == cli.EXIT_INTERRUPTED

    def test_fetch_error_is_reported_cleanly(self, monkeypatch, capsys):
        def broken(spec):
            raise DataFetchError("ticker not found")

        monkeypatch.setattr("stockai.pipeline.fetch_history", broken)
        assert cli.main(["ZZZZ", "--no-plot"]) == cli.EXIT_ERROR
        err = capsys.readouterr().err
        assert "Error: ticker not found" in err
        assert "Traceback" not in err

    def test_too_short_history_is_reported_cleanly(self, monkeypatch, capsys, ohlcv_factory):
        monkeypatch.setattr("stockai.pipeline.fetch_history", lambda spec: ohlcv_factory(n=4))
        assert cli.main(["AAPL", "--no-plot"]) == cli.EXIT_ERROR
        assert "Error:" in capsys.readouterr().err

    def test_keyboard_interrupt_exit_code(self, monkeypatch):
        def interrupt(spec):
            raise KeyboardInterrupt

        monkeypatch.setattr("stockai.pipeline.fetch_history", interrupt)
        assert cli.main(["AAPL", "--no-plot"]) == cli.EXIT_INTERRUPTED

    def test_version_flag(self, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main(["--version"])
        assert exc.value.code == 0
        assert "stockai" in capsys.readouterr().out
