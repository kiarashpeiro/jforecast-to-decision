"""JForecast command-line interface.

Commands are added by each pipeline phase as they land (forecast, optimize,
backtest, run, export). ``version`` and ``ingest`` are available from Phase 2 on.
"""

from __future__ import annotations

import typer
from rich.console import Console

from jforecast import __version__
from jforecast.config import default_config

app = typer.Typer(
    name="jforecast",
    help="Forecast-to-decision inventory platform.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def version() -> None:
    """Print the installed jforecast version."""
    console.print(f"jforecast [bold]{__version__}[/bold]")


@app.command()
def ingest(
    from_kaggle: bool = typer.Option(
        False, "--from-kaggle", help="Download the M5 bundle from Kaggle if raw files are missing."
    ),
    evaluation: bool = typer.Option(
        False, "--evaluation", help="Also ingest sales_train_evaluation.csv (d_1914…d_1941)."
    ),
) -> None:
    """Build the canonical long-format Parquet store from the raw M5 CSVs."""
    from jforecast.data.ingest import ensure_raw, ingest

    cfg = default_config()
    if from_kaggle:
        with console.status("Ensuring raw M5 files…"):
            ensure_raw(cfg.paths, evaluation=evaluation)
    with console.status("Ingesting (DuckDB UNPIVOT → Parquet)…"):
        result = ingest(cfg.paths, evaluation=evaluation)
    console.print(
        f"[green]✓[/green] {result.n_rows:,} rows · "
        f"{result.n_series:,} series · {result.n_days} days "
        f"→ {result.sales_long.name}"
    )


if __name__ == "__main__":
    app()
