"""JForecast command-line interface.

Commands are added by each pipeline phase (ingest, forecast, optimize, backtest,
run, export) as they land. ``jforecast version`` is available from the scaffold on.
"""

from __future__ import annotations

import typer
from rich.console import Console

from jforecast import __version__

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


if __name__ == "__main__":
    app()
