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


@app.command()
def forecast(
    mode: str = typer.Option("cv", help="cv (validation split) or final (d_1914…d_1941)."),
    depts: str = typer.Option("", help="Comma-separated dept_id filter (empty = all)."),
    limit_series: int = typer.Option(
        None, help="Cap the number of series (pilot runs); default = all."
    ),
    n_jobs: int = typer.Option(1, "--n-jobs", help="StatsForecast worker processes."),
    with_arima: bool = typer.Option(
        False, "--with-arima", help="Add AutoARIMA(7) to the ensemble."
    ),
    no_conformal: bool = typer.Option(
        False,
        "--no-conformal",
        help="Skip conformal intervals (much faster; point forecasts only).",
    ),
    level: str = typer.Option("", help="Prediction-interval levels for final mode (e.g. 80,95)."),
) -> None:
    """Cross-validate the ensemble or produce the final-horizon forecast."""
    from jforecast.forecasting.crossval import run_cross_validation, run_final_forecast

    cfg = default_config()
    dept_list = [d for d in depts.split(",") if d] or None
    levels = [int(x) for x in level.split(",") if x] or None
    if mode == "cv":
        runs = run_cross_validation(
            cfg.paths, depts=dept_list, n_jobs=n_jobs, with_arima=with_arima,
            limit_series=limit_series, conformal=not no_conformal,
        )
        console.print("[green]✓[/green] cross-validation complete:")
    elif mode == "final":
        runs = run_final_forecast(
            cfg.paths, depts=dept_list, n_jobs=n_jobs, with_arima=with_arima,
            limit_series=limit_series, level=levels,
        )
        console.print("[green]✓[/green] final-horizon forecast complete:")
    else:
        raise typer.BadParameter("mode must be 'cv' or 'final'")
    for r in runs:
        console.print(f"   {r.group}: {r.n_series:,} series → {r.out_path.name}")


@app.command()
def evaluate(
    target: str = typer.Option(
        "final", help="final (validation-round WRMSSE) or cv (model diagnostics)."
    ),
    model: str = typer.Option("", help="Score only this model column (final mode)."),
) -> None:
    """Score forecasts: official WRMSSE + WAPE tables for the dashboard."""
    from jforecast.forecasting.evaluate import evaluate_cv
    from jforecast.forecasting.evaluate_final import evaluate_final

    cfg = default_config()
    if target == "final":
        console.print("[bold]Scoring validation round (official WRMSSE)…[/bold]")
        result = evaluate_final(cfg.paths, model=model or None)
        table = result.wrmsse_table[["model", "wrmsse"]]
        console.print(table.to_string(index=False))
        console.print(f"[green]✓[/green] artifacts → {result.out_dir}")
    elif target == "cv":
        tables = evaluate_cv(cfg.paths)
        console.print(tables.summary.to_string(index=False))
        console.print(f"[green]✓[/green] artifacts → {cfg.paths.processed}")
    else:
        raise typer.BadParameter("target must be 'final' or 'cv'")


@app.command()
def optimize(
    alpha: float = typer.Option(0.95, help="Service-level target α (Type I)."),
    seed: int = typer.Option(42, help="Bootstrap seed for empirical (s,S)."),
) -> None:
    """Build the per-series (Q,R)/(s,S) policy table from forecasts + warehouse."""
    from jforecast.policies.build import build_policies

    cfg = default_config()
    with console.status("Building policies (warehouse + ensemble forecasts)…"):
        table = build_policies(cfg.paths, alpha=alpha, seed=seed)
    counts = table.groupby("policy")["unique_id"].count()
    console.print(f"[green]✓[/green] {len(table):,} policies → policies.parquet")
    for kind, n in counts.items():
        console.print(f"   {kind}: {n:,}")


@app.command()
def backtest(
    seed: int = typer.Option(42, help="Simulation seed."),
    sample: int = typer.Option(60, help="Series count for the cost-curve sweep."),
    keep_ledger: bool = typer.Option(False, "--keep-ledger", help="Persist daily ledgers."),
) -> None:
    """Closed-loop SimPy backtest of optimized vs heuristic policies."""
    from jforecast.sim.backtest_harness import run_backtest

    cfg = default_config()
    with console.status("Running SimPy closed-loop backtest…"):
        kpis = run_backtest(cfg.paths, seed=seed, cost_curve_sample=sample,
                            keep_ledger=keep_ledger)
    summary = (
        kpis.groupby("policy_set")["total_cost"].sum()
    )
    console.print("[green]✓[/green] backtest complete:")
    for label, cost in summary.items():
        console.print(f"   {label}: total cost {cost:,.0f}")


if __name__ == "__main__":
    app()
