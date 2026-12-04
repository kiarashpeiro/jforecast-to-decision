"""JForecast command-line interface.

One command per pipeline stage, in run order::

    jforecast ingest --from-kaggle --evaluation   # M5 CSVs → Parquet store
    jforecast forecast --mode final --n-jobs 4    # 10 models, d_1914…d_1941
    jforecast verify-weights --official <csv>     # recomputed vs official weights
    jforecast evaluate --target final             # official WRMSSE + WAPE scoreboard
    jforecast forecast --mode cv --sample-series 3000 --windows 3   # rolling-origin CV
    jforecast ensemble                           # pick the combination rule on CV, apply once
    jforecast optimize                           # analytical + cost-optimised policies per series
    jforecast backtest                            # closed-loop backtest, three policy sets
    jforecast export                              # dashboard seed JSONs

``jforecast evaluate --target cv`` summarises the rolling-origin windows per
model; ``--target final`` re-scores the validation round (including the
CV-selected combination once ``jforecast ensemble`` has run).
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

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
    mode: str = typer.Option(
        "final", help="final (official validation round) or cv (rolling-origin sample)."
    ),
    depts: str = typer.Option("", help="Comma-separated dept_id filter (empty = all)."),
    sample_series: int = typer.Option(
        None,
        "--sample-series",
        help="cv only: stratified random sample of N series (default: all).",
    ),
    sample_seed: int = typer.Option(42, "--sample-seed", help="Seed of the stratified sample."),
    windows: int = typer.Option(
        1, "--windows", help="cv only: number of rolling-origin windows (step = 28 days)."
    ),
    n_jobs: int = typer.Option(1, "--n-jobs", help="StatsForecast worker processes."),
    with_arima: bool = typer.Option(
        False, "--with-arima", help="Add AutoARIMA(7) to the ensemble (slow at full scale)."
    ),
    level: str = typer.Option(
        "", "--level", help="final only: prediction-interval levels (e.g. 80,95)."
    ),
) -> None:
    """Run the 10-model StatsForecast ensemble."""
    from jforecast.forecasting.crossval import run_forecast

    cfg = default_config()
    levels = [int(x) for x in level.split(",") if x] or None
    runs = run_forecast(
        cfg.paths,
        mode,
        depts=[d for d in depts.split(",") if d] or None,
        sample_series=sample_series,
        sample_seed=sample_seed,
        n_windows=windows,
        n_jobs=n_jobs,
        with_arima=with_arima,
        level=levels,
    )
    console.print(f"[green]✓[/green] {mode} forecast complete:")
    for r in runs:
        console.print(f"   {r.group}: {r.n_series:,} series → {r.out_path.name}")


@app.command()
def verify_weights(
    official: str = typer.Option(
        "",
        "--official",
        help="Path to an official weights_validation.csv to compare against (optional).",
    ),
) -> None:
    """Recompute the official M5 weights from the ingested data and check them."""
    from jforecast.forecasting.weights import compare_with_official, load_weights

    cfg = default_config()
    weights = load_weights(cfg.paths, recompute=True)
    sums = weights.groupby("Level_id", sort=False)["weight"].sum()
    console.print(
        f"[green]✓[/green] {len(weights):,} weights recomputed · "
        f"{len(sums)} levels · per-level sums in "
        f"[{sums.min():.12f}, {sums.max():.12f}]"
    )
    if not official:
        console.print(
            "   (pass --official <weights_validation.csv> to compare with the committee's file)"
        )
        return
    result = compare_with_official(weights, Path(official))
    table = Table(title="Recomputed vs official weights")
    table.add_column("check")
    table.add_column("value", justify="right")
    table.add_row("official rows", f"{result.n_official:,}")
    table.add_row("computed rows", f"{result.n_computed:,}")
    table.add_row("keys missing in computed", str(result.n_keys_missing_in_computed))
    table.add_row("keys missing in official", str(result.n_keys_missing_in_official))
    table.add_row("max |weight difference|", f"{result.max_abs_weight_diff:.3e}")
    table.add_row("max |dollar-sales difference|", f"{result.max_abs_dollar_diff:.3e}")
    table.add_row("weights differing by > 1e-9", str(result.n_weight_mismatches))
    console.print(table)


@app.command()
def evaluate(
    target: str = typer.Option(
        "final", help="final (official WRMSSE scoreboard) or cv (rolling-origin diagnostics)."
    ),
    model: str = typer.Option("", help="final only: score just this model column."),
) -> None:
    """Score forecasts: official WRMSSE + WAPE tables for the dashboard."""
    from jforecast.forecasting.evaluate import evaluate_cv
    from jforecast.forecasting.evaluate_final import evaluate_final

    cfg = default_config()
    if target == "final":
        console.print("[bold]Scoring the validation round (official WRMSSE)…[/bold]")
        result = evaluate_final(cfg.paths, models=[model] if model else None)
        console.print(
            result.wrmsse_table[["model", "wrmsse", "wape", "n_unscored"]].to_string(
                index=False, float_format=lambda v: f"{v:.4f}"
            )
        )
        console.print(f"[green]✓[/green] artifacts → {result.out_dir}")
    elif target == "cv":
        result = evaluate_cv(cfg.paths)
        console.print(result.summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        console.print(f"[green]✓[/green] artifacts → {result.out_dir}")
    else:
        raise typer.BadParameter("target must be 'final' or 'cv'")


@app.command()
def ensemble() -> None:
    """Choose the combination rule on rolling-origin CV; apply it once to the round."""
    from jforecast.forecasting.ensemble import RULES, select_rule, write_selection

    cfg = default_config()
    with console.status(f"Scoring {len(RULES)} combination rules on the CV windows…"):
        selection = select_rule(cfg.paths)
        write_selection(cfg.paths, selection)

    table = Table(title=f"Combination rules on rolling-origin CV — selected: {selection.name}")
    for column in ("rule", "rmsse", "wape"):
        table.add_column(column, justify="right" if column != "rule" else "left")
    for rec in selection.ranking.itertuples(index=False):
        table.add_row(
            f"[bold]{rec.rule}[/bold]" if rec.rule == selection.name else rec.rule,
            f"{rec.rmsse:.4f}",
            f"{rec.wape:.4f}",
        )
    console.print(table)
    console.print(f"[green]✓[/green] {selection.name}: {selection.description}")
    console.print("   → selected_point.parquet · selected_rule.json · cv_rule_scores.csv")
    console.print("   next: `jforecast evaluate --target final` scores it on the validation round")


def _point_column(paths, point: str) -> str:
    """Resolve the point forecast: the CV-selected rule when it exists."""
    from jforecast.forecasting.evaluate_final import SELECTED, SELECTED_FILE

    if point:
        return point
    return SELECTED if (paths.processed / SELECTED_FILE).exists() else "Ensemble"


@app.command()
def optimize(
    alpha: float = typer.Option(0.95, help="Nominal cycle service level of the analytical policy."),
    lead_time: int = typer.Option(3, "--lead-time", help="Supplier lead time in days."),
    deterministic_lead: bool = typer.Option(
        False, "--deterministic-lead", help="Fixed lead time instead of the {L−1, L, L+1} model."
    ),
    holding_rate: float = typer.Option(
        0.20, "--holding-rate", help="Annual holding cost as a fraction of unit price."
    ),
    lost_margin: float = typer.Option(
        0.30, "--lost-margin", help="Cost of a lost sale as a fraction of unit price."
    ),
    order_cost: float = typer.Option(0.50, "--order-cost", help="Fixed cost per order placed."),
    point: str = typer.Option(
        "",
        "--point",
        help="Point forecast setting the demand rate: Selected (default when available), "
        "Ensemble, or a model column.",
    ),
    seed: int = typer.Option(42, help="Seed of the common-random-number table."),
) -> None:
    """Build the per-series policy table (analytical + simulation-optimised)."""
    from jforecast.policies.build import PolicyAssumptions, build_policies

    cfg = default_config()
    assumptions = PolicyAssumptions(
        annual_holding_rate=holding_rate,
        lost_margin_rate=lost_margin,
        ordering_cost_fixed=order_cost,
        lead_time_days=lead_time,
        lead_time_stochastic=not deterministic_lead,
        point_column=_point_column(cfg.paths, point),
    )
    with console.status("Building policies (warehouse + point forecast + in-sample search)…"):
        table = build_policies(cfg.paths, assumptions, seed=seed)
    console.print(f"[green]✓[/green] {len(table):,} policies → policies.parquet")
    for kind, n in table.groupby("policy")["unique_id"].count().items():
        console.print(f"   {kind}: {n:,}")
    optimizable = table["optimizable"]
    switched = int(table["switched"].sum())
    console.print(
        f"   optimised (in-sample gain > {assumptions.min_improvement:.0%}): "
        f"{switched:,} of {int(optimizable.sum()):,} optimisable series · "
        f"{int(table['at_upper_bound'].sum()):,} at the top of the search grid"
    )
    if switched:
        gain = table.loc[table["switched"], "in_sample_improvement"]
        console.print(
            f"   in-sample cost reduction of the switched series: "
            f"median {gain.median():.1%}, mean {gain.mean():.1%}"
        )
    console.print(
        f"   dormant (no sales in the last {assumptions.history_days} days, analytical policy "
        f"kept): {int((~optimizable).sum()):,} · "
        f"price imputed: {int(table['price_imputed'].sum()):,}"
    )


@app.command()
def backtest(
    seed: int = typer.Option(42, help="Seed of the common-random-number table."),
    engine: str = typer.Option("simpy", help="Authoritative engine: simpy or vectorized."),
    warmup: int = typer.Option(365, help="Training days simulated before the scored window."),
    curve_sample: int = typer.Option(60, help="Series in the in-sample cost-curve sweep."),
    skip_crosscheck: bool = typer.Option(
        False, "--skip-crosscheck", help="Do not replay every lane on the other engine."
    ),
    ledger: str = typer.Option(
        "", "--ledger", help="Comma-separated unique_ids whose scored-window ledger is kept."
    ),
) -> None:
    """Closed-loop backtest of analytical vs optimised vs heuristic policies."""
    from jforecast.sim.backtest_harness import BacktestConfig, run_backtest

    cfg = default_config()
    config = BacktestConfig(
        warmup_days=warmup,
        engine=engine,
        crosscheck=not skip_crosscheck,
        cost_curve_sample=curve_sample,
        ledger_series=tuple(u for u in ledger.split(",") if u),
    )
    with console.status(f"Replaying {config.engine} engine over the scored window…"):
        result = run_backtest(cfg.paths, config=config, seed=seed)

    def fmt(value: float) -> str:
        return f"{value:,.4f}"

    summary = result.summary.drop(
        columns=[c for c in result.summary.columns if c.endswith("_share")]
    )
    console.print("[bold]Scored window, by policy set[/bold]")
    console.print(summary.to_string(index=False, float_format=fmt))
    console.print("[bold]Paired cost differences (bootstrap 95% CI over series)[/bold]")
    console.print(result.comparison.to_string(index=False, float_format=fmt))
    console.print(f"[green]✓[/green] artifacts → {result.out_dir}")


@app.command()
def export(
    n_series: int = typer.Option(12, help="Series snapshots for forecast-vs-actual."),
    history_days: int = typer.Option(
        90, help="Training days shown before the scored window in the snapshots."
    ),
    policy_rows: int = typer.Option(300, help="Rows of the policy explorer sample."),
    point: str = typer.Option(
        "",
        "--point",
        help="Point forecast the dashboard features: Selected (default when available) or a "
        "model column such as Ensemble.",
    ),
) -> None:
    """Export dashboard seed JSONs (aggregates + small samples; no raw data)."""
    from jforecast.reporting.export_dashboard import ExportConfig, export_dashboard

    cfg = default_config()
    column = _point_column(cfg.paths, point)
    out = export_dashboard(
        cfg.paths,
        ExportConfig(
            n_snapshots=n_series,
            history_days=history_days,
            n_policy_rows=policy_rows,
            point_column=column,
        ),
    )
    files = sorted(out.glob("*.json"))
    console.print(f"[green]✓[/green] {len(files)} seed JSONs → {out} (featured forecast: {column})")
    for path in files:
        console.print(f"   {path.name}: {path.stat().st_size / 1024:,.0f} KB")


if __name__ == "__main__":
    app()
