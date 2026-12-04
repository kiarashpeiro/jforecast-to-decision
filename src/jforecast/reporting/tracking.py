"""Optional MLflow experiment tracking (keyword: supply-chain DS postings).

MLflow has no native StatsForecast flavor, so we log manually — params, the
WRMSSE/WAPE scoreboard tables, and backtest KPIs as metrics/artifacts — behind
an ``mlflow`` import guard: tracking is a no-op unless the package (and an
explicit ``--mlflow`` flag on the CLI) is present.

Usage::

    with mlflow_run("final-forecast", params={"h": 28, "models": 10}) as _:
        ...  # any mlflow.log_* calls inside become active
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path


def mlflow_available() -> bool:
    try:
        import mlflow  # noqa: F401

        return True
    except ImportError:
        return False


@contextlib.contextmanager
def mlflow_run(run_name: str, params: dict | None = None) -> Iterator[object | None]:
    """Start an MLflow run if mlflow is installed; otherwise yield None (no-op)."""
    if not mlflow_available():
        yield None
        return
    import mlflow

    with mlflow.start_run(run_name=run_name):
        if params:
            mlflow.log_params({k: v for k, v in params.items()})
        yield mlflow.active_run()


def log_table_as_artifact(df, filename: str) -> None:
    """Log a DataFrame as CSV artifact (no-op without mlflow)."""
    if not mlflow_available():
        return
    import mlflow

    mlflow.log_table(df, filename)


def log_metrics_safely(metrics: dict[str, float]) -> None:
    if not mlflow_available():
        return
    import mlflow

    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})


def log_artifact(path: Path) -> None:
    if not mlflow_available():
        return
    import mlflow

    mlflow.log_artifact(str(path))
