"""Forecasting runs over the M5 long table: the official validation round, and CV.

Runs are **chunked by department**: the full M5 long table is 58.3M rows and a
single in-memory pass would need several GB; per-department chunks stay
within a few hundred MB and make failures recoverable.

Two entry points, sharing one driver:

- :func:`run_final_forecast` — fit on ``d_1 … d_1913``, forecast
  ``d_1914 … d_1941`` (the official validation round). Needs **all** series:
  WRMSSE aggregates the full hierarchy.
- :func:`run_cross_validation` — rolling-origin windows on a stratified random
  sample (proportional per department, seeded) for robustness diagnostics.

Anti-leakage: the training frame is always ``fact_sales`` (the table ending at
``d_1913``). The scored window lives in ``sales_long_full.parquet`` and is
never handed to a model; it is joined only at evaluation time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jforecast.config import Paths
from jforecast.forecasting.models import build_ensemble, prepare_frame
from jforecast.warehouse.duckdb_warehouse import Warehouse

HORIZON = 28


@dataclass(frozen=True)
class ForecastRun:
    """One chunk's output artifact and provenance."""

    out_path: Path
    group: str
    n_series: int
    h: int
    models: tuple[str, ...]


def allocate_sample(sample_size: int, group_sizes: dict[str, int]) -> dict[str, int]:
    """Proportional allocation across groups, largest-remainder rounded.

    The per-group counts always add up to exactly ``sample_size``.
    """
    total = sum(group_sizes.values())
    if not 0 < sample_size <= total:
        raise ValueError(f"sample of {sample_size} is invalid for {total} series")
    exact = {g: sample_size * n / total for g, n in group_sizes.items()}
    base = {g: int(np.floor(q)) for g, q in exact.items()}
    short = sample_size - sum(base.values())
    by_remainder = sorted(exact, key=lambda g: (-(exact[g] - base[g]), g))
    for g in by_remainder[:short]:
        base[g] += 1
    return base


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _department_sizes(wh: Warehouse, depts: list[str]) -> dict[str, int]:
    rows = wh.sql(
        "SELECT dept_id, COUNT(DISTINCT unique_id) FROM fact_sales "
        f"WHERE dept_id IN ({', '.join(_sql_string(d) for d in depts)}) "
        "GROUP BY dept_id"
    ).fetchall()
    return dict(rows)


def _sampled_ids(wh: Warehouse, dept: str, n: int, seed: int) -> list[str]:
    """Deterministic uniform sample: the first ``n`` ids in hash order.

    Ordering by ``md5(unique_id || seed)`` is a fixed pseudo-random
    permutation per seed, so the same ``(dept, n, seed)`` always yields the
    same sample and every series is equally likely to be drawn.
    """
    rows = wh.sql(
        "SELECT unique_id FROM (SELECT DISTINCT unique_id FROM fact_sales "
        f"WHERE dept_id = {_sql_string(dept)}) "
        f"ORDER BY md5(unique_id || {_sql_string(str(seed))}) LIMIT {int(n)}"
    ).fetchall()
    return [r[0] for r in rows]


def _frame(wh: Warehouse, dept: str, ids: list[str] | None) -> pd.DataFrame:
    where = [f"dept_id = {_sql_string(dept)}"]
    if ids is not None:
        where.append(f"unique_id IN ({', '.join(_sql_string(i) for i in ids)})")
    return prepare_frame(
        wh.sql(
            "SELECT unique_id, ds, y FROM fact_sales "
            f"WHERE {' AND '.join(where)} ORDER BY unique_id, ds"
        ).df()
    )


def _model_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    return tuple(
        c
        for c in frame.columns
        if c not in {"unique_id", "ds"} and "-lo-" not in c and "-hi-" not in c
    )


def run_forecast(
    paths: Paths,
    mode: str,
    h: int = HORIZON,
    depts: list[str] | None = None,
    sample_series: int | None = None,
    sample_seed: int = 42,
    n_windows: int = 1,
    n_jobs: int = 1,
    with_arima: bool = False,
    level: list[int] | None = None,
) -> list[ForecastRun]:
    """Run one forecasting mode department by department; writes ``{mode}_*.parquet``.

    ``mode='cv'`` runs rolling-origin cross-validation (``n_windows`` windows,
    each stepping back ``h`` days); ``mode='final'`` produces the one-shot
    validation-round forecast, optionally with prediction ``level`` s.
    """
    if mode not in {"cv", "final"}:
        raise ValueError("mode must be 'cv' or 'final'")
    if mode == "final" and sample_series is not None:
        raise ValueError(
            "the final (official) forecast needs every series — WRMSSE aggregates "
            "the full hierarchy; use mode='cv' for sampled runs"
        )
    if mode == "cv" and level:
        raise ValueError("prediction intervals are only produced in mode='final'")

    runs: list[ForecastRun] = []
    with Warehouse.open(paths) as wh:
        if depts is None:
            depts = [
                r[0]
                for r in wh.sql(
                    "SELECT DISTINCT dept_id FROM fact_sales ORDER BY dept_id"
                ).fetchall()
            ]
        sizes = _department_sizes(wh, depts)
        per_dept = (
            allocate_sample(sample_series, sizes)
            if sample_series is not None
            else {dept: None for dept in depts}
        )
        for dept in depts:
            ids = (
                _sampled_ids(wh, dept, per_dept[dept], sample_seed)
                if per_dept[dept] is not None
                else None
            )
            df = _frame(wh, dept, ids)
            # Intervals only exist in final mode; CV is point forecasts only.
            sf = build_ensemble(
                h=h,
                n_jobs=n_jobs,
                conformal=mode == "final" and level is not None,
                with_arima=with_arima,
            )
            if mode == "cv":
                out_frame = sf.cross_validation(df=df, h=h, n_windows=n_windows, step_size=h)
            else:
                out_frame = sf.forecast(df=df, h=h, level=level)
            out = paths.processed / f"{mode}_{dept}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            out_frame.to_parquet(out, index=False)
            runs.append(
                ForecastRun(
                    out_path=out,
                    group=dept,
                    n_series=int(df["unique_id"].nunique()),
                    h=h,
                    models=_model_columns(out_frame),
                )
            )
    return runs


def run_cross_validation(
    paths: Paths,
    h: int = HORIZON,
    n_windows: int = 1,
    depts: list[str] | None = None,
    sample_series: int | None = None,
    sample_seed: int = 42,
    n_jobs: int = 1,
    with_arima: bool = False,
) -> list[ForecastRun]:
    """Rolling-origin CV (test windows end at ``d_1913``, ``d_1885``, …)."""
    return run_forecast(
        paths,
        "cv",
        h=h,
        depts=depts,
        sample_series=sample_series,
        sample_seed=sample_seed,
        n_windows=n_windows,
        n_jobs=n_jobs,
        with_arima=with_arima,
    )


def run_final_forecast(
    paths: Paths,
    h: int = HORIZON,
    depts: list[str] | None = None,
    n_jobs: int = 1,
    with_arima: bool = False,
    level: list[int] | None = None,
) -> list[ForecastRun]:
    """Fit on ``d_1 … d_1913`` and forecast ``d_1914 … d_1941`` for all series."""
    return run_forecast(
        paths,
        "final",
        h=h,
        depts=depts,
        n_jobs=n_jobs,
        with_arima=with_arima,
        level=level,
    )
