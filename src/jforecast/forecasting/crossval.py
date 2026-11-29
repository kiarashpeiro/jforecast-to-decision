"""Cross-validation and final-horizon forecasting over the M5 long table.

Runs are **chunked by department**: the full M5 long table is 58.3M rows and a
single in-memory CV over 10 models would balloon past ~4 GB; per-department
chunks stay around a few hundred MB each and make failures recoverable.

Two entry points:

- :func:`run_cross_validation` — rolling-origin CV with the test window pinned
  to the official validation split (last ``h`` days of ``sales_long.parquet``,
  i.e. d_1886…d_1913 for h=28). Used for model diagnostics and ensemble design.
- :func:`run_final_forecast` — one-shot forecast from d_1913 for d_1914…d_1941,
  the official evaluation horizon, to be scored against
  ``sales_long_full.parquet`` actuals with the official WRMSSE weights. This is
  the apples-to-apples comparison against the published M5 benchmark table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from jforecast.config import Paths
from jforecast.forecasting.models import build_ensemble, prepare_frame
from jforecast.warehouse.duckdb_warehouse import Warehouse


@dataclass(frozen=True)
class ForecastRun:
    """One chunk's output artifact + provenance for the metrics stage."""

    out_path: Path
    group: str
    n_series: int
    h: int
    models: tuple[str, ...]


def _sales_frame(wh: Warehouse, dept: str | None, limit_series: int | None) -> pd.DataFrame:
    where = f"WHERE dept_id = '{dept}'" if dept else ""
    limit_sql = (
        f"WHERE unique_id IN (SELECT unique_id FROM fact_sales {where} "
        f"GROUP BY unique_id ORDER BY unique_id LIMIT {limit_series})"
        if limit_series
        else where
    )
    df = wh.sql(f"SELECT unique_id, ds, y FROM fact_sales {limit_sql} ORDER BY unique_id, ds").df()
    return prepare_frame(df)


def run_cross_validation(
    paths: Paths,
    h: int = 28,
    n_windows: int = 1,
    depts: list[str] | None = None,
    n_jobs: int = 1,
    conformal: bool = True,
    with_arima: bool = False,
    limit_series: int | None = None,
) -> list[ForecastRun]:
    """Cross-validate the ensemble; writes one Parquet per department chunk.

    ``n_windows=1`` pins the single test window to the official validation
    split (the last h days of the training table) — the same window the M5
    benchmark table scores.
    """
    runs: list[ForecastRun] = []
    with Warehouse.open(paths) as wh:
        if depts is None:
            depts = [
                r[0] for r in wh.sql(
                    "SELECT DISTINCT dept_id FROM fact_sales ORDER BY dept_id"
                ).fetchall()
            ]
        for dept in depts:
            df = _sales_frame(wh, dept, limit_series)
            sf = build_ensemble(h=h, n_jobs=n_jobs, conformal=conformal, with_arima=with_arima)
            cv = sf.cross_validation(df=df, h=h, n_windows=n_windows, step_size=h)
            out = paths.processed / f"cv_{dept or 'all'}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv.to_parquet(out, index=False)
            n_series = df["unique_id"].nunique()
            runs.append(ForecastRun(
                out_path=out, group=dept or "all", n_series=n_series, h=h,
                models=tuple(c for c in cv.columns
                             if c not in {"unique_id", "ds", "cutoff", "y"}),
            ))
    return runs


def run_final_forecast(
    paths: Paths,
    h: int = 28,
    depts: list[str] | None = None,
    n_jobs: int = 1,
    with_arima: bool = False,
    limit_series: int | None = None,
    level: list[int] | None = None,
) -> list[ForecastRun]:
    """Fit on d_1…d_1913 and forecast d_1914…d_1941 (official evaluation horizon).

    ``level`` (e.g. ``[80, 95]``) adds prediction-interval columns for the
    dashboard; skipped by default because conformal intervals cost extra
    internal CV per series.
    """
    runs: list[ForecastRun] = []
    with Warehouse.open(paths) as wh:
        # ANTI-LEAKAGE: training uses sales_long (d_1…d_1913) ONLY. The full
        # table (through d_1941) is never passed to the models — it is the
        # scored window's ground truth, joined only at evaluation time.
        full = paths.interim / "sales_long_full.parquet"
        if not full.exists():
            raise FileNotFoundError(
                "sales_long_full.parquet missing — re-run `jforecast ingest --evaluation`"
            )
        wh.con.execute(
            "CREATE OR REPLACE VIEW fact_sales_eval AS "
            f"SELECT s.unique_id, s.ds, s.y, i.dept_id, i.store_id, i.state_id, i.cat_id "
            f"FROM read_parquet('{full.as_posix()}') s "
            f"JOIN read_parquet('{(paths.interim / 'items.parquet').as_posix()}') i "
            f"USING (unique_id)"
        )
        if depts is None:
            depts = [r[0] for r in wh.sql(
                "SELECT DISTINCT dept_id FROM fact_sales ORDER BY dept_id").fetchall()]
        for dept in depts:
            where = f"WHERE dept_id = '{dept}'" if dept else ""
            limit_sql = (
                f"WHERE unique_id IN (SELECT unique_id FROM fact_sales {where} "
                f"GROUP BY unique_id ORDER BY unique_id LIMIT {limit_series})"
                if limit_series
                else where
            )
            df = prepare_frame(
                wh.sql(f"SELECT unique_id, ds, y FROM fact_sales {limit_sql} "
                       f"ORDER BY unique_id, ds").df()
            )
            sf = build_ensemble(h=h, n_jobs=n_jobs, conformal=level is not None,
                                with_arima=with_arima)
            fcst = sf.forecast(df=df, h=h, level=level)
            out = paths.processed / f"final_{dept or 'all'}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            fcst.to_parquet(out, index=False)
            runs.append(ForecastRun(
                out_path=out, group=dept or "all", n_series=df["unique_id"].nunique(),
                h=h,
                models=tuple(c for c in fcst.columns if c in _model_cols(fcst)),
            ))
    return runs


def _model_cols(fcst: pd.DataFrame) -> set[str]:
    """Model output columns = everything except keys and interval suffixes."""
    return {
        c for c in fcst.columns
        if c not in {"unique_id", "ds"} and "-lo-" not in c and "-hi-" not in c
    }
