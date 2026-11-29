"""Evaluation orchestration: cross-validation outputs → metric tables.

Produces, per model (and for the mean ensemble):

- per-series WAPE / RMSSE (parquet, keyed by unique_id)
- per-store and per-department WAPE (the operational dashboards' grain)
- overall WAPE / mean RMSSE summary

All tables land in ``data/processed/`` as Parquet/CSV for the dashboard seed.
The ensemble column is the row-wise mean of the 10 model point forecasts —
a robust default; per-series best-model selection is deliberately avoided
(it overfits a single 28-day window).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jforecast.config import Paths
from jforecast.forecasting.metrics import rmsse, rmsse_scale, wape
from jforecast.warehouse.duckdb_warehouse import Warehouse

MODEL_ALIASES = ("Naive", "SeasonalNaive", "SES", "AutoETS", "Theta", "CrostonClassic",
                 "CrostonSBA", "ADIDA", "IMAPA", "TSB", "AutoARIMA")
ENSEMBLE_NAME = "Ensemble"


@dataclass(frozen=True)
class EvalTables:
    """Paths of the metric artifacts written by :func:`evaluate_cv`."""

    per_series: Path
    by_store: Path
    summary: Path


def _load_cv(paths: Paths) -> pd.DataFrame:
    frames = [
        pd.read_parquet(p)
        for p in sorted(paths.processed.glob("cv_*.parquet"))
    ]
    if not frames:
        raise FileNotFoundError("No cv_*.parquet in data/processed — run cross-validation first")
    return pd.concat(frames, ignore_index=True)


def _add_ensemble(cv: pd.DataFrame) -> pd.DataFrame:
    model_cols = [c for c in cv.columns if c in MODEL_ALIASES]
    if not model_cols:
        raise ValueError("No model columns found in CV frame")
    cv = cv.copy()
    cv[ENSEMBLE_NAME] = cv[model_cols].mean(axis=1)
    return cv


def evaluate_cv(paths: Paths, h: int = 28) -> EvalTables:
    """Score every model + the mean ensemble on the CV window.

    For scale (RMSSE denominator) we recompute the pre-cutoff history from the
    warehouse: the CV frame contains only the test window, and the scale must
    come from the window *before* each cutoff.
    """
    cv = _add_ensemble(_load_cv(paths))
    model_cols = [c for c in cv.columns if c in MODEL_ALIASES or c == ENSEMBLE_NAME]

    with Warehouse.open(paths) as wh:
        items = wh.sql("SELECT unique_id, store_id, dept_id, state_id, cat_id "
                       "FROM fact_sales LIMIT 0").df()  # schema probe

        # Pre-cutoff history per series (everything strictly before the CV cutoff).
        cutoff = wh.sql("SELECT MAX(cutoff) FROM read_parquet('"
                        + sorted(paths.processed.glob('cv_*.parquet'))[0].as_posix()
                        + "')").fetchall()[0][0]
        hist = wh.sql(
            f"SELECT unique_id, ds, y FROM fact_sales WHERE ds < DATE '{cutoff}' "
            f"ORDER BY unique_id, ds"
        ).df()
        items = wh.sql("SELECT DISTINCT unique_id, store_id, dept_id, state_id, cat_id "
                       "FROM fact_sales").df()

    scale = rmsse_scale(
        hist.pivot(index="unique_id", columns="ds", values="y").to_numpy()
    )
    scale = pd.Series(scale, index=hist["unique_id"].unique())

    # Wide horizon matrices per model: rows = series (aligned), cols = h days.
    wide = cv.pivot_table(index="unique_id", columns="ds",
                          values=["y", *model_cols], aggfunc="first")
    y_mat = wide["y"].to_numpy()
    ds_cols = wide.columns.levels[1] if isinstance(wide.columns, pd.MultiIndex) else wide.columns

    per_series_rows = []
    for model in model_cols:
        pred = wide[model].to_numpy()
        r = rmsse(y_mat, pred, scale.loc[wide.index].to_numpy())
        with np.errstate(invalid="ignore"):
            w_series = np.where(y_mat.sum(axis=1) > 0,
                                np.abs(y_mat - pred).sum(axis=1)
                                / np.maximum(y_mat.sum(axis=1), 1e-12),
                                np.nan)
        per_series_rows.append(pd.DataFrame({
            "unique_id": wide.index,
            "model": model,
            "wape": w_series,
            "rmsse": r,
            "horizon_units": y_mat.sum(axis=1),
        }))
    per_series = pd.concat(per_series_rows, ignore_index=True).merge(
        items, on="unique_id", how="left"
    )

    by_store = (
        per_series.dropna(subset=["wape"])
        .groupby(["model", "store_id"], as_index=False)
        .apply(lambda g: pd.Series({
            "wape_volume": np.average(g["wape"], weights=g["horizon_units"]),
        }), include_groups=False)
    )

    def _summary_row(model: str) -> dict:
        g = per_series[per_series["model"] == model]
        return {
            "model": model,
            "wape_overall": wape(
                y_mat.sum(axis=1),
                wide[model].to_numpy().sum(axis=1),
            ),
            "wape_series_mean": g["wape"].mean(),
            "rmsse_mean": g["rmsse"].mean(),
            "rmsse_median": g["rmsse"].median(),
            "n_series_scored": int(g["rmsse"].notna().sum()),
        }

    summary = pd.DataFrame([_summary_row(m) for m in model_cols])
    summary = summary.sort_values("rmsse_mean").reset_index(drop=True)

    paths.processed.mkdir(parents=True, exist_ok=True)
    per_series_path = paths.processed / "metrics_per_series.parquet"
    by_store_path = paths.processed / "metrics_by_store.csv"
    summary_path = paths.processed / "metrics_summary.csv"
    per_series.to_parquet(per_series_path, index=False)
    by_store.to_csv(by_store_path, index=False)
    summary.to_csv(summary_path, index=False)

    return EvalTables(per_series=per_series_path, by_store=by_store_path,
                      summary=summary_path)
