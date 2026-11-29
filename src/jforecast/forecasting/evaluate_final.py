"""Score the final-horizon (validation-round) forecasts.

The headline scoreboard: official WRMSSE per model + mean ensemble, computed
against d_1914…d_1941 actuals with the official ``weights_validation.csv`` —
plus the operational tables (per-store WAPE, forecast-vs-actual snapshots)
the dashboard seeds from. All model columns of the same run double as a
reproduction of the official M5 benchmark methods on an identical split.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jforecast.config import Paths
from jforecast.forecasting.models import ENSEMBLE_ALIASES
from jforecast.forecasting.wrmsse import wrmsse
from jforecast.warehouse.duckdb_warehouse import Warehouse

HORIZON_DAYS = 28


@dataclass(frozen=True)
class FinalEval:
    wrmsse_table: pd.DataFrame      # model → WRMSSE (+ per-level columns)
    per_series: pd.DataFrame        # unique_id, model, wape, horizon_units
    by_store: pd.DataFrame          # store_id, model, wape (volume-weighted)
    out_dir: Path


def _load_forecasts(paths: Paths) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in sorted(paths.processed.glob("final_*.parquet"))]
    if not frames:
        raise FileNotFoundError(
            "No final_*.parquet in data/processed — run `jforecast forecast --mode final`"
        )
    return pd.concat(frames, ignore_index=True)


def _wide_from_long(long_df: pd.DataFrame, index: pd.Index, columns) -> np.ndarray:
    mat = long_df.pivot(index="unique_id", columns="ds", values="y").reindex(
        index=index, columns=columns
    )
    return mat.to_numpy(dtype=np.float32)


def evaluate_final(paths: Paths, model: str | None = None) -> FinalEval:
    """Score every model column (and the mean ensemble) on d_1914…d_1941.

    ``model`` restricts the WRMSSE computation to one model column (useful for
    spot checks); default scores all models + the ensemble.
    """
    fcst = _load_forecasts(paths)
    model_cols = [c for c in fcst.columns
                  if c in ENSEMBLE_ALIASES or c == "AutoARIMA"]
    model_cols = [model] if model else model_cols
    ds_cols = sorted(fcst["ds"].unique())
    if len(ds_cols) != HORIZON_DAYS:
        raise ValueError(f"expected {HORIZON_DAYS} forecast days, got {len(ds_cols)}")

    # Mean ensemble over the model point forecasts (clipped: demand ≥ 0).
    fcst = fcst.copy()
    fcst["Ensemble"] = fcst[model_cols].clip(lower=0).mean(axis=1)
    score_cols = [*model_cols, "Ensemble"]

    with Warehouse.open(paths) as wh:
        items = wh.sql(
            "SELECT DISTINCT unique_id, item_id, dept_id, cat_id, store_id, state_id "
            "FROM fact_sales ORDER BY unique_id"
        ).df()
        hist = wh.sql(
            "SELECT unique_id, ds, y FROM fact_sales ORDER BY unique_id, ds"
        ).df()
    # Ground truth for the scored window (d_1914…d_1941) — read outside the
    # warehouse session: it must never be part of any model's training frame.
    actual = _load_full(paths)

    idx = items["unique_id"]
    hist_wide = _wide_from_long(hist, idx, sorted(hist["ds"].unique()))
    actual_wide = _wide_from_long(actual, idx, ds_cols)

    rows = []
    per_series_frames = []
    for col in score_cols:
        f_wide = fcst.pivot(index="unique_id", columns="ds", values=col).reindex(
            index=idx, columns=ds_cols
        ).to_numpy(dtype=np.float32)
        f_wide = np.clip(f_wide, 0, None)
        out = wrmsse(items, hist_wide, actual_wide, f_wide)
        rows.append({"model": col, "wrmsse": out.score,
                     **{r["level_id"]: r["wrmsse"] for r in out.per_level.to_dict("records")}})
        # per-series WAPE on the horizon (volume-weighted store rollups later)
        with np.errstate(invalid="ignore"):
            w = np.where(actual_wide.sum(axis=1) > 0,
                         np.abs(actual_wide - f_wide).sum(axis=1)
                         / np.maximum(actual_wide.sum(axis=1), 1e-12), np.nan)
        per_series_frames.append(pd.DataFrame({
            "unique_id": idx, "model": col, "wape": w,
            "horizon_units": actual_wide.sum(axis=1),
        }))
        print(f"  {col}: WRMSSE={out.score:.4f}")

    wrmsse_table = pd.DataFrame(rows).sort_values("wrmsse").reset_index(drop=True)
    per_series = pd.concat(per_series_frames, ignore_index=True).merge(
        items[["unique_id", "store_id", "dept_id", "cat_id", "state_id"]],
        on="unique_id", how="left",
    )
    by_store = (
        per_series.dropna(subset=["wape"])
        .groupby(["model", "store_id"], as_index=False)
        .apply(lambda g: pd.Series({
            "wape": np.average(g["wape"], weights=g["horizon_units"]),
        }), include_groups=False)
        .sort_values(["store_id", "wape"])
    )

    out_dir = paths.processed
    wrmsse_table.to_csv(out_dir / "wrmsse_by_model.csv", index=False)
    per_series.to_parquet(out_dir / "final_metrics_per_series.parquet", index=False)
    by_store.to_csv(out_dir / "final_wape_by_store.csv", index=False)

    return FinalEval(wrmsse_table=wrmsse_table, per_series=per_series,
                     by_store=by_store, out_dir=out_dir)


def _load_full(paths: Paths) -> pd.DataFrame:
    import duckdb

    con = duckdb.connect()
    df = con.sql(
        f"SELECT s.unique_id, s.ds, s.y FROM "
        f"read_parquet('{(paths.interim / 'sales_long_full.parquet').as_posix()}') s "
        f"WHERE s.ds > (SELECT MAX(ds) FROM read_parquet("
        f"'{(paths.interim / 'sales_long.parquet').as_posix()}'))"
    ).df()
    con.close()
    return df
