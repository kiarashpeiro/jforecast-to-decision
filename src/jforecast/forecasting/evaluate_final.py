"""Score the final-horizon (validation-round) forecasts — the headline scoreboard.

Protocol (official M5 validation round): train ``d_1 … d_1913``, forecast
``d_1914 … d_1941`` (28 days), score against the ``sales_train_evaluation``
actuals with the official weights recomputed by
:mod:`jforecast.forecasting.weights`.

Every model column of one forecast run is scored with the identical protocol —
including the StatsForecast counterparts of the committee's benchmark methods
(SeasonalNaive, SES, Croston, SBA, ADIDA, iMAPA, TSB, Naive) — plus the mean
ensemble. That makes the comparison controlled and honest: same split, same
weights, same code.

Two numbers per model are reported:

- **WRMSSE** — the competition metric (12-level weighted RMSSE, bottom-up).
- **WAPE** — ``Σ|y − ŷ| / Σ y`` over all bottom-level series of the window; the
  volume-weighted accuracy a practitioner reads directly.

No clipping is applied: negative point forecasts are legitimate under
squared-error loss, so models are scored exactly as produced. (Clipping to
zero happens only where a negative *rate* is meaningless — the policy layer.)

Artifacts (``data/processed/``): ``wrmsse_by_model.csv``,
``wrmsse_level_series.parquet``, ``per_series_metrics.parquet``,
``final_wape_by_store.csv``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jforecast.config import Paths
from jforecast.forecasting.hierarchy import LEVEL_NAMES
from jforecast.forecasting.models import ENSEMBLE_ALIASES
from jforecast.forecasting.weights import load_weights
from jforecast.forecasting.wrmsse import HORIZON, WrmsseScorer
from jforecast.warehouse.wide import connect, load_history_matrix, wide_from_long

ENSEMBLE = "Ensemble"
#: the CV-selected combination rule's point forecast (see forecasting.ensemble)
SELECTED = "Selected"
SELECTED_FILE = "selected_point.parquet"
OPTIONAL_MODELS: tuple[str, ...] = ("AutoARIMA",)
_DEPARTMENT_FRAME = re.compile(r"(final|cv)_[A-Z]+_\d+")


@dataclass(frozen=True)
class FinalEval:
    wrmsse_table: pd.DataFrame  # model → WRMSSE, WAPE, per-level sums
    level_series: pd.DataFrame  # model, level_id, key, weight, rmsse
    per_series: pd.DataFrame  # unique_id, model, wape, abs_error, horizon_units (+ dims)
    by_store: pd.DataFrame  # model, store_id, wape, horizon_units
    out_dir: Path


def forecast_files(paths: Paths, mode: str) -> list[Path]:
    """Per-department forecast frames of one mode: exactly ``{mode}_{DEPT}.parquet``.

    The strict pattern keeps evaluator outputs (``final_wape_by_store.csv``,
    ``per_series_metrics.parquet``, …) from being mistaken for forecasts.
    """
    return sorted(
        p for p in paths.processed.glob(f"{mode}_*.parquet") if _DEPARTMENT_FRAME.fullmatch(p.stem)
    )


def load_final_forecasts(paths: Paths) -> pd.DataFrame:
    """Concatenate ``final_{DEPT}.parquet`` and validate that they form one run."""
    files = forecast_files(paths, "final")
    if not files:
        raise FileNotFoundError(
            "No final_{DEPT}.parquet in data/processed — run `jforecast forecast --mode final`"
        )
    frames = [pd.read_parquet(f) for f in files]
    columns = {tuple(f.columns) for f in frames}
    if len(columns) != 1:
        raise ValueError("final_{DEPT}.parquet files have different columns — mixed runs?")
    fcst = pd.concat(frames, ignore_index=True)
    if fcst.duplicated(["unique_id", "ds"]).any():
        raise ValueError("duplicate (unique_id, ds) across final_{DEPT}.parquet — mixed runs?")
    return fcst


def model_columns(frame: pd.DataFrame) -> list[str]:
    """Point-forecast columns present in a forecast frame, in ensemble order."""
    known = (*ENSEMBLE_ALIASES, *OPTIONAL_MODELS)
    return [c for c in known if c in frame.columns]


def ensemble_point(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Mean of the raw model point forecasts (the ``Ensemble`` column)."""
    if not columns:
        raise ValueError("no model columns found")
    return frame[columns].mean(axis=1).to_numpy(dtype=np.float64)


def holdout_demand(paths: Paths) -> pd.DataFrame:
    """Actual demand of the scored window (after the training table's last day)."""
    full = paths.interim / "sales_long_full.parquet"
    train = paths.interim / "sales_long.parquet"
    if not full.exists():
        raise FileNotFoundError(
            "sales_long_full.parquet missing — re-run `jforecast ingest --evaluation`"
        )
    con = connect(paths)
    try:
        return con.sql(
            f"""
            SELECT unique_id, ds, y
            FROM read_parquet('{full.as_posix()}')
            WHERE ds > (SELECT MAX(ds) FROM read_parquet('{train.as_posix()}'))
            ORDER BY unique_id, ds
            """
        ).df()
    finally:
        con.close()


def evaluate_final(paths: Paths, models: list[str] | None = None) -> FinalEval:
    """Official-round WRMSSE + WAPE for every model, the mean ensemble and —
    when ``jforecast ensemble`` has run — the CV-selected combination.

    ``models`` restricts scoring to the named columns (default: all).
    """
    fcst = load_final_forecasts(paths)
    columns = model_columns(fcst)
    fcst[ENSEMBLE] = ensemble_point(fcst, columns)
    # the CV-selected combination is scored like any other column when present
    extra: list[str] = []
    if (paths.processed / SELECTED_FILE).exists():
        fcst = fcst.merge(
            pd.read_parquet(paths.processed / SELECTED_FILE),
            on=["unique_id", "ds"],
            how="left",
            validate="one_to_one",
        )
        if fcst[SELECTED].isna().any():
            raise ValueError(
                f"{SELECTED_FILE} does not cover every (unique_id, ds) of the final forecast — "
                "re-run `jforecast ensemble` after the final forecast"
            )
        extra.append(SELECTED)
    score_cols = [*extra, *columns, ENSEMBLE] if models is None else list(dict.fromkeys(models))
    unknown = [m for m in score_cols if m not in fcst.columns]
    if unknown:
        raise ValueError(f"model columns not in the forecast frame: {unknown}")

    horizon = pd.DatetimeIndex(sorted(fcst["ds"].unique()))
    if len(horizon) != HORIZON:
        raise ValueError(f"expected a {HORIZON}-day horizon, got {len(horizon)} days")

    items = pd.read_parquet(paths.interim / "items.parquet")
    items = items.sort_values("unique_id").reset_index(drop=True)
    n_forecast = fcst["unique_id"].nunique()
    if n_forecast != len(items):
        raise ValueError(
            f"WRMSSE aggregates the full hierarchy: forecasts are needed for all "
            f"{len(items):,} bottom-level series, got {n_forecast:,}. "
            f"Re-run `jforecast forecast --mode final` without sampling."
        )

    # History-derived scales (the expensive part) are built once, then reused.
    history = load_history_matrix(paths)
    if not np.array_equal(history.unique_ids, items["unique_id"].to_numpy(dtype=object)):
        raise ValueError("history rows and items are not aligned — internal ordering bug")
    actual = wide_from_long(holdout_demand(paths), "y", items["unique_id"], horizon)
    scorer = WrmsseScorer(items, history.mat, load_weights(paths))
    del history

    series_ids = items["unique_id"]
    horizon_units = actual.sum(axis=1)

    rows, level_blocks, series_blocks = [], [], []
    for model in score_cols:
        # One model at a time: a (30,490 × 28) block, aligned and checked.
        forecast = wide_from_long(fcst, model, series_ids, horizon)
        out = scorer.score(actual, forecast)
        abs_error = np.abs(actual - forecast).sum(axis=1)
        level_sums = out.per_level.set_index("level_id")["wrmsse"]
        rows.append(
            {
                "model": model,
                "wrmsse": out.score,
                "wape": float(abs_error.sum() / horizon_units.sum()),
                **{level: float(level_sums[level]) for level in LEVEL_NAMES},
                "n_unscored": int((out.per_level["n_series"] - out.per_level["n_scored"]).sum()),
            }
        )
        level_blocks.append(out.per_level_series.assign(model=model))
        series_blocks.append(
            pd.DataFrame(
                {
                    "unique_id": items["unique_id"],
                    "model": model,
                    "wape": np.divide(
                        abs_error,
                        horizon_units,
                        out=np.full_like(abs_error, np.nan),
                        where=horizon_units > 0,
                    ),
                    "abs_error": abs_error,
                    "horizon_units": horizon_units,
                }
            )
        )

    wrmsse_table = pd.DataFrame(rows).sort_values("wrmsse").reset_index(drop=True)
    level_series = pd.concat(level_blocks, ignore_index=True)
    dims = items[["unique_id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]]
    per_series = pd.concat(series_blocks, ignore_index=True).merge(dims, on="unique_id", how="left")
    by_store = (
        per_series.groupby(["model", "store_id"], as_index=False)[["abs_error", "horizon_units"]]
        .sum()
        .assign(wape=lambda d: d["abs_error"] / d["horizon_units"])[
            ["model", "store_id", "wape", "horizon_units"]
        ]
        .sort_values(["store_id", "model"], ignore_index=True)
    )

    out_dir = paths.processed
    out_dir.mkdir(parents=True, exist_ok=True)
    wrmsse_table.to_csv(out_dir / "wrmsse_by_model.csv", index=False)
    level_series.to_parquet(out_dir / "wrmsse_level_series.parquet", index=False)
    per_series.to_parquet(out_dir / "per_series_metrics.parquet", index=False)
    by_store.to_csv(out_dir / "final_wape_by_store.csv", index=False)
    return FinalEval(
        wrmsse_table=wrmsse_table,
        level_series=level_series,
        per_series=per_series,
        by_store=by_store,
        out_dir=out_dir,
    )
