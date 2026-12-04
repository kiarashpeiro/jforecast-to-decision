"""Cross-validation diagnostics: rolling-origin CV output → robustness tables.

The validation-round scoreboard (:mod:`jforecast.forecasting.evaluate_final`)
is a single 28-day window. One window is a small sample, so this module
answers the follow-up question — *is the model ranking stable across time and
across demand classes?* — on a stratified random sample of series with
rolling-origin windows. Each window's scale comes only from the history
before its cutoff; no leakage.

Outputs (``data/processed/``):

- ``cv_summary.csv``   model × cutoff: WAPE over the sample, mean RMSSE
- ``cv_by_class.csv``  model × cutoff × Syntetos–Boylan class: WAPE
- ``cv_by_store.csv``  ensemble × cutoff × store: WAPE

Official weights are *not* applied here: they value the dollar sales of one
specific training window, which is meaningless for other cutoffs. CV tables
are therefore unweighted sample diagnostics, clearly labelled as such.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jforecast.config import Paths
from jforecast.forecasting.evaluate_final import ENSEMBLE, ensemble_point, model_columns
from jforecast.forecasting.metrics import rmsse, rmsse_scale
from jforecast.warehouse.duckdb_warehouse import Warehouse
from jforecast.warehouse.wide import load_history_matrix, wide_from_long

HORIZON = 28


@dataclass(frozen=True)
class CVEval:
    summary: pd.DataFrame
    by_class: pd.DataFrame
    by_store: pd.DataFrame
    out_dir: Path


def load_cv(paths: Paths) -> pd.DataFrame:
    """Concatenate ``cv_*.parquet`` and validate that they form one run."""
    files = sorted(paths.processed.glob("cv_*.parquet"))
    if not files:
        raise FileNotFoundError(
            "No cv_*.parquet in data/processed — run `jforecast forecast --mode cv`"
        )
    frames = [pd.read_parquet(f) for f in files]
    if len({tuple(f.columns) for f in frames}) != 1:
        raise ValueError("cv_*.parquet files have different columns — mixed runs?")
    cv = pd.concat(frames, ignore_index=True)
    if cv.duplicated(["unique_id", "ds"]).any():
        raise ValueError("duplicate (unique_id, ds) across cv_*.parquet — mixed runs?")
    return cv


def _series_meta(paths: Paths, unique_ids: list[str]) -> pd.DataFrame:
    """Syntetos–Boylan class and store per series (warehouse views)."""
    ids = ",".join(f"'{u}'" for u in unique_ids)
    with Warehouse.open(paths) as wh:
        meta = wh.sql(
            f"""
            SELECT s.unique_id, s.sb_class, f.store_id
            FROM v_series_summary s
            JOIN (SELECT DISTINCT unique_id, store_id FROM fact_sales) f USING (unique_id)
            WHERE s.unique_id IN ({ids})
            """
        ).df()
    if len(meta) != len(unique_ids):
        raise ValueError("warehouse is missing metadata for some CV series")
    return meta.set_index("unique_id")


def _wape(frame: pd.DataFrame) -> float:
    return float(frame["abs_error"].sum() / frame["horizon_units"].sum())


def evaluate_cv(paths: Paths) -> CVEval:
    """Score every model and the ensemble on each CV window of the sample."""
    cv = load_cv(paths)
    columns = model_columns(cv)
    cv[ENSEMBLE] = ensemble_point(cv, columns)
    score_cols = [*columns, ENSEMBLE]

    unique_ids = sorted(cv["unique_id"].unique())
    meta = _series_meta(paths, unique_ids)
    cutoffs = sorted(pd.DatetimeIndex(cv["cutoff"].unique()))

    # One history load for the sample; each cutoff uses only the days up to it.
    history = load_history_matrix(paths, unique_ids=unique_ids)
    if list(history.unique_ids) != unique_ids:
        raise ValueError("history rows are not aligned with the CV series — internal bug")
    first_day = history.days[0].astype(object)  # datetime.date

    rows, class_rows, store_rows = [], [], []
    for cutoff in cutoffs:
        n_hist = (cutoff.date() - first_day).days + 1  # history incl. the cutoff day
        window = cv[cv["cutoff"] == cutoff]
        horizon = pd.DatetimeIndex(sorted(window["ds"].unique()))
        if len(horizon) != HORIZON:
            raise ValueError(
                f"cutoff {cutoff.date()}: expected a {HORIZON}-day window, got {len(horizon)}"
            )
        label = cutoff.date().isoformat()
        actual = wide_from_long(window, "y", unique_ids, horizon)
        scale = rmsse_scale(history.mat[:, :n_hist])
        horizon_units = actual.sum(axis=1)

        for model in score_cols:
            forecast = wide_from_long(window, model, unique_ids, horizon)
            per = pd.DataFrame(
                {
                    "abs_error": np.abs(actual - forecast).sum(axis=1),
                    "horizon_units": horizon_units,
                    "rmsse": rmsse(actual, forecast, scale),
                },
                index=pd.Index(unique_ids, name="unique_id"),
            ).join(meta)

            rows.append(
                {
                    "model": model,
                    "cutoff": label,
                    "wape": _wape(per),
                    "rmsse_mean": float(per["rmsse"].mean()),
                    "n_series": len(per),
                    "units": float(horizon_units.sum()),
                }
            )
            for sb_class, group in per.groupby("sb_class"):
                class_rows.append(
                    {
                        "model": model,
                        "cutoff": label,
                        "sb_class": sb_class,
                        "wape": _wape(group),
                        "n_series": len(group),
                    }
                )
            if model == ENSEMBLE:
                for store_id, group in per.groupby("store_id"):
                    store_rows.append(
                        {
                            "model": model,
                            "cutoff": label,
                            "store_id": store_id,
                            "wape": _wape(group),
                            "n_series": len(group),
                        }
                    )

    out_dir = paths.processed
    summary = pd.DataFrame(rows)
    by_class = pd.DataFrame(class_rows)
    by_store = pd.DataFrame(store_rows)
    summary.to_csv(out_dir / "cv_summary.csv", index=False)
    by_class.to_csv(out_dir / "cv_by_class.csv", index=False)
    by_store.to_csv(out_dir / "cv_by_store.csv", index=False)
    return CVEval(summary=summary, by_class=by_class, by_store=by_store, out_dir=out_dir)
