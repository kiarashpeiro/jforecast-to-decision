"""Forecast metrics — the M5 official definitions, no MAPE.

Metrics operate on numpy matrices (series × time) for vectorized evaluation:

- **WAPE** = Σ|y − ŷ| / Σ|y| — volume-weighted, defined with zero actuals.
- **RMSSE** = RMSE(horizon) / scale, with the M5 scale
  ``sqrt( (1/(n−1)) Σ_{t=2..n} (y_t − y_{t−1})² )`` computed on the *pre-cutoff*
  training window only (no leakage into the scored horizon).
- **WRMSSE** = Σ_{levels, series} w · RMSSE over the official 12-level M5
  hierarchy (see :mod:`jforecast.forecasting.wrmsse`).

All-zero actuals in the scored horizon make WAPE undefined for that series; we
return NaN and exclude it from per-series aggregations (documented, not swept
under the rug — the aggregate WAPE remains well-defined because other series
still contribute).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

M5_HORIZON = 28


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Weighted Absolute Percentage Error over a scored window.

    ``actual`` and ``predicted`` are 1-D aligned arrays. Returns NaN if the
    actual volume is zero (division undefined).
    """
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape:
        raise ValueError(f"shape mismatch: {actual.shape} vs {predicted.shape}")
    total = actual.sum()
    if total == 0:
        return float("nan")
    return float(np.abs(actual - predicted).sum() / total)


def rmsse_scale(history: np.ndarray, season_length: int = 1) -> np.ndarray:
    """M5 RMSSE denominator, vectorized over rows of ``history`` (series × days).

    ``scale = sqrt( (1/(n−s)) Σ_{t=s+1..n} (y_t − y_{t−s})² )``. The M5
    competition uses ``s = 1`` (their published formula), so that is the default.
    Rows with constant history (scale = 0) yield NaN — they cannot be scored.
    """
    history = np.asarray(history, dtype=np.float64)
    if history.ndim != 2 or history.shape[1] <= season_length:
        raise ValueError("history must be 2-D (series × days) with > season_length days")
    diffs = history[:, season_length:] - history[:, :-season_length]
    denom = history.shape[1] - season_length
    ms = (diffs ** 2).sum(axis=1) / denom
    out = np.sqrt(ms)
    out[out == 0.0] = np.nan
    return out


def rmsse(actual: np.ndarray, predicted: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-series RMSSE from aligned horizon arrays and a pre-computed scale."""
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape or actual.shape[1:] != scale.shape:
        raise ValueError("actual/predicted must align; scale must match series count")
    rmse = np.sqrt(((actual - predicted) ** 2).mean(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = rmse / scale
    return out


def wape_by_group(
    actual_df: pd.DataFrame, predicted_df: pd.DataFrame, by: list[str]
) -> pd.DataFrame:
    """Aggregate WAPE for arbitrary groupings (store, state, category, …).

    ``actual_df``/``predicted_df`` are long-format frames with columns
    ``unique_id``, ``ds``, ``y`` (and the grouping columns shared), already
    filtered to the same scored window. Aggregation is by **summing demand**
    over the group's series, then computing WAPE on the aggregate — matching
    how the M5 hierarchy metrics aggregate.
    """
    merged = actual_df.merge(
        predicted_df[["unique_id", "ds", "y_pred"]],
        on=["unique_id", "ds"], how="inner", validate="one_to_one",
    )
    if len(merged) != len(actual_df):
        raise ValueError("actual/predicted frames do not align on unique_id × ds")
    grouped = merged.groupby(by + ["ds"], as_index=False).agg(
        y=("y", "sum"), y_pred=("y_pred", "sum")
    )
    agg = grouped.groupby(by, as_index=False).apply(
        lambda g: pd.Series({"wape": wape(g["y"].to_numpy(), g["y_pred"].to_numpy())}),
        include_groups=False,
    )
    return agg
