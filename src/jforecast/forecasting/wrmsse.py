"""Official M5 WRMSSE, replicated 1:1 from the committee's R reference.

Reference: ``Estimate WRMSSE.R`` (M5-methods materials; see docs/BENCHMARKS.md
for provenance). The algorithm, per hierarchy level:

1. Aggregate demand, actuals and forecasts to the level's series (the
   committee's benchmark forecasts are produced at the bottom level and summed
   bottom-up; this scorer does the same for every model).
2. Trim each aggregated series' in-sample history at its **first non-zero
   day**, then ``scale = sqrt(mean(diff(insample)^2))``.
3. ``RMSSE = sqrt(mean((forecast − actual)^2)) / scale``.
4. ``WRMSSE_level = Σ_series weight · RMSSE``; the competition score is the
   mean over the 12 level sums (each level's weights sum to 1).

The in-sample scales depend only on the history, so they are computed once
per :class:`WrmsseScorer` and reused for every model: scoring one more model
costs a handful of (n_series × 28) products.

Aggregation is a sparse group-indicator product — one small matmul per level —
so all 12 levels never touch the 58M-row long table.

A series whose trimmed history is constant has scale 0 (the R reference
divides by zero). Such series are excluded from their level's sum and counted
in ``n_unscored``; on the full M5 data there are none (verified in
docs/BENCHMARKS.md).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from jforecast.forecasting.hierarchy import LEVELS, group_keys
from jforecast.forecasting.weights import load_weights

HORIZON = 28


@dataclass(frozen=True)
class WRMSSEOutput:
    score: float  # the competition metric: mean of the 12 level sums
    per_level: pd.DataFrame  # level_id, n_series, n_scored, wrmsse
    per_level_series: pd.DataFrame  # level_id, key, weight, rmsse


@dataclass(frozen=True)
class _Level:
    level_id: str
    group_matrix: sparse.csr_matrix | None  # None = bottom level (identity)
    keys: list[str]
    scale: np.ndarray
    weight: np.ndarray


def trimmed_scales(agg_hist: np.ndarray) -> np.ndarray:
    """M5 in-sample scale per row, trimmed at the first non-zero day.

    ``scale = sqrt( (1/(n−1)) Σ (y_t − y_{t−1})² )`` over the trimmed row.
    Rows whose trimmed history has fewer than two observations, or is
    constant, get NaN (unscored).
    """
    agg_hist = np.asarray(agg_hist)
    nonzero = agg_hist > 0
    starts = np.where(nonzero.any(axis=1), nonzero.argmax(axis=1), 0)
    scales = np.full(agg_hist.shape[0], np.nan)
    for i, s in enumerate(starts):
        trimmed = agg_hist[i, s:].astype(np.float64)
        if trimmed.size < 2:
            continue
        denom = np.mean(np.diff(trimmed) ** 2)
        if denom > 0:
            scales[i] = np.sqrt(denom)
    return scales


class WrmsseScorer:
    """Holds the history-derived scales and weights; scores forecast matrices."""

    def __init__(
        self,
        items: pd.DataFrame,
        history_wide: np.ndarray,
        weights: pd.DataFrame,
    ) -> None:
        if history_wide.shape[0] != len(items):
            raise ValueError("history_wide must have one row per item of `items`")
        history = np.ascontiguousarray(history_wide, dtype=np.float32)
        n = len(items)
        rows = np.arange(n)
        self._levels: list[_Level] = []
        for level_id, group_cols in LEVELS:
            keys = group_keys(items, group_cols)
            codes, uniq = pd.factorize(keys)
            if len(group_cols) == 2 and set(group_cols) == {"item_id", "store_id"}:
                # Bottom level: each series is its own group — no product needed.
                group_matrix = None
                agg_hist = history
            else:
                group_matrix = sparse.csr_matrix(
                    (np.ones(n, dtype=np.float32), (codes, rows)), shape=(len(uniq), n)
                )
                agg_hist = group_matrix.dot(history)
            scale = trimmed_scales(agg_hist)
            level_weights = weights.loc[weights["Level_id"] == level_id]
            by_key = level_weights.set_index("key")["weight"]
            missing = sorted(set(by_key.index) - set(uniq))
            if missing:
                raise ValueError(f"{level_id}: weights rows without matching series: {missing[:5]}")
            self._levels.append(
                _Level(
                    level_id=level_id,
                    group_matrix=group_matrix,
                    keys=list(uniq),
                    scale=scale,
                    weight=by_key.reindex(list(uniq)).to_numpy(dtype=np.float64),
                )
            )

    def score(self, actual_wide: np.ndarray, forecast_wide: np.ndarray) -> WRMSSEOutput:
        """Score one forecast matrix (series × 28) against actuals."""
        actual = np.asarray(actual_wide, dtype=np.float64)
        forecast = np.asarray(forecast_wide, dtype=np.float64)
        if actual.shape != forecast.shape or forecast.shape[1] != HORIZON:
            raise ValueError(
                f"actual/forecast must be aligned (series × {HORIZON}); got "
                f"{actual.shape} and {forecast.shape}"
            )
        level_rows = []
        series_blocks = []
        for level in self._levels:
            if level.group_matrix is None:
                agg_actual, agg_forecast = actual, forecast
            else:
                agg_actual = level.group_matrix.dot(actual)
                agg_forecast = level.group_matrix.dot(forecast)
            rmse = np.sqrt(np.mean((agg_forecast - agg_actual) ** 2, axis=1))
            with np.errstate(divide="ignore", invalid="ignore"):
                rmsse = rmse / level.scale
            rmsse[np.isnan(level.scale)] = np.nan
            n_unscored = int(np.isnan(rmsse).sum())
            if n_unscored:
                warnings.warn(
                    f"{level.level_id}: {n_unscored} series excluded "
                    f"(constant trimmed history → scale 0)",
                    stacklevel=2,
                )
            level_rows.append(
                {
                    "level_id": level.level_id,
                    "n_series": len(rmsse),
                    "n_scored": len(rmsse) - n_unscored,
                    "wrmsse": float(np.nansum(level.weight * rmsse)),
                }
            )
            series_blocks.append(
                pd.DataFrame(
                    {
                        "level_id": level.level_id,
                        "key": level.keys,
                        "weight": level.weight,
                        "rmsse": rmsse,
                    }
                )
            )
        per_level = pd.DataFrame(level_rows)
        return WRMSSEOutput(
            score=float(per_level["wrmsse"].mean()),
            per_level=per_level,
            per_level_series=pd.concat(series_blocks, ignore_index=True),
        )


def wrmsse(
    items: pd.DataFrame,
    history_wide: np.ndarray,
    actual_wide: np.ndarray,
    forecast_wide: np.ndarray,
    weights: pd.DataFrame | None = None,
) -> WRMSSEOutput:
    """One-shot official WRMSSE for a single forecast matrix."""
    if weights is None:
        weights = load_weights()
    return WrmsseScorer(items, history_wide, weights).score(actual_wide, forecast_wide)
