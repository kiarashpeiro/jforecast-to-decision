"""Official M5 WRMSSE, replicated 1:1 from the committee's R reference.

Reference: ``Estimate WRMSSE.R`` + ``weights_validation.csv`` from the official
M5-methods materials (see docs/BENCHMARKS.md for provenance). The algorithm:

1. Aggregate demand (and forecasts) to each of the 12 hierarchy levels.
2. Per level-series, trim the in-sample history at its **first non-zero day**.
3. ``RMSSE = sqrt( mean((frc − out)²) / mean(diff(insample)²) )`` — note the
   scale uses one-step differences *after* trimming.
4. ``WRMSSE = Σ_levels Σ_series weight · RMSSE``; the competition score is the
   mean over the 12 level sums (each level's weights sum to 1).

The bottom (Level 12) matrix is built once; higher levels are aggregated by
sparse group-indicator multiplication, so all 12 levels cost one sparse matmul
each instead of a 12× groupby over the 58M-row long table.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

#: (level_id, grouping columns in (Agg_Level_1, Agg_Level_2) order)
LEVELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Level1", ()),
    ("Level2", ("state_id",)),
    ("Level3", ("store_id",)),
    ("Level4", ("cat_id",)),
    ("Level5", ("dept_id",)),
    ("Level6", ("state_id", "cat_id")),
    ("Level7", ("state_id", "dept_id")),
    ("Level8", ("store_id", "cat_id")),
    ("Level9", ("store_id", "dept_id")),
    ("Level10", ("item_id",)),
    ("Level11", ("state_id", "item_id")),
    ("Level12", ("item_id", "store_id")),
)

WEIGHTS_FILENAME = "weights_validation.csv"


@dataclass(frozen=True)
class WRMSSEOutput:
    score: float
    per_level: pd.DataFrame  # level_id, n_series, wrmsse (weighted sum)
    per_level_series: pd.DataFrame  # level_id, key, weight, rmsse


def load_weights(path: Path | None = None) -> pd.DataFrame:
    """Load the official weights file into a keyed frame (level_id, key, weight)."""
    path = path or Path(__file__).parents[3] / "benchmarks" / WEIGHTS_FILENAME
    w = pd.read_csv(path)
    w["key"] = w["Agg_Level_1"].astype(str) + "|" + w["Agg_Level_2"].astype(str)
    return w[["Level_id", "key", "weight"]]


def _group_keys(items: pd.DataFrame, group_cols: tuple[str, ...]) -> pd.Series:
    """Composite key matching the weights file: 'Agg_Level_1|Agg_Level_2'."""
    if not group_cols:
        return pd.Series(["Total|X"] * len(items), index=items.index)
    a1, a2 = group_cols[0], (group_cols[1] if len(group_cols) > 1 else group_cols[0])
    if len(group_cols) == 1:
        return items[a1].astype(str) + "|X"
    return items[a1].astype(str) + "|" + items[a2].astype(str)


def _trim_at_first_nonzero(mat: np.ndarray) -> np.ndarray:
    """Return start index of first nonzero per row (0 if the row is all zero)."""
    nonzero = mat > 0
    has_any = nonzero.any(axis=1)
    starts = np.where(has_any, nonzero.argmax(axis=1), 0)
    return starts


def _level_rmsse(
    agg_hist: np.ndarray,
    agg_out: np.ndarray,
    agg_frc: np.ndarray,
) -> np.ndarray:
    """RMSSE for a block of aggregated series, matching the official R exactly."""
    starts = _trim_at_first_nonzero(agg_hist)
    scales = np.empty(len(agg_hist))
    for i, s in enumerate(starts):
        trimmed = agg_hist[i, s:].astype(np.float64)
        if trimmed.size <= 1:
            scales[i] = np.nan
            continue
        diffs = np.diff(trimmed)
        denom = (diffs**2).mean()
        scales[i] = np.sqrt(denom) if denom > 0 else np.nan
    rmse = np.sqrt(((agg_frc.astype(np.float64) - agg_out.astype(np.float64)) ** 2).mean(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = rmse / scales
    return out


def wrmsse(
    items: pd.DataFrame,
    history_wide: np.ndarray,
    actual_wide: np.ndarray,
    forecast_wide: np.ndarray,
    weights: pd.DataFrame | None = None,
) -> WRMSSEOutput:
    """Compute the official WRMSSE.

    ``items`` must be ordered identically to the rows of the three matrices.
    ``history_wide`` covers d_1…d_1913 (validation-round train);
    ``actual_wide``/``forecast_wide`` are (n_series × 28) for d_1914…d_1941.
    """
    if not (len(items) == history_wide.shape[0] == actual_wide.shape[0] == forecast_wide.shape[0]):
        raise ValueError("items and matrices must share row count and order")
    if actual_wide.shape[1] != 28 or forecast_wide.shape[1] != 28:
        raise ValueError("official WRMSSE requires the 28-day horizon")
    weights = load_weights() if weights is None else weights

    n = len(items)
    rows = np.arange(n)
    level_rows = []
    series_rows = []

    for level_id, group_cols in LEVELS:
        keys = _group_keys(items, group_cols)
        codes, uniq = pd.factorize(keys)
        g = sparse.csr_matrix(
            (np.ones(n, dtype=np.float32), (codes, rows)),
            shape=(len(uniq), n),
        )
        agg_hist = np.asarray(g @ history_wide)
        agg_out = np.asarray(g @ actual_wide)
        agg_frc = np.asarray(g @ forecast_wide)
        rmsse = _level_rmsse(agg_hist, agg_out, agg_frc)

        level_w = weights[weights["Level_id"] == level_id].copy()
        merged = level_w.merge(
            pd.DataFrame({"key": list(uniq), "rmsse": rmsse}), on="key", how="left"
        )
        missing_keys = set(merged.loc[merged["rmsse"].isna(), "key"]) - set(uniq)
        if missing_keys:
            raise ValueError(
                f"{level_id}: weights rows without matching series: {sorted(missing_keys)[:5]}"
            )
        # NaN rmsse here means a *constant* aggregated series (scale = 0) — the
        # official R would divide by zero (Inf). We exclude it from the level
        # sum with a warning rather than poisoning the whole level.
        unscored = merged.loc[merged["rmsse"].isna(), "key"].tolist()
        if unscored:
            warnings.warn(
                f"{level_id}: {len(unscored)} series excluded (constant history): "
                f"{unscored[:5]}",
                stacklevel=2,
            )
        contrib = merged["weight"] * merged["rmsse"]
        level_rows.append({
            "level_id": level_id,
            "n_series": len(merged),
            "n_scored": int(merged["rmsse"].notna().sum()),
            "wrmsse": float(contrib.sum(skipna=True)),
        })
        series_rows.append(merged.assign(level_id=level_id))

    per_level = pd.DataFrame(level_rows)
    per_level_series = pd.concat(series_rows, ignore_index=True)
    return WRMSSEOutput(
        score=float(per_level["wrmsse"].mean()),
        per_level=per_level,
        per_level_series=per_level_series,
    )
