"""The official M5 WRMSSE weights, recomputed from the ingested data.

Replicates the committee's ``Estimate weights.R`` 1:1 (validation round):

1. **Level 12** — per product × store series, ``Dollar_Sales`` is the sum of
   ``sell_price × quantity`` over the last 28 days of the training sample
   (``d_1886 … d_1913``), each day valued at that week's catalogue price.
2. **Levels 11 → 1** — ``Dollar_Sales`` summed up the hierarchy.
3. ``weight = round(Dollar_Sales × 12 / Σ_{all 42,840 rows} Dollar_Sales, 12)``.
   Because every level sums to the same total, this is ``Dollar_Sales / total``
   per row, and the weights of each level sum to 1.

Why recompute instead of shipping the official file: (a) reproducibility — a
fresh clone regenerates the weights from the Kaggle source; (b) provenance —
``jforecast verify-weights`` checks the recomputation against an official copy
if one is available locally; (c) redistribution — M5-derived data is never
committed. The match against the official ``weights_validation.csv`` is
reported in docs/BENCHMARKS.md.

One deliberate deviation: the R script propagates ``NA`` if any day of the
28-day window lacks a price. Here an *unpriced day with zero demand* simply
contributes no revenue, while **unpriced demand** (units sold at no known
price) is a data error that raises — it cannot be valued.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from jforecast.config import Paths
from jforecast.forecasting.hierarchy import LEVELS

WINDOW_DAYS = 28
WEIGHT_DECIMALS = 12

#: official spot values (weights_validation.csv, first data row) used by tests
OFFICIAL_FIRST_ROW: tuple[str, str, str, float, float] = (
    "Level12",
    "HOBBIES_1_001",
    "CA_1",
    224.94,
    6.0013126e-05,
)


@dataclass(frozen=True)
class WeightsComparison:
    """Outcome of :func:`compare_with_official`."""

    n_official: int
    n_computed: int
    n_keys_missing_in_computed: int
    n_keys_missing_in_official: int
    max_abs_weight_diff: float
    max_abs_dollar_diff: float
    n_weight_mismatches: int  # rows whose weights differ by more than 1e-9


def compute_weights(paths: Paths) -> pd.DataFrame:
    """Official validation-round weights for all 12 levels (42,840 rows).

    Columns: ``Level_id``, ``Agg_Level_1``, ``Agg_Level_2``, ``key``,
    ``Dollar_Sales``, ``weight``.
    """
    with duckdb.connect(":memory:") as con:
        con.execute("SET memory_limit = '1GB'")
        con.execute("SET threads = 2")
        sales = (paths.interim / "sales_long.parquet").as_posix()
        items = (paths.interim / "items.parquet").as_posix()
        calendar = (paths.interim / "calendar.parquet").as_posix()
        prices = (paths.interim / "prices.parquet").as_posix()
        l12 = con.sql(
            f"""
            WITH last_day AS (SELECT MAX(ds) AS d FROM read_parquet('{sales}')),
            valued AS (
                SELECT s.unique_id, i.item_id, i.dept_id, i.cat_id, i.store_id, i.state_id,
                       p.sell_price, s.y
                FROM read_parquet('{sales}') s
                JOIN read_parquet('{items}') i USING (unique_id)
                JOIN read_parquet('{calendar}') c ON c.date = s.ds
                LEFT JOIN read_parquet('{prices}') p
                       ON p.item_id = i.item_id AND p.store_id = i.store_id
                      AND p.wm_yr_wk = c.wm_yr_wk
                WHERE s.ds > (SELECT d FROM last_day) - INTERVAL {WINDOW_DAYS} DAY
            )
            SELECT unique_id, item_id, dept_id, cat_id, store_id, state_id,
                   SUM(sell_price * y) AS Dollar_Sales,
                   SUM(CASE WHEN sell_price IS NULL AND y > 0 THEN 1 ELSE 0 END)
                       AS unpriced_demand_days
            FROM valued
            GROUP BY ALL
            """
        ).df()

    unpriced = l12.loc[l12["unpriced_demand_days"] > 0, "unique_id"].tolist()
    if unpriced:
        raise ValueError(
            f"{len(unpriced)} series sell units on days with no catalogue price "
            f"(e.g. {unpriced[:5]}); dollar sales cannot be valued."
        )

    blocks = []
    for level_id, group_cols in LEVELS:
        block = pd.DataFrame(
            {
                "Level_id": level_id,
                "Agg_Level_1": ("Total" if not group_cols else l12[group_cols[0]].astype(str)),
                "Agg_Level_2": ("X" if len(group_cols) < 2 else l12[group_cols[1]].astype(str)),
                "Dollar_Sales": l12["Dollar_Sales"],
            }
        )
        blocks.append(
            block.groupby(["Level_id", "Agg_Level_1", "Agg_Level_2"], as_index=False, sort=True)[
                "Dollar_Sales"
            ].sum()
        )
    weights = pd.concat(blocks, ignore_index=True)

    # Same arithmetic as the R script: ×12 over the stacked 12-level total.
    weights["weight"] = (weights["Dollar_Sales"] * 12 / weights["Dollar_Sales"].sum()).round(
        WEIGHT_DECIMALS
    )
    weights["key"] = weights["Agg_Level_1"] + "|" + weights["Agg_Level_2"]
    return weights[["Level_id", "Agg_Level_1", "Agg_Level_2", "key", "Dollar_Sales", "weight"]]


def weights_path(paths: Paths) -> Path:
    return paths.processed / "weights_validation.parquet"


def load_weights(paths: Paths | None = None, recompute: bool = False) -> pd.DataFrame:
    """Weights for the validation round: cached parquet, or recomputed from data."""
    if paths is None:
        from jforecast.config import default_config

        paths = default_config().paths
    cache = weights_path(paths)
    if cache.exists() and not recompute:
        return pd.read_parquet(cache)
    weights = compute_weights(paths)
    cache.parent.mkdir(parents=True, exist_ok=True)
    weights.to_parquet(cache, index=False)
    return weights


def _read_official(path: Path) -> pd.DataFrame:
    """Official CSV layout → keyed frame. Accepts quoted level ids (``"Level12"``)."""
    off = pd.read_csv(path)
    off.columns = [c.strip() for c in off.columns]
    off["Level_id"] = off["Level_id"].astype(str).str.strip().str.strip('"')
    for col in ("Agg_Level_1", "Agg_Level_2"):
        off[col] = off[col].astype(str).str.strip().str.strip('"')
    off["key"] = off["Agg_Level_1"] + "|" + off["Agg_Level_2"]
    return off


def compare_with_official(computed: pd.DataFrame, official_csv: Path) -> WeightsComparison:
    """Check recomputed weights against an official ``weights_*.csv`` copy."""
    off = _read_official(official_csv)
    keys = ["Level_id", "Agg_Level_1", "Agg_Level_2"]
    merged = off.merge(
        computed, on=keys, how="outer", suffixes=("_official", "_computed"), indicator=True
    )
    both = merged[merged["_merge"] == "both"]
    w_diff = (both["weight_official"] - both["weight_computed"]).abs()
    d_diff = (both["Dollar_Sales_official"] - both["Dollar_Sales_computed"]).abs()
    return WeightsComparison(
        n_official=len(off),
        n_computed=len(computed),
        n_keys_missing_in_computed=int((merged["_merge"] == "left_only").sum()),
        n_keys_missing_in_official=int((merged["_merge"] == "right_only").sum()),
        max_abs_weight_diff=float(w_diff.max()) if len(both) else float("nan"),
        max_abs_dollar_diff=float(d_diff.max()) if len(both) else float("nan"),
        n_weight_mismatches=int((w_diff > 1e-9).sum()),
    )
