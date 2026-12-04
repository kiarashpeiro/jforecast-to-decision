"""The 12-level M5 aggregation hierarchy (official definitions).

Level ids, groupings and key layout follow the committee's reference scripts
(``Estimate weights.R`` / ``Estimate WRMSSE.R``): a level's key is
``"{Agg_Level_1}|{Agg_Level_2}"``, with ``"X"`` as a placeholder wherever the
official files use it.
"""

from __future__ import annotations

import pandas as pd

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

LEVEL_NAMES: tuple[str, ...] = tuple(level_id for level_id, _ in LEVELS)


def group_keys(items: pd.DataFrame, group_cols: tuple[str, ...]) -> pd.Series:
    """Composite official key for every row of ``items`` at one hierarchy level."""
    if not group_cols:
        return pd.Series(["Total|X"] * len(items), index=items.index)
    first = items[group_cols[0]].astype(str)
    if len(group_cols) == 1:
        return first + "|X"
    return first + "|" + items[group_cols[1]].astype(str)
