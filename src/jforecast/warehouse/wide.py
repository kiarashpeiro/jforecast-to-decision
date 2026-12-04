"""Bounded-memory wide (series × day) matrices from the Parquet store.

The long sales table is 58.3M rows; pivoting it in pandas needs several GB
(a 2 GB reallocation failure on a 6 GB machine is what motivated this module).
Instead every (series, day) cell is placed by *explicit index*: DuckDB joins
each long row to its series index and its day index and returns integer
coordinate arrays for one chunk of series at a time, which are scattered into
a preallocated matrix. Peak memory ≈ the matrix itself (233 MB in float32 for
all of M5) plus one chunk of coordinates.

No assumption is made about the physical row order of the Parquet file, and
completeness is enforced: every cell of the requested block must be written.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from jforecast.config import Paths
from jforecast.duck import connect  # noqa: F401  (re-exported: project-wide connection)


@dataclass(frozen=True)
class WideHistory:
    """Training-history matrix with its row and column labels.

    ``unique_ids`` is sorted ascending; ``days`` is ascending; ``mat[i, j]``
    is the demand of series ``unique_ids[i]`` on ``days[j]`` (float32).
    """

    unique_ids: np.ndarray
    days: np.ndarray
    mat: np.ndarray

    @property
    def n_series(self) -> int:
        return self.mat.shape[0]

    @property
    def n_days(self) -> int:
        return self.mat.shape[1]


def load_history_matrix(
    paths: Paths,
    unique_ids: Sequence[str] | None = None,
    max_days: int | None = None,
    last_days: int | None = None,
    chunk_size: int = 4000,
) -> WideHistory:
    """Load a (series × day) demand matrix without materializing the long table.

    ``unique_ids`` selects a subset (sorted internally); ``max_days`` keeps
    only the first N days of the store (e.g. a training window ending before
    a validation cutoff) and ``last_days`` only the last N (e.g. the most
    recent training year). The two are mutually exclusive.
    """
    if max_days is not None and last_days is not None:
        raise ValueError("give either max_days or last_days, not both")
    sales = (paths.interim / "sales_long.parquet").as_posix()
    items = (paths.interim / "items.parquet").as_posix()
    calendar = (paths.interim / "calendar.parquet").as_posix()
    con = connect(paths)
    try:
        if unique_ids is None:
            ids = np.asarray(
                con.sql(
                    f"SELECT unique_id FROM read_parquet('{items}') ORDER BY unique_id"
                ).fetchnumpy()["unique_id"],
                dtype=object,
            )
        else:
            ids = np.array(sorted(set(unique_ids)), dtype=object)
        n_series = len(ids)
        if n_series == 0:
            raise ValueError("no series requested")

        first_day, last_day = con.sql(
            f"SELECT MIN(ds), MAX(ds) FROM read_parquet('{sales}')"
        ).fetchall()[0]
        ordered_days = (
            f"SELECT date FROM read_parquet('{calendar}') "
            f"WHERE date >= DATE '{first_day}' AND date <= DATE '{last_day}' ORDER BY date"
        )
        requested = max_days if max_days is not None else last_days
        if requested is not None:
            if requested < 1:
                raise ValueError("max_days and last_days must be >= 1")
            total = con.sql(f"SELECT COUNT(*) FROM ({ordered_days})").fetchall()[0][0]
            if total < requested:
                raise ValueError(
                    f"the store has only {total} days, fewer than the {requested} requested"
                )
            offset = requested - 1 if max_days is not None else total - requested
            edge = con.sql(f"{ordered_days} LIMIT 1 OFFSET {offset}").fetchall()[0][0]
            if max_days is not None:
                last_day = edge  # first N days: move the end forward
            else:
                first_day = edge  # last N days: move the start forward
        days = np.asarray(
            con.sql(
                f"SELECT date FROM read_parquet('{calendar}') "
                f"WHERE date >= DATE '{first_day}' AND date <= DATE '{last_day}' ORDER BY date"
            ).fetchnumpy()["date"],
            dtype="datetime64[D]",
        )
        n_days = len(days)

        mat = np.full((n_series, n_days), np.nan, dtype=np.float32)
        index = pd.DataFrame({"unique_id": ids, "i": np.arange(n_series, dtype=np.int64)})
        for lo in range(0, n_series, chunk_size):
            hi = min(lo + chunk_size, n_series)
            part = index.iloc[lo:hi]  # kept alive for the duration of the scan
            con.register("_jforecast_chunk", part)
            coords = con.sql(
                f"""
                SELECT c.i AS i, d.j AS j, s.y AS y
                FROM read_parquet('{sales}') s
                JOIN _jforecast_chunk c ON c.unique_id = s.unique_id
                JOIN (
                    SELECT date AS ds, ROW_NUMBER() OVER (ORDER BY date) - 1 AS j
                    FROM read_parquet('{calendar}')
                    WHERE date >= DATE '{first_day}' AND date <= DATE '{last_day}'
                ) d ON d.ds = s.ds
                """
            ).fetchnumpy()
            con.unregister("_jforecast_chunk")
            mat[coords["i"], coords["j"]] = coords["y"]  # i is the global row index
            n_empty = int(np.isnan(mat[lo:hi]).sum())
            if n_empty:
                raise ValueError(
                    f"{n_empty} (series, day) cells received no demand value between "
                    f"series positions {lo} and {hi} — the Parquet store is not complete"
                )
    finally:
        con.close()
    return WideHistory(unique_ids=ids, days=days, mat=mat)


def _aligned_index(labels, like: pd.Index) -> pd.Index:
    """Reindex labels so they compare equal to ``like``.

    Datetimes are normalised to nanosecond resolution: pandas (nanoseconds)
    and DuckDB/Arrow (microseconds) otherwise produce labels that look
    identical but never match.
    """
    index = pd.Index(labels)
    if isinstance(like, pd.DatetimeIndex):
        if not isinstance(index, pd.DatetimeIndex):
            index = pd.DatetimeIndex(index)
        return index.as_unit("ns")
    return index


def wide_from_long(
    df: pd.DataFrame,
    value_col: str,
    unique_ids: Sequence[str],
    columns: Sequence,
    key_col: str = "ds",
    id_col: str = "unique_id",
) -> np.ndarray:
    """Pivot a *small* long frame (≤ a few million rows) to a labelled matrix.

    Rows follow ``unique_ids`` and columns follow ``columns``; any missing
    (series, column) cell raises — the caller asked for a complete block.
    """
    pivoted = df.pivot(index=id_col, columns=key_col, values=value_col)
    row_labels = _aligned_index(unique_ids, pd.Index(pivoted.index))
    col_labels = _aligned_index(columns, pd.Index(pivoted.columns))
    missing_rows = len(pd.Index(pivoted.index).difference(row_labels))
    missing_cols = len(pd.Index(pivoted.columns).difference(col_labels))
    if missing_rows == len(pivoted.index) or (missing_cols == len(pivoted.columns)):
        raise ValueError(
            f"no {'series' if missing_rows == len(pivoted.index) else 'column'} labels of "
            f"'{value_col}' matched the requested labels — key mismatch "
            f"(index dtype {pivoted.index.dtype}, columns dtype {pivoted.columns.dtype})"
        )
    pivoted = pivoted.reindex(index=row_labels, columns=col_labels)
    out = pivoted.to_numpy(dtype=np.float64)
    if np.isnan(out).any():
        missing = int(np.isnan(out).sum())
        raise ValueError(f"{missing} (series, column) cells missing for '{value_col}'")
    return out
