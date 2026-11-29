"""M5 ingest: Kaggle CSVs → canonical long-format Parquet store.

The M5 competition ships *wide* CSVs (one column per day, ``d_1 … d_1913``).
We normalize to a long-format Parquet store keyed on ``unique_id``/``ds`` — the
StatsForecast convention — and never touch the raw CSVs afterwards.

Ingestion runs through DuckDB SQL (``UNPIVOT`` over the day columns) rather than
pandas: it is columnar and stays in bounded memory for the full
30,490-series × 1,913-day matrix (~58.3M rows).

M5 data is © Walmart; we download it via the official Kaggle channel and never
commit it (see .gitignore).
"""

from __future__ import annotations

import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

import duckdb

from jforecast.config import Paths

KAGGLE_COMPETITION = "m5-forecasting-accuracy"

SALES_VALIDATION = "sales_train_validation.csv"
SALES_EVALUATION = "sales_train_evaluation.csv"
CALENDAR = "calendar.csv"
PRICES = "sell_prices.csv"

#: files needed for the standard validation pipeline
REQUIRED_FILES: tuple[str, ...] = (SALES_VALIDATION, CALENDAR, PRICES)
#: extra file for the final one-shot evaluation horizon (d_1914…d_1941)
EVALUATION_FILES: tuple[str, ...] = (*REQUIRED_FILES, SALES_EVALUATION)

# Validation horizon ends at d_1913 (official M5 validation split); the
# evaluation file adds the final 28 days, d_1914…d_1941.
VALIDATION_LAST_DAY = 1913
EVALUATION_LAST_DAY = 1941

_META_COLS: tuple[str, ...] = ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id")
_SALES_TYPES: dict[str, str] = {c: "VARCHAR" for c in _META_COLS}
_CALENDAR_TYPES: dict[str, str] = {
    "d": "VARCHAR", "date": "DATE", "wm_yr_wk": "INTEGER", "weekday": "VARCHAR",
    "wday": "INTEGER", "month": "INTEGER", "year": "INTEGER",
    "event_name_1": "VARCHAR", "event_type_1": "VARCHAR",
    "event_name_2": "VARCHAR", "event_type_2": "VARCHAR",
    "snap_CA": "INTEGER", "snap_TX": "INTEGER", "snap_WI": "INTEGER",
}
_PRICE_TYPES: dict[str, str] = {"store_id": "VARCHAR", "item_id": "VARCHAR",
                                "wm_yr_wk": "INTEGER", "sell_price": "DOUBLE"}


@dataclass(frozen=True)
class IngestResult:
    """Artifacts written by one :func:`ingest` run, with row counts for verification."""

    sales_long: Path
    calendar: Path
    prices: Path
    items: Path
    n_series: int
    n_days: int
    n_rows: int


def ensure_raw(paths: Paths, evaluation: bool = False) -> None:
    """Make sure the raw M5 CSVs exist, downloading from Kaggle if needed."""
    required = EVALUATION_FILES if evaluation else REQUIRED_FILES
    if all((paths.raw / f).exists() for f in required):
        return
    paths.raw.mkdir(parents=True, exist_ok=True)
    zip_path = paths.raw / f"{KAGGLE_COMPETITION}.zip"
    if not zip_path.exists():
        subprocess.run(
            ["kaggle", "competitions", "download", "-c", KAGGLE_COMPETITION, "-p", str(paths.raw)],
            check=True,
        )
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(paths.raw)


def ingest(paths: Paths, evaluation: bool = False) -> IngestResult:
    """Build the canonical Parquet store from raw M5 CSVs.

    ``evaluation=True`` additionally ingests ``sales_train_evaluation.csv`` into
    ``sales_long_full.parquet`` (1941 days) for the final one-shot horizon check;
    ``sales_long.parquet`` (1913 days) is always produced so downstream phases
    have a stable artifact name.
    """
    ensure_raw(paths, evaluation=evaluation)
    paths.ensure_dirs()
    con = duckdb.connect()  # in-memory: DuckDB writes straight to Parquet
    cal_csv = (paths.raw / CALENDAR).as_posix()
    cal = (
        f"read_csv('{cal_csv}', header=true, "
        f"types={_sql_types(_CALENDAR_TYPES)})"
    )

    # --- fact: long sales (unique_id × ds × y), dates joined from calendar ---
    sales_out = paths.interim / "sales_long.parquet"
    _copy_sales(con, paths, SALES_VALIDATION, cal, sales_out)

    # --- optional full horizon (evaluation file, d_1914…d_1941 added) ---
    if evaluation:
        _copy_sales(con, paths, SALES_EVALUATION, cal,
                    paths.interim / "sales_long_full.parquet")

    # --- dims: series metadata (one row per unique_id) ---
    items_out = paths.interim / "items.parquet"
    _copy(
        con,
        f"""
        SELECT DISTINCT id AS unique_id, item_id, dept_id, cat_id, store_id, state_id
        FROM read_csv('{(paths.raw / SALES_VALIDATION).as_posix()}',
                      header=true, types={_sql_types(_SALES_TYPES)})
        ORDER BY unique_id
        """,
        items_out,
    )

    # --- calendar + prices: typed copies ---
    calendar_out = paths.interim / "calendar.parquet"
    _copy(con, f"SELECT * FROM {cal} ORDER BY date", calendar_out)

    prices_out = paths.interim / "prices.parquet"
    _copy(
        con,
        f"SELECT * FROM read_csv('{(paths.raw / PRICES).as_posix()}', "
        f"header=true, types={_sql_types(_PRICE_TYPES)})",
        prices_out,
    )

    stats = con.sql(
        f"SELECT COUNT(*) AS n_rows, COUNT(DISTINCT unique_id) AS n_series, "
        f"COUNT(DISTINCT ds) AS n_days FROM read_parquet('{sales_out.as_posix()}')"
    ).fetchall()[0]
    con.close()

    return IngestResult(
        sales_long=sales_out,
        calendar=calendar_out,
        prices=prices_out,
        items=items_out,
        n_series=int(stats[1]),
        n_days=int(stats[2]),
        n_rows=int(stats[0]),
    )


def _copy_sales(con: duckdb.DuckDBPyConnection, paths: Paths,
                csv_name: str, cal_table_sql: str, out_path: Path) -> None:
    """Unpivot one wide sales CSV into the long fact table, dating every row.

    Day columns match the regex ``d_\\d+``; the join against ``calendar.csv``
    maps each ``d_N`` to its real date, so ``ds`` is a genuine DATE column.
    """
    _copy(
        con,
        f"""
        SELECT
            s.id AS unique_id,
            c.date AS ds,
            CAST(s.y AS INTEGER) AS y
        FROM read_csv('{(paths.raw / csv_name).as_posix()}',
                      header=true, types={_sql_types(_SALES_TYPES)})
        UNPIVOT (y FOR day_col IN (COLUMNS('d_\\d+'))) AS s
        JOIN {cal_table_sql} AS c
            ON s.day_col = c.d
        ORDER BY unique_id, ds
        """,
        out_path,
    )


def _copy(con: duckdb.DuckDBPyConnection, query: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY ({query}) TO '{out_path.as_posix()}' "
        "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880)"
    )


def _sql_types(types: dict[str, str]) -> str:
    """Render a DuckDB struct literal for ``read_csv(types=…)``."""
    inner = ", ".join(f"'{k}': '{v}'" for k, v in types.items())
    return "{" + inner + "}"
