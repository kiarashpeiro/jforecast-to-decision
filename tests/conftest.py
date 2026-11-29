"""Shared test fixtures: a tiny synthetic M5-schema dataset.

Mirrors the official M5 file layout (wide sales CSV with ``d_N`` day columns,
calendar with ``d`` → ``date`` mapping, weekly sell prices) so every ingest and
warehouse test runs without network access and in well under a second.
"""

from __future__ import annotations

import datetime as dt

import duckdb
import pytest

from jforecast.config import Paths

START_DATE = dt.date(2011, 1, 29)  # M5 calendar start


def _m5_wide_rows() -> tuple[list[str], list[list[str | int]]]:
    """2 stores × 2 items × 7 days of hand-computed demand."""
    header = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id",
              *[f"d_{i}" for i in range(1, 8)]]
    series = [
        # id,            item,   dept,       cat,        store,  state, d1..d7
        ("FOO_1_CA_1", "FOO_1", "FOOD_1", "FOOD", "CA_1", "CA", 0, 2, 1, 3, 0, 5, 1),
        ("FOO_2_CA_1", "FOO_2", "FOOD_1", "FOOD", "CA_1", "CA", 1, 0, 0, 0, 0, 0, 0),
        ("FOO_1_TX_1", "FOO_1", "FOOD_1", "FOOD", "TX_1", "TX", 3, 3, 3, 3, 3, 3, 3),
        ("FOO_2_TX_1", "FOO_2", "FOOD_1", "FOOD", "TX_1", "TX", 0, 1, 2, 3, 4, 5, 6),
    ]
    return header, [list(r) for r in series]


def _calendar_rows() -> tuple[list[str], list[list[str | int]]]:
    header = ["date", "wm_yr_wk", "weekday", "wday", "month", "year", "d",
              "event_name_1", "event_type_1", "event_name_2", "event_type_2",
              "snap_CA", "snap_TX", "snap_WI"]
    rows = []
    for i in range(1, 8):
        date = START_DATE + dt.timedelta(days=i - 1)
        rows.append([date.isoformat(), 11101 + (i - 1) // 7, date.strftime("%A"),
                     (i % 7) + 1, date.month, date.year, f"d_{i}",
                     "EventA" if i == 3 else "", "Sport" if i == 3 else "", "", "",
                     1 if i % 2 else 0, 0, 1 if i > 5 else 0])
    return header, rows


@pytest.fixture()
def tiny_m5_root(tmp_path) -> Paths:
    """Write the tiny M5 dataset into a temp root and return its Paths."""
    paths = Paths.from_root(tmp_path).ensure_dirs()

    header, rows = _m5_wide_rows()
    sales_csv = paths.raw / "sales_train_validation.csv"
    sales_csv.write_text("\n".join(
        [",".join(header)] + [",".join(str(c) for c in r) for r in rows]
    ), encoding="utf-8")

    cal_header, cal_rows = _calendar_rows()
    cal_csv = paths.raw / "calendar.csv"
    cal_csv.write_text("\n".join(
        [",".join(cal_header)] + [",".join(str(c) for c in r) for r in cal_rows]
    ), encoding="utf-8")

    # Prices: 2 weeks, only some rows (sparse by design, like M5).
    price_header = ["store_id", "item_id", "wm_yr_wk", "sell_price"]
    price_rows = [
        ["CA_1", "FOO_1", "11101", "2.5"],
        ["CA_1", "FOO_1", "11102", "2.0"],
        ["CA_1", "FOO_2", "11101", "10.0"],
        ["TX_1", "FOO_1", "11101", "2.7"],
    ]
    price_csv = paths.raw / "sell_prices.csv"
    price_csv.write_text("\n".join(
        [",".join(price_header)] + [",".join(r) for r in price_rows]
    ), encoding="utf-8")

    return paths


@pytest.fixture()
def tiny_parquet_store(tiny_m5_root: Paths) -> Paths:
    """Run the ingest once for warehouse tests."""
    from jforecast.data.ingest import ingest

    ingest(tiny_m5_root)
    return tiny_m5_root


@pytest.fixture()
def tiny_wh(tiny_parquet_store: Paths) -> duckdb.DuckDBPyConnection:
    from jforecast.warehouse.duckdb_warehouse import Warehouse

    wh = Warehouse.open(tiny_parquet_store, read_only=False)
    yield wh.con
    wh.close()
