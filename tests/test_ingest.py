"""Ingest tests: wide → long correctness on the tiny synthetic M5 dataset."""

from __future__ import annotations

import datetime as dt

import duckdb
import pytest

from jforecast.data.ingest import ingest


def test_ingest_row_counts(tiny_parquet_store) -> None:
    result = ingest(tiny_parquet_store)  # idempotent re-run
    assert result.n_series == 4
    assert result.n_days == 7
    assert result.n_rows == 4 * 7


def test_long_format_preserves_total_demand(tiny_parquet_store) -> None:
    """The unpivot must not create or destroy demand units — the core invariant.

    Cross-implementation check: DuckDB (long) vs pandas (wide) must agree —
    two independent computation paths.
    """
    import pandas as pd

    con = duckdb.connect()
    sales_pq = tiny_parquet_store.interim.joinpath("sales_long.parquet").as_posix()
    sales_csv = tiny_parquet_store.raw.joinpath("sales_train_validation.csv").as_posix()
    long_total = con.sql(f"SELECT SUM(y) FROM read_parquet('{sales_pq}')").fetchall()[0][0]
    wide = pd.read_csv(sales_csv)
    day_cols = [c for c in wide.columns if c.startswith("d_")]
    wide_total = int(wide[day_cols].to_numpy().sum())
    con.close()
    assert long_total == wide_total == 55  # hand-computed sum of the fixture


def test_dates_mapped_from_calendar(tiny_parquet_store) -> None:
    con = duckdb.connect()
    sales_pq = tiny_parquet_store.interim.joinpath("sales_long.parquet").as_posix()
    rel = con.sql(f"SELECT DISTINCT ds FROM read_parquet('{sales_pq}') ORDER BY ds")
    dates = [r[0] for r in rel.fetchall()]
    con.close()
    assert dates[0] == dt.date(2011, 1, 29)  # official M5 calendar start
    assert dates[-1] == dt.date(2011, 2, 4)
    assert all(b - a == dt.timedelta(days=1) for a, b in zip(dates, dates[1:], strict=False))


def test_dims_and_calendar(tiny_parquet_store) -> None:
    con = duckdb.connect()
    interim = tiny_parquet_store.interim.as_posix()
    items = con.sql(
        f"SELECT * FROM read_parquet('{interim}/items.parquet') ORDER BY unique_id"
    ).fetchall()
    cal = con.sql(
        f"SELECT COUNT(*), MIN(date), MAX(date) FROM read_parquet('{interim}/calendar.parquet')"
    ).fetchall()[0]
    prices = con.sql(
        f"SELECT COUNT(*), MAX(sell_price) FROM read_parquet('{interim}/prices.parquet')"
    ).fetchall()[0]
    con.close()

    assert len(items) == 4
    assert items[0][0] == "FOO_1_CA_1"
    assert items[0][5] == "CA"
    assert cal == (7, dt.date(2011, 1, 29), dt.date(2011, 2, 4))
    assert prices == (5, 10.0)


def test_y_is_integer(tiny_parquet_store) -> None:
    con = duckdb.connect()
    sales = tiny_parquet_store.interim.joinpath("sales_long.parquet").as_posix()
    dtype = con.sql(f"SELECT typeof(y) FROM read_parquet('{sales}') LIMIT 1").fetchall()[0][0]
    con.close()
    assert dtype == "INTEGER"


def test_round_suffix_is_stripped_from_series_ids(tiny_parquet_store) -> None:
    """Real M5 ids end in ``_validation`` / ``_evaluation``; the key must not."""
    con = duckdb.connect()
    interim = tiny_parquet_store.interim.as_posix()
    ids = [
        r[0]
        for r in con.sql(
            f"SELECT DISTINCT unique_id FROM read_parquet('{interim}/sales_long.parquet')"
        ).fetchall()
    ]
    con.close()
    assert sorted(ids) == ["FOO_1_CA_1", "FOO_1_TX_1", "FOO_2_CA_1", "FOO_2_TX_1"]
    assert not any(i.endswith(("_validation", "_evaluation")) for i in ids)


def test_evaluation_file_joins_the_training_table(tiny_full_store) -> None:
    """Both fact tables must share one key, and the full one extends the other."""
    con = duckdb.connect()
    interim = tiny_full_store.interim.as_posix()
    shared_keys = con.sql(
        f"""SELECT count(*) FROM
               (SELECT DISTINCT unique_id FROM read_parquet('{interim}/sales_long.parquet')) a
               JOIN
               (SELECT DISTINCT unique_id FROM read_parquet('{interim}/sales_long_full.parquet')) b
               USING (unique_id)"""
    ).fetchall()[0][0]
    days = con.sql(
        f"SELECT COUNT(DISTINCT ds) FROM read_parquet('{interim}/sales_long_full.parquet')"
    ).fetchall()[0][0]
    # d_8 exists only in the evaluation file: 2 + 0 + 3 + 7 = 12 units.
    extra = con.sql(
        f"SELECT SUM(y) FROM read_parquet('{interim}/sales_long_full.parquet') "
        f"WHERE ds = (SELECT MAX(ds) FROM read_parquet('{interim}/sales_long_full.parquet'))"
    ).fetchall()[0][0]
    con.close()
    assert shared_keys == 4
    assert days == 8
    assert extra == 12


def test_raw_header_is_verified(tiny_m5_root) -> None:
    from jforecast.data.ingest import verify_raw

    verify_raw(tiny_m5_root)  # well-formed fixture passes
    (tiny_m5_root.raw / "calendar.csv").write_text("wrong,header\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not look like the official M5 file"):
        verify_raw(tiny_m5_root)
