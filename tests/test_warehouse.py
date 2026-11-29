"""Warehouse tests: typed views over the tiny synthetic Parquet store."""

from __future__ import annotations


def test_fact_sales_join(tiny_wh) -> None:
    n = tiny_wh.sql("SELECT COUNT(*) FROM fact_sales").fetchall()[0][0]
    assert n == 28
    row = tiny_wh.sql(
        "SELECT store_id, state_id FROM fact_sales WHERE unique_id = 'FOO_1_CA_1' LIMIT 1"
    ).fetchall()[0]
    assert row == ("CA_1", "CA")


def test_v_store_day_aggregation(tiny_wh) -> None:
    """Hand-computed store-day totals from the fixture."""
    rows = {
        (r[0], r[1]): r[2]
        for r in tiny_wh.sql(
            "SELECT store_id, ds::VARCHAR AS ds, units "
            "FROM v_store_day WHERE ds = '2011-01-29'"
        ).fetchall()
    }
    assert rows[("CA_1", "2011-01-29")] == 0 + 1  # FOO_1: 0, FOO_2: 1
    assert rows[("TX_1", "2011-01-29")] == 3 + 0


def test_v_series_summary_sb_classification(tiny_wh) -> None:
    """Syntetos–Boylan classification on hand-computed profiles."""
    cls = {
        r[0]: (r[1], r[2])
        for r in tiny_wh.sql("SELECT unique_id, sb_class, adi FROM v_series_summary").fetchall()
    }
    # FOO_1_TX_1: sells 3 every day → ADI = 1.0, CV² = 0 → smooth
    assert cls["FOO_1_TX_1"] == ("smooth", 1.0)
    # FOO_2_TX_1: y = [0,1,2,3,4,5,6] → ADI = 7/6 ≈ 1.17, CV² = 3.5/12.25 ≈ 0.286 → smooth
    assert cls["FOO_2_TX_1"][0] == "smooth"
    # FOO_2_CA_1: a single nonzero day out of 7 → ADI = 7 → beyond smooth/erratic boundary
    assert cls["FOO_2_CA_1"][1] == 7.0


def test_v_calendar_features_snap_by_state(tiny_wh) -> None:
    """SNAP flags must resolve to the *store's* state."""
    rows = {
        (r[0], r[1]): r[2]
        for r in tiny_wh.sql(
            "SELECT state_id, ds::VARCHAR AS ds, snap "
            "FROM v_calendar_features WHERE ds = '2011-01-29'"
        ).fetchall()
    }
    assert rows[("CA", "2011-01-29")] == 1
    assert rows[("TX", "2011-01-29")] == 0


def test_warehouse_missing_store_raises(tiny_m5_root) -> None:
    import pytest

    from jforecast.config import Paths
    from jforecast.warehouse.duckdb_warehouse import Warehouse

    empty = Paths.from_root(tiny_m5_root.root.parent / "never-ingested").ensure_dirs()
    with pytest.raises(FileNotFoundError, match="jforecast ingest"):
        Warehouse.open(empty)
