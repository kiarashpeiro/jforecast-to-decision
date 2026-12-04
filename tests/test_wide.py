"""Wide-matrix loader tests: explicit indexing, completeness enforcement, pivots."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from jforecast.warehouse.wide import load_history_matrix, wide_from_long

# Fixture demand (conftest): id → d_1 … d_7
DEMAND = {
    "FOO_1_CA_1": [0, 2, 1, 3, 0, 5, 1],
    "FOO_2_CA_1": [1, 0, 0, 0, 0, 0, 0],
    "FOO_1_TX_1": [3, 3, 3, 3, 3, 3, 3],
    "FOO_2_TX_1": [0, 1, 2, 3, 4, 5, 6],
}


def test_matrix_matches_fixture(tiny_parquet_store) -> None:
    wide = load_history_matrix(tiny_parquet_store)
    assert wide.unique_ids.tolist() == sorted(DEMAND)
    assert wide.n_series == 4 and wide.n_days == 7
    assert wide.days[0] == np.datetime64("2011-01-29", "D")
    assert wide.days[-1] == np.datetime64("2011-02-04", "D")
    for i, uid in enumerate(wide.unique_ids):
        assert wide.mat[i].tolist() == DEMAND[uid]
    assert wide.mat.dtype == np.float32


def test_subset_and_truncation(tiny_parquet_store) -> None:
    wide = load_history_matrix(
        tiny_parquet_store,
        unique_ids=["FOO_2_TX_1", "FOO_1_TX_1"],
        max_days=3,
        chunk_size=1,  # force several chunks
    )
    assert wide.unique_ids.tolist() == ["FOO_1_TX_1", "FOO_2_TX_1"]
    assert wide.n_days == 3
    assert wide.mat.tolist() == [[3.0, 3.0, 3.0], [0.0, 1.0, 2.0]]


def test_order_does_not_depend_on_file_layout(tiny_parquet_store) -> None:
    """Shuffle the Parquet store physically: the loader must return the same matrix."""
    sales_path = tiny_parquet_store.interim / "sales_long.parquet"
    shuffled = pd.read_parquet(sales_path).sample(frac=1.0, random_state=7)
    shuffled.to_parquet(sales_path, index=False)
    wide = load_history_matrix(tiny_parquet_store, chunk_size=2)
    for i, uid in enumerate(wide.unique_ids):
        assert wide.mat[i].tolist() == DEMAND[uid]


def test_incomplete_store_raises(tiny_parquet_store) -> None:
    """Dropping one (series, day) row must be caught, not silently filled."""
    sales_path = tiny_parquet_store.interim / "sales_long.parquet"
    df = pd.read_parquet(sales_path)
    dropped = df[~((df["unique_id"] == "FOO_1_CA_1") & (df["ds"] == df["ds"].max()))]
    assert len(dropped) == len(df) - 1
    dropped.to_parquet(sales_path, index=False)
    with pytest.raises(ValueError, match="received no demand value"):
        load_history_matrix(tiny_parquet_store)


def test_unknown_series_yields_empty_block_error(tiny_parquet_store) -> None:
    with pytest.raises(ValueError, match="no demand value"):
        load_history_matrix(tiny_parquet_store, unique_ids=["NOPE_1_CA_1"])


def test_wide_from_long_labels_axes() -> None:
    days = [pd.Timestamp("2016-04-25") + pd.Timedelta(days=i) for i in range(3)]
    long = pd.DataFrame(
        {
            "unique_id": ["b", "a", "b", "a", "b", "a"],
            "ds": [days[0], days[2], days[1], days[0], days[2], days[1]],
            "y": [5.0, 3.0, 4.0, 1.0, 6.0, 2.0],
        }
    )
    out = wide_from_long(long, "y", ["a", "b"], days)
    assert out.tolist() == [[1.0, 2.0, 3.0], [5.0, 4.0, 6.0]]


def test_wide_from_long_missing_cell_raises() -> None:
    long = pd.DataFrame(
        {
            "unique_id": ["a", "a", "b"],
            "ds": list(range(3)),
            "y": [1.0, 2.0, 3.0],
        }
    )
    with pytest.raises(ValueError, match="cells missing"):
        wide_from_long(long, "y", ["a", "b"], [0, 1, 2])


def test_first_fixture_day_is_the_official_m5_start(tiny_parquet_store) -> None:
    wide = load_history_matrix(tiny_parquet_store)
    assert wide.days[0].astype(object) == dt.date(2011, 1, 29)


def test_wide_from_long_normalises_datetime_resolution() -> None:
    """pandas (ns) and DuckDB/Arrow (us) labels must compare equal."""
    days_ns = pd.date_range("2016-04-25", periods=3, freq="D")  # datetime64[ns]
    long = pd.DataFrame(
        {
            "unique_id": ["a", "a", "a", "b", "b", "b"],
            "ds": days_ns.append(days_ns).as_unit("us"),  # datetime64[us]
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    assert long["ds"].dtype == "datetime64[us]"
    out = wide_from_long(long, "y", ["a", "b"], list(days_ns))
    assert out.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]


def test_wide_from_long_reports_a_total_key_mismatch() -> None:
    long = pd.DataFrame({"unique_id": ["a", "a"], "ds": [1, 2], "y": [1.0, 2.0]})
    with pytest.raises(ValueError, match="key mismatch"):
        wide_from_long(long, "y", ["a"], [10, 20])
