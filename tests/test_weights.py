"""Weights tests: committee algorithm on the tiny fixture, official-file comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jforecast.forecasting.hierarchy import LEVELS
from jforecast.forecasting.weights import (
    compare_with_official,
    compute_weights,
    load_weights,
    weights_path,
)

# Hand-computed dollar sales for the fixture (7 days, all in priced week 11101):
#   FOO_1_CA_1  0+2+1+3+0+5+1 = 12 units × 2.5 = 30.0
#   FOO_2_CA_1  1 unit          × 10  = 10.0
#   FOO_1_TX_1  3 × 7 = 21      × 2.7 = 56.7
#   FOO_2_TX_1  0+1+…+6 = 21    × 4.0 = 84.0
DOLLAR = {"FOO_1_CA_1": 30.0, "FOO_2_CA_1": 10.0, "FOO_1_TX_1": 56.7, "FOO_2_TX_1": 84.0}
TOTAL = sum(DOLLAR.values())  # 180.7


def test_level12_dollar_sales_hand_computed(tiny_parquet_store) -> None:
    w = compute_weights(tiny_parquet_store)
    l12 = w[w["Level_id"] == "Level12"]
    assert set(l12["key"]) == {"FOO_1|CA_1", "FOO_2|CA_1", "FOO_1|TX_1", "FOO_2|TX_1"}
    by_key = l12.set_index("key")["Dollar_Sales"]
    assert by_key.to_dict() == pytest.approx(
        {"FOO_1|CA_1": 30.0, "FOO_2|CA_1": 10.0, "FOO_1|TX_1": 56.7, "FOO_2|TX_1": 84.0}
    )
    # Item level (Level 10) sums the stores of each item.
    l10 = w[w["Level_id"] == "Level10"].set_index("key")["Dollar_Sales"]
    assert l10.to_dict() == pytest.approx({"FOO_1|X": 86.7, "FOO_2|X": 94.0})


def test_weights_sum_to_one_per_level(tiny_parquet_store) -> None:
    w = compute_weights(tiny_parquet_store)
    sums = w.groupby("Level_id", sort=False)["weight"].sum()
    assert np.allclose(sums.to_numpy(), 1.0, atol=1e-12)
    counts = w.groupby("Level_id", sort=False).size()
    assert [counts[level_id] for level_id, _ in LEVELS] == [
        1,
        2,
        2,
        1,
        1,
        2,
        2,
        2,
        2,
        2,
        4,
        4,
    ]


def test_hand_computed_weights(tiny_parquet_store) -> None:
    w = compute_weights(tiny_parquet_store).set_index("key")["weight"]
    assert w["FOO_1|CA_1"] == pytest.approx(round(30.0 / TOTAL, 12), abs=1e-12)
    assert w["FOO_2|TX_1"] == pytest.approx(round(84.0 / TOTAL, 12), abs=1e-12)
    assert w["Total|X"] == pytest.approx(1.0, abs=1e-12)
    # Store level: CA_1 = 40.0, TX_1 = 140.7
    assert w["CA_1|X"] + w["TX_1|X"] == pytest.approx(1.0, abs=1e-12)
    assert w["CA_1|X"] == pytest.approx(round(40.0 / TOTAL, 12), abs=1e-12)


def test_weights_follow_the_x12_over_stacked_total_formula(tiny_parquet_store) -> None:
    # weight = round(Dollar_Sales × 12 / Σ(all stacked rows), 12): every level
    # sums to the same total, so the stacked total is 12 × TOTAL.
    w = compute_weights(tiny_parquet_store)
    expected = (w["Dollar_Sales"] * 12 / w["Dollar_Sales"].sum()).round(12)
    np.testing.assert_array_equal(w["weight"].to_numpy(), expected.to_numpy())


def test_unpriced_demand_raises(tiny_parquet_store) -> None:
    prices_path = tiny_parquet_store.interim / "prices.parquet"
    prices = pd.read_parquet(prices_path)
    dropped = prices[~((prices["store_id"] == "TX_1") & (prices["item_id"] == "FOO_2"))]
    assert len(dropped) == len(prices) - 1
    dropped.to_parquet(prices_path, index=False)
    with pytest.raises(ValueError, match="no catalogue price"):
        compute_weights(tiny_parquet_store)


def test_load_weights_caches_to_parquet(tiny_parquet_store) -> None:
    cache = weights_path(tiny_parquet_store)
    assert not cache.exists()
    first = load_weights(tiny_parquet_store)
    assert cache.exists()
    pd.testing.assert_frame_equal(first, load_weights(tiny_parquet_store))
    pd.testing.assert_frame_equal(first, compute_weights(tiny_parquet_store))


def _official_layout(weights: pd.DataFrame) -> str:
    """Render computed weights in the committee's CSV layout (quoted level ids)."""
    rows = ['"Level_id","Agg_Level_1","Agg_Level_2","Dollar_Sales","weight"']
    for rec in weights.itertuples(index=False):
        rows.append(
            f'"{rec.Level_id}","{rec.Agg_Level_1}","{rec.Agg_Level_2}",'
            f"{rec.Dollar_Sales},{rec.weight:.12g}"
        )
    return "\n".join(rows) + "\n"


def test_compare_with_official_identical(tmp_path, tiny_parquet_store) -> None:
    computed = compute_weights(tiny_parquet_store)
    official = tmp_path / "weights_validation.csv"
    official.write_text(_official_layout(computed), encoding="utf-8")
    result = compare_with_official(computed, official)
    assert result.n_official == result.n_computed == len(computed)
    assert result.n_keys_missing_in_computed == result.n_keys_missing_in_official == 0
    assert result.n_weight_mismatches == 0
    assert result.max_abs_weight_diff < 1e-9


def test_compare_with_official_detects_a_tampered_row(tmp_path, tiny_parquet_store) -> None:
    computed = compute_weights(tiny_parquet_store)
    tampered = computed.copy()
    tampered.loc[0, "weight"] += 0.01
    official = tmp_path / "weights_validation.csv"
    official.write_text(_official_layout(tampered), encoding="utf-8")
    result = compare_with_official(computed, official)
    assert result.n_weight_mismatches == 1
    assert result.max_abs_weight_diff == pytest.approx(0.01, abs=1e-9)
