"""WRMSSE tests: structural checks, hand-computed level RMSSE, official weights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jforecast.forecasting.wrmsse import LEVELS, load_weights, wrmsse

N_HIST = 40
H = 28


def _tiny_hierarchy() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """4 series (2 items × 2 stores), deterministic patterns."""
    items = pd.DataFrame({
        "unique_id": ["A_CA", "A_TX", "B_CA", "B_TX"],
        "item_id": ["A", "A", "B", "B"],
        "store_id": ["CA", "TX", "CA", "TX"],
        "state_id": ["CA", "TX", "CA", "TX"],
        "cat_id": ["C1", "C1", "C2", "C2"],
        "dept_id": ["D1", "D1", "D2", "D2"],
    })
    hist = np.zeros((4, N_HIST), dtype=np.float32)
    hist[0] = np.concatenate([np.zeros(10), np.arange(1, 31)])  # ramp after day 10
    hist[1] = 2.0
    hist[2] = np.tile([0.0, 1.0], 20)                            # alternating
    hist[3] = 1.0
    # Horizon: actual continues the patterns; forecast = actual + 2 (constant bias).
    actual = np.zeros((4, H), dtype=np.float32)
    actual[0] = np.arange(31, 59)
    actual[1] = 2.0
    actual[2] = np.tile([0.0, 1.0], 14)
    actual[3] = 1.0
    fcst = actual + 2.0
    return items, hist, actual, fcst


def _synthetic_weights(items: pd.DataFrame) -> pd.DataFrame:
    """All 12 levels for the tiny hierarchy; every level's weights sum to 1."""
    specs = {
        "Level1": (1, ["Total|X"]),
        "Level2": (1, ["CA|X", "TX|X"]),
        "Level3": (1, ["CA|X", "TX|X"]),
        "Level4": (1, ["C1|X", "C2|X"]),
        "Level5": (1, ["D1|X", "D2|X"]),
        "Level6": (2, ["CA|C1", "TX|C1", "CA|C2", "TX|C2"]),
        "Level7": (2, ["CA|D1", "TX|D1", "CA|D2", "TX|D2"]),
        "Level8": (2, ["CA|C1", "TX|C1", "CA|C2", "TX|C2"]),
        "Level9": (2, ["CA|D1", "TX|D1", "CA|D2", "TX|D2"]),
        "Level10": (3, ["A|X", "B|X"]),
        "Level11": (3, ["CA|A", "TX|A", "CA|B", "TX|B"]),
        "Level12": (4, ["A|CA", "A|TX", "B|CA", "B|TX"]),
    }
    rows = []
    for level_id, (weight_per, keys) in specs.items():
        for k in keys:
            rows.append({"Level_id": level_id, "key": k, "weight": weight_per})
    return pd.DataFrame(rows)


def test_level_definitions_cover_all_12() -> None:
    assert len(LEVELS) == 12
    assert LEVELS[0] == ("Level1", ())
    assert LEVELS[-1] == ("Level12", ("item_id", "store_id"))


def test_wrmsse_total_matches_weighted_level_sums() -> None:
    items, hist, actual, fcst = _tiny_hierarchy()
    with pytest.warns(UserWarning, match="constant history"):
        out = wrmsse(items, hist, actual, fcst, weights=_synthetic_weights(items))
    assert out.score == pytest.approx(out.per_level["wrmsse"].mean(), rel=1e-12)
    # Matched counts; TX-only aggregates (A_TX / B_TX constant) are unscored.
    assert out.per_level["n_series"].tolist() == [1, 2, 2, 2, 2, 4, 4, 4, 4, 2, 4, 4]
    assert out.per_level["n_scored"].tolist() == [1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2]


def test_wrmsse_level1_hand_computed() -> None:
    items, hist, actual, fcst = _tiny_hierarchy()
    with pytest.warns(UserWarning, match="constant history"):
        out = wrmsse(items, hist, actual, fcst, weights=_synthetic_weights(items))
    # Independent recomputation of Level1 (total): trim at first nonzero,
    # scale = sqrt(mean(diff²)), rmsse = rmse(horizon) / scale.
    total_hist = hist.sum(axis=0)
    start = int(np.argmax(total_hist > 0))
    scale = np.sqrt(np.mean(np.diff(total_hist[start:].astype(np.float64)) ** 2))
    total_rmse = np.sqrt(np.mean((fcst.sum(axis=0) - actual.sum(axis=0)) ** 2))
    expected = total_rmse / scale
    got = out.per_level_series.query("level_id == 'Level1'")["rmsse"].iloc[0]
    assert got == pytest.approx(expected, rel=1e-12)


def test_wrmsse_perfect_forecast_gives_zero() -> None:
    items, hist, actual, _ = _tiny_hierarchy()
    with pytest.warns(UserWarning, match="constant history"):
        out = wrmsse(items, hist, actual, actual.copy(), weights=_synthetic_weights(items))
    assert out.score == pytest.approx(0.0)


def test_wrmsse_mismatched_key_raises() -> None:
    items, hist, actual, fcst = _tiny_hierarchy()
    bad = _synthetic_weights(items)
    bad.loc[bad["Level_id"] == "Level2", "key"] = "BOGUS|X"
    with pytest.raises(ValueError, match="without matching series"):
        wrmsse(items, hist, actual, fcst, weights=bad)


def test_official_weights_file() -> None:
    """The committed official weights file must have the exact official structure."""
    w = load_weights()
    assert len(w) == 42_840
    order = [level_id for level_id, _ in LEVELS]
    sums = w.groupby("Level_id")["weight"].sum().reindex(order)
    assert np.allclose(sums.to_numpy(), 1.0, atol=1e-9)
    counts = w.groupby("Level_id")["weight"].size().reindex(order)
    assert counts.tolist() == [1, 3, 10, 3, 7, 9, 21, 30, 70, 3049, 9147, 30490]
