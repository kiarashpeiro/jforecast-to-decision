"""WRMSSE tests: trimmed scales, scorer structure, hand-computed level RMSSE."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jforecast.forecasting.hierarchy import LEVELS, group_keys
from jforecast.forecasting.wrmsse import HORIZON, WrmsseScorer, trimmed_scales, wrmsse

N_HIST = 40
H = HORIZON


def _tiny_hierarchy() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """4 series (2 items × 2 stores), deterministic patterns."""
    items = pd.DataFrame(
        {
            "unique_id": ["A_CA", "A_TX", "B_CA", "B_TX"],
            "item_id": ["A", "A", "B", "B"],
            "store_id": ["CA", "TX", "CA", "TX"],
            "state_id": ["CA", "TX", "CA", "TX"],
            "cat_id": ["C1", "C1", "C2", "C2"],
            "dept_id": ["D1", "D1", "D2", "D2"],
        }
    )
    hist = np.zeros((4, N_HIST), dtype=np.float32)
    hist[0] = np.concatenate([np.zeros(10), np.arange(1, 31)])  # ramp after day 10
    hist[1] = 2.0  # constant → unscored
    hist[2] = np.tile([0.0, 1.0], 20)  # alternating
    hist[3] = 1.0  # constant → unscored
    # Horizon: actuals continue the patterns; forecast = actual + 2 (constant bias).
    actual = np.zeros((4, H), dtype=np.float64)
    actual[0] = np.arange(31, 59)
    actual[1] = 2.0
    actual[2] = np.tile([0.0, 1.0], 14)
    actual[3] = 1.0
    return items, hist, actual, actual + 2.0


def _synthetic_weights(items: pd.DataFrame) -> pd.DataFrame:
    """Weights for every level of the tiny hierarchy; each level sums to 1."""
    specs = {
        "Level1": ["Total|X"],
        "Level2": ["CA|X", "TX|X"],
        "Level3": ["CA|X", "TX|X"],
        "Level4": ["C1|X", "C2|X"],
        "Level5": ["D1|X", "D2|X"],
        "Level6": ["CA|C1", "TX|C1", "CA|C2", "TX|C2"],
        "Level7": ["CA|D1", "TX|D1", "CA|D2", "TX|D2"],
        "Level8": ["CA|C1", "TX|C1", "CA|C2", "TX|C2"],
        "Level9": ["CA|D1", "TX|D1", "CA|D2", "TX|D2"],
        "Level10": ["A|X", "B|X"],
        "Level11": ["CA|A", "TX|A", "CA|B", "TX|B"],
        "Level12": ["A|CA", "A|TX", "B|CA", "B|TX"],
    }
    rows = [
        {"Level_id": level_id, "key": key, "weight": 1.0 / len(keys)}
        for level_id, keys in specs.items()
        for key in keys
    ]
    return pd.DataFrame(rows)


def _score(items, hist, actual, forecast):
    with pytest.warns(UserWarning, match="constant trimmed history"):
        return wrmsse(items, hist, actual, forecast, weights=_synthetic_weights(items))


class TestTrimmedScales:
    def test_hand_computed(self) -> None:
        out = trimmed_scales(
            np.array(
                [
                    [0.0, 0.0, 2.0, 4.0],  # trimmed [2, 4] → one diff of 2 → scale 2
                    [1.0, 3.0, 1.0, 3.0],  # diffs [2, −2, 2] → mean square 4 → scale 2
                    [1.0, 2.0, 3.0, 4.0],  # diffs all 1 → scale 1
                ]
            )
        )
        assert out[0] == pytest.approx(2.0)
        assert out[1] == pytest.approx(2.0)
        assert out[2] == pytest.approx(1.0)

    def test_leading_zeros_trimmed_not_ignored(self) -> None:
        # Without trimming, the leading zeros would add diffs of 0 and shrink the scale.
        with_trim = trimmed_scales(np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 3.0]]))[0]
        without = np.sqrt(np.mean(np.diff([0, 0, 0, 0, 1, 3]) ** 2))
        assert with_trim == pytest.approx(2.0)
        assert without < with_trim

    def test_unscorable_rows_are_nan(self) -> None:
        out = trimmed_scales(
            np.array(
                [
                    [3.0, 3.0, 3.0],  # constant after trimming
                    [0.0, 0.0, 5.0],  # a single non-zero day → nothing to difference
                    [0.0, 0.0, 0.0],  # never sold
                ]
            )
        )
        assert np.isnan(out).all()

    def test_only_leading_zeros_are_trimmed(self) -> None:
        # Matches the R reference: insample[start:length(insample)]. Trailing
        # zeros after the first sale are kept.
        out = trimmed_scales(np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0]]))
        assert out[0] == pytest.approx(np.sqrt(8.0))  # diffs (−4, 0) → mean square 8
        assert out[1] == pytest.approx(4.0)  # trimmed [4, 0] → one diff of −4


class TestScorer:
    def test_level_definitions_cover_all_12(self) -> None:
        assert len(LEVELS) == 12
        assert LEVELS[0] == ("Level1", ())
        assert LEVELS[-1] == ("Level12", ("item_id", "store_id"))

    def test_group_keys_match_official_layout(self) -> None:
        items, *_ = _tiny_hierarchy()
        assert group_keys(items, ()).tolist() == ["Total|X"] * 4
        assert group_keys(items, ("state_id",)).tolist() == ["CA|X", "TX|X", "CA|X", "TX|X"]
        assert group_keys(items, ("state_id", "item_id")).tolist() == [
            "CA|A",
            "TX|A",
            "CA|B",
            "TX|B",
        ]

    def test_total_is_mean_of_level_sums(self) -> None:
        items, hist, actual, fcst = _tiny_hierarchy()
        out = _score(items, hist, actual, fcst)
        assert out.score == pytest.approx(out.per_level["wrmsse"].mean(), rel=1e-12)
        assert out.per_level["n_series"].tolist() == [1, 2, 2, 2, 2, 4, 4, 4, 4, 2, 4, 4]
        # TX-only aggregates are A_TX + B_TX = constant 3 → unscored.
        assert out.per_level["n_scored"].tolist() == [1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2]

    def test_level1_hand_computed(self) -> None:
        items, hist, actual, fcst = _tiny_hierarchy()
        out = _score(items, hist, actual, fcst)
        # Independent recomputation of Level 1 (grand total).
        total_hist = hist.sum(axis=0).astype(np.float64)
        start = int(np.argmax(total_hist > 0))
        scale = np.sqrt(np.mean(np.diff(total_hist[start:]) ** 2))
        total_rmse = np.sqrt(np.mean((fcst.sum(axis=0) - actual.sum(axis=0)) ** 2))
        got = out.per_level_series.query("level_id == 'Level1'")["rmsse"].iloc[0]
        assert got == pytest.approx(total_rmse / scale, rel=1e-12)

    def test_bottom_level_matches_direct_computation(self) -> None:
        items, hist, actual, fcst = _tiny_hierarchy()
        out = _score(items, hist, actual, fcst)
        direct = np.sqrt(np.mean((fcst - actual) ** 2, axis=1)) / trimmed_scales(hist)
        got = out.per_level_series.query("level_id == 'Level12'")["rmsse"].to_numpy()
        np.testing.assert_allclose(got, direct, rtol=1e-12)

    def test_perfect_forecast_gives_zero(self) -> None:
        items, hist, actual, _ = _tiny_hierarchy()
        assert _score(items, hist, actual, actual.copy()).score == pytest.approx(0.0)

    def test_mismatched_key_raises(self) -> None:
        items, hist, actual, fcst = _tiny_hierarchy()
        bad = _synthetic_weights(items)
        bad.loc[bad["Level_id"] == "Level2", "key"] = "BOGUS|X"
        with pytest.raises(ValueError, match="without matching series"):
            WrmsseScorer(items, hist, bad)

    def test_scorer_is_reusable_and_stateless(self) -> None:
        items, hist, actual, fcst = _tiny_hierarchy()
        scorer = WrmsseScorer(items, hist, _synthetic_weights(items))
        with pytest.warns(UserWarning):
            first = scorer.score(actual, fcst)
            second = scorer.score(actual, fcst)
            perfect = scorer.score(actual, actual.copy())
        assert first.score == pytest.approx(second.score, rel=1e-15)
        assert perfect.score == pytest.approx(0.0)

    def test_wrong_horizon_raises(self) -> None:
        items, hist, actual, _ = _tiny_hierarchy()
        scorer = WrmsseScorer(items, hist, _synthetic_weights(items))
        with pytest.raises(ValueError, match="aligned"):
            scorer.score(actual[:, :7], actual[:, :7])

    def test_weights_are_passed_through(self) -> None:
        items, hist, actual, fcst = _tiny_hierarchy()
        out = _score(items, hist, actual, fcst)
        for level_id, _ in LEVELS:
            got = out.per_level_series.loc[out.per_level_series["level_id"] == level_id, "weight"]
            assert got.sum() == pytest.approx(1.0)
