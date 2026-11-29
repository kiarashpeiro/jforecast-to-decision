"""Metric tests with hand-computed values (WAPE, RMSSE scale)."""

from __future__ import annotations

import numpy as np
import pytest

from jforecast.forecasting.metrics import rmsse, rmsse_scale, wape


def test_wape_basic() -> None:
    # Σ|y−ŷ| = |2−1|+|4−4|+|6−9| = 4; Σy = 12 → 1/3
    assert wape(np.array([2.0, 4.0, 6.0]), np.array([1.0, 4.0, 9.0])) == pytest.approx(1 / 3)


def test_wape_all_zero_actual_is_nan() -> None:
    assert np.isnan(wape(np.zeros(3), np.ones(3)))


def test_wape_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        wape(np.ones(3), np.ones(4))


def test_rmsse_scale_basic_and_constant() -> None:
    # diffs [1,1,1,1] → mean sq = 1 → scale 1; constant history → NaN
    out = rmsse_scale(np.array([[1.0, 2.0, 3.0, 4.0, 5.0], [3.0, 3.0, 3.0, 3.0, 3.0]]))
    assert out[0] == pytest.approx(1.0)
    assert np.isnan(out[1])


def test_rmsse_scale_trims_leading_zeros() -> None:
    # Official R trims at first non-zero: [0,0,2,4] → [2,4] → diff 2 → scale 2.
    out = rmsse_scale(np.array([[0.0, 0.0, 2.0, 4.0]]))
    assert out[0] == pytest.approx(2.0)


def test_rmsse_values() -> None:
    actual = np.array([[1.0, 2.0, 3.0]])
    predicted = np.array([[1.0, 2.0, 5.0]])
    scale = rmsse_scale(np.array([[1.0, 2.0, 3.0]]))
    # rmse = sqrt(4/3)
    assert rmsse(actual, predicted, scale)[0] == pytest.approx(np.sqrt(4 / 3))
