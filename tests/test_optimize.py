"""In-sample policy optimiser: grid layout and hand-reasoned optima.

Every case below has an optimum that can be *reasoned* before simulating:

- With no ordering cost and no safety stock to scale, the best batch is the
  one that minimises holding while avoiding stockouts — for a constant demand
  of 2 units/day and lead time 2 that is the batch whose cycle leaves the
  smallest average stock without a stockout.
- With no stockout cost the cheapest policy holds as little as possible.
- With a stockout cost that dwarfs holding, the largest safety stock wins —
  and the result must say so (``at_upper_bound``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jforecast.policies.optimize import (
    ANALYTICAL_INDEX,
    BATCH_MULTIPLIERS,
    CANDIDATE_SAFETY,
    N_BATCH,
    N_CANDIDATES,
    N_SAFETY,
    SAFETY_MULTIPLIERS,
    PolicyInputs,
    candidate_grid,
    optimize_policies,
    to_policy_specs,
)
from jforecast.policies.policies import QR, SS, CostParams

DET_L1 = CostParams(1.0, 1.0, 0.0, lead_time_days=1, lead_time_stochastic=False)
DET_L2 = CostParams(1.0, 1.0, 0.0, lead_time_days=2, lead_time_stochastic=False)
DET_L3 = CostParams(1.0, 1.0, 0.0, lead_time_days=3, lead_time_stochastic=False)
STOCH_L3 = CostParams(1.0, 1.0, 0.0, lead_time_days=3, lead_time_stochastic=True)


def _inputs(**overrides) -> PolicyInputs:
    """One QR series, constant demand of 2/day, trigger 4, batch 20."""
    n = overrides.pop("n", 1)
    base = dict(
        series_ids=[f"s{i}" for i in range(n)],
        kind=np.array([QR] * n, dtype=object),
        base=np.full(n, 4.0),
        safety=np.zeros(n),
        trigger0=np.full(n, 4.0),
        batch0=np.full(n, 20.0),
        scenario=np.full((n, 365), 2.0),
        holding_cost=np.full(n, 0.08),
        stockout_cost=np.full(n, 1.0),
        ordering_cost=np.zeros(n),
        lead_model=DET_L2,
    )
    base.update(overrides)
    return PolicyInputs(**base)


def test_candidate_grid_layout() -> None:
    inputs = _inputs(
        n=2,
        kind=np.array([QR, SS], dtype=object),
        base=np.array([4.0, 6.0]),
        safety=np.array([0.0, 2.0]),
        trigger0=np.array([4.0, 9.0]),
        batch0=np.array([20.0, 5.0]),
    )
    trigger, batch = candidate_grid(inputs)
    assert trigger.shape == (2, N_CANDIDATES) == batch.shape
    assert (
        N_CANDIDATES == N_SAFETY * N_BATCH == len(SAFETY_MULTIPLIERS) * (1 + len(BATCH_MULTIPLIERS))
    )
    # batch-major: candidate j carries safety multiplier CANDIDATE_SAFETY[j]
    assert CANDIDATE_SAFETY[ANALYTICAL_INDEX] == 1.0
    np.testing.assert_array_equal(CANDIDATE_SAFETY, np.repeat(SAFETY_MULTIPLIERS, N_BATCH))
    # the analytical column is the analytical policy itself
    np.testing.assert_allclose(trigger[:, ANALYTICAL_INDEX], [4.0, 9.0])
    np.testing.assert_allclose(batch[:, ANALYTICAL_INDEX], [20.0, 5.0])
    # one-unit corner first, then the scaled batches (never below one unit)
    np.testing.assert_allclose(batch[0, :N_BATCH], [1.0, 10.0, 20.0, 40.0, 80.0])
    np.testing.assert_allclose(batch[1, :N_BATCH], [1.0, 2.5, 5.0, 10.0, 20.0])
    # triggers: base + m × safety per block of N_BATCH columns, except the
    # forced analytical column (6 + 2 = 8, but the analytical trigger is 9)
    np.testing.assert_allclose(
        trigger[1, ::N_BATCH], [6.0, 7.0, 7.5, 9.0, 8.5, 9.0, 10.0, 12.0, 14.0]
    )
    np.testing.assert_allclose(trigger[1, 1::N_BATCH], trigger[1, ::N_BATCH])
    np.testing.assert_allclose(trigger[0], np.full(N_CANDIDATES, 4.0))  # no safety stock
    # batches repeat identically across the safety blocks
    np.testing.assert_array_equal(batch[:, :N_BATCH], batch[:, N_BATCH : 2 * N_BATCH])


def test_no_ordering_cost_picks_the_batch_with_least_stock_and_no_stockout() -> None:
    """Constant 2/day, lead time 2: a batch of 10 cycles 10, 8, …, 2 (mean 6);
    the analytical batch of 20 cycles 20, 18, …, 2 (mean 11)."""
    out = optimize_policies(_inputs())
    row = out.iloc[0]
    assert row["switched"] and row["batch"] == pytest.approx(10.0)
    assert row["batch_multiplier"] == pytest.approx(0.5)
    assert row["trigger"] == pytest.approx(4.0)
    assert row["cost_day_optimized"] == pytest.approx(0.08 * 6.0)
    assert row["cost_day_analytical"] == pytest.approx(0.08 * 11.0, rel=0.01)
    assert row["fill_rate_optimized"] == pytest.approx(1.0)
    assert row["fill_rate_analytical"] == pytest.approx(1.0)
    # the safety multiplier is undefined when there is no safety stock to scale
    assert np.isnan(row["safety_multiplier"])
    assert not row["at_upper_bound"]


def test_zero_stockout_cost_holds_as_little_as_possible() -> None:
    out = optimize_policies(_inputs(stockout_cost=np.zeros(1)))
    row = out.iloc[0]
    assert np.isnan(row["safety_multiplier"]) and row["batch"] == pytest.approx(1.0)
    assert row["trigger"] == pytest.approx(4.0)  # the base: nothing to scale
    assert row["cost_day_optimized"] < 1e-9
    assert row["in_sample_improvement"] == pytest.approx(1.0, abs=1e-6)


def test_huge_stockout_cost_drives_to_the_top_of_the_grid_and_says_so() -> None:
    """(s, S) with ``S = s + 100``, constant 7.5 units/day, a fixed lead time
    of 3 days, a shortage cost of a million against a micro-unit holding
    cost. After an order the position is exactly ``S`` and falls for 14 days
    to ``s + 2.5``; that day's demand leaves ``5 − s`` units short, the two
    days before the order lands lose 7.5 each, and the cycle restarts — a
    14-day cycle whatever ``s`` is. Shortage per cycle is therefore
    ``20 − s``: strictly decreasing in the trigger, with no cycle-count
    side effect. The largest trigger of the grid wins, and the flag must say
    that the grid bound, not the economics, set it."""
    row = optimize_policies(
        _inputs(
            kind=np.array([SS], dtype=object),
            scenario=np.full((1, 365), 7.5),
            base=np.zeros(1),
            safety=np.ones(1),
            trigger0=np.ones(1),
            batch0=np.full(1, 100.0),
            stockout_cost=np.full(1, 1e6),
            holding_cost=np.full(1, 1e-6),
            lead_model=DET_L3,
        )
    ).iloc[0]
    assert row["safety_multiplier"] == pytest.approx(SAFETY_MULTIPLIERS[-1])
    assert row["at_upper_bound"]
    assert row["cost_day_optimized"] < row["cost_day_analytical"]
    assert row["order_up_to"] == pytest.approx(row["trigger"] + row["batch"])


def test_one_day_lead_time_leaves_nothing_for_safety_stock_to_do() -> None:
    """With a lead time of exactly one day an order placed at the end of day
    ``t`` is on the shelf before day ``t + 1``: a zero trigger and a batch of
    one day's demand already sell everything, so holding nothing extra is
    optimal and the top of the grid is not touched."""
    row = optimize_policies(
        _inputs(
            scenario=np.full((1, 365), 10.0),
            base=np.zeros(1),
            safety=np.ones(1),
            trigger0=np.ones(1),
            batch0=np.full(1, 10.0),
            stockout_cost=np.full(1, 1000.0),
            holding_cost=np.full(1, 0.08),
            lead_model=DET_L1,
        )
    ).iloc[0]
    assert row["trigger"] == pytest.approx(0.0) and row["batch"] == pytest.approx(10.0)
    assert row["cost_day_optimized"] == pytest.approx(0.0)
    assert not row["at_upper_bound"]


def test_min_improvement_gate() -> None:
    out = optimize_policies(_inputs(), min_improvement=0.99)
    row = out.iloc[0]
    assert not row["switched"]
    assert row["batch"] == pytest.approx(20.0)
    assert row["cost_day_optimized"] == pytest.approx(row["cost_day_analytical"])
    assert row["in_sample_improvement"] == 0.0
    # a margin of zero still never switches on an exact tie
    flat = optimize_policies(
        _inputs(scenario=np.zeros((1, 365)), holding_cost=np.zeros(1)), min_improvement=0.0
    )
    assert not flat.iloc[0]["switched"]


def test_flat_zero_scenario_picks_the_empty_shelf() -> None:
    """With no demand at all the cheapest policy is the one holding nothing:
    cost is pure holding of the initial stock, 5 units against 24."""
    row = optimize_policies(_inputs(scenario=np.zeros((1, 365)))).iloc[0]
    assert row["cost_day_analytical"] == pytest.approx(0.08 * 24.0)
    assert row["batch"] == pytest.approx(1.0) and row["trigger"] == pytest.approx(4.0)
    assert row["cost_day_optimized"] == pytest.approx(0.08 * 5.0)
    assert row["in_sample_improvement"] == pytest.approx(1.0 - 5.0 / 24.0)


def test_results_do_not_depend_on_the_other_series_in_the_batch() -> None:
    rng = np.random.default_rng(3)
    scenario = rng.poisson(3.0, (3, 365)).astype(float)
    shared = dict(
        base=np.full(3, 9.0),
        safety=np.full(3, 3.0),
        trigger0=np.full(3, 12.0),
        batch0=np.full(3, 4.0),
        scenario=scenario,
        holding_cost=np.full(3, 0.02),
        stockout_cost=np.full(3, 3.0),
        ordering_cost=np.full(3, 0.5),
        lead_model=STOCH_L3,
    )
    together = optimize_policies(
        _inputs(n=3, series_ids=["a", "b", "c"], **shared), seed=5
    ).reset_index(drop=True)
    alone = pd.concat(
        [
            optimize_policies(
                _inputs(
                    n=1,
                    series_ids=[s],
                    **{k: v[i : i + 1] for k, v in shared.items() if k != "lead_model"},
                    lead_model=STOCH_L3,
                ),
                seed=5,
            )
            for i, s in enumerate("abc")
        ],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(together, alone)


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="min_improvement"):
        optimize_policies(_inputs(), min_improvement=1.0)
    with pytest.raises(ValueError, match="series × days"):
        optimize_policies(_inputs(scenario=np.zeros((2, 365))))
    with pytest.raises(ValueError, match="batch > 0"):
        optimize_policies(_inputs(batch0=np.zeros(1)))
    with pytest.raises(ValueError, match="batch > 0"):
        optimize_policies(_inputs(safety=np.full(1, -1.0)))


def test_to_policy_specs_round_trip() -> None:
    out = optimize_policies(
        _inputs(n=2, kind=np.array([QR, SS], dtype=object), trigger0=np.array([4.0, 4.0]))
    )
    for column in ("analytical", "optimized"):
        specs = to_policy_specs(out, column)
        assert set(specs) == {"s0", "s1"}
        assert specs["s0"].kind == QR and specs["s0"].batch > 0
        assert specs["s1"].kind == SS and specs["s1"].order_up_to >= specs["s1"].trigger
    with pytest.raises(ValueError, match="column must be"):
        to_policy_specs(out, "heuristic")
    broken = out.astype({"policy": object})
    broken.loc[0, "policy"] = "(R, S)"
    with pytest.raises(ValueError, match="unknown policy class"):
        to_policy_specs(broken)
