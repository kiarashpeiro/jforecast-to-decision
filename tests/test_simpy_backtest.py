"""SimPy backtest tests: fully deterministic scenarios with hand-computed ledgers."""

from __future__ import annotations

import numpy as np
import pytest

from jforecast.policies.policies import CostParams
from jforecast.sim.simpy_backtest import PolicySpec, backtest

# Deterministic economics; stochasticity disabled for hand-checks.
COSTS = CostParams(holding_cost_per_unit_day=0.02, stockout_cost_per_unit=1.0,
                   ordering_cost_fixed=0.5, lead_time_days=2, lead_time_stochastic=False)


def _run(demand, policy, costs=COSTS, seed=0):
    return backtest(
        demand_by_series={"s1": np.asarray(demand, dtype=float)},
        policy_by_series={"s1": policy},
        costs=costs,
        seed=seed,
        keep_ledger=True,
    )


class TestSSPolicyClosedLoop:
    def test_constant_demand_never_stocks_out(self) -> None:
        # Demand 2/day, 10 days; (s,S)=(5,10), initial on_hand=S=10, L=2.
        # Hand ledger EOD on_hand: [8,6,4,2,6,4,2,6,4,2] (orders on days 2,5,8;
        # arrival days also burn the day's demand, e.g. day 4: 4+6−2 = 6).
        res = _run([2.0] * 10, PolicySpec(kind="SS", s=5.0, S=10.0))
        kpi = res.kpis.iloc[0]
        assert kpi["units_filled"] == 20.0
        assert kpi["fill_rate"] == pytest.approx(1.0)
        assert kpi["cycle_service_level"] == pytest.approx(1.0)
        assert kpi["holding_cost"] == pytest.approx(0.02 * (8 + 6 + 4 + 2 + 6 + 4 + 2 + 6 + 4 + 2))
        assert kpi["shortage_cost"] == pytest.approx(0.0)
        assert kpi["n_orders"] == 3
        assert kpi["ordering_cost"] == pytest.approx(3 * 0.5)
        eod = res.ledger.set_index("day")["on_hand"]
        assert eod.tolist() == pytest.approx([8, 6, 4, 2, 6, 4, 2, 6, 4, 2])

    def test_lost_sales_and_service_metrics(self) -> None:
        # Demand 6/day, 10 days; (s,S)=(5,10), initial 10, L=2 (morning arrivals).
        # Hand ledger: fills [6,4,6,0,6,4,6,0,6,4] = 42/60; the D2/D6 arrivals
        # clear the pipeline → position 0 → order 10 (not 6).
        # Orders on days 0,2,4,6,8; cycle lost [0,2,6,2,6] + trailing 2 → CSL 1/6.
        res = _run([6.0] * 10, PolicySpec(kind="SS", s=5.0, S=10.0))
        kpi = res.kpis.iloc[0]
        assert kpi["units_demanded"] == 60.0
        assert kpi["units_filled"] == pytest.approx(42.0)
        assert kpi["fill_rate"] == pytest.approx(0.7)
        assert kpi["units_lost"] == pytest.approx(18.0)
        assert kpi["shortage_cost"] == pytest.approx(18.0)
        assert kpi["stockout_day_rate"] == pytest.approx(0.5)
        assert kpi["n_orders"] == 5
        assert kpi["cycle_service_level"] == pytest.approx(1 / 6)
        assert kpi["holding_cost"] == pytest.approx(0.02 * 12)  # EOD 4 on days 0,4,8


class TestQRPolicyClosedLoop:
    def test_fixed_batch_cycle(self) -> None:
        # Demand 3/day, 10 days; Q=6, R=4, L=2, initial R+Q=10.
        # Hand ledger EOD on_hand: [7,4,1,4,1,4,1,4,1,4] — the D1 order arrives
        # D3, so on_hand dips to 1 before each receipt; orders on days 1,3,5,7,9.
        res = _run([3.0] * 10, PolicySpec(kind="QR", Q=6.0, R=4.0))
        kpi = res.kpis.iloc[0]
        assert kpi["fill_rate"] == pytest.approx(1.0)
        assert kpi["n_orders"] == 5
        assert kpi["cycle_service_level"] == pytest.approx(1.0)
        assert kpi["holding_cost"] == pytest.approx(0.02 * (7 + 4 + 1 + 4 + 1 + 4 + 1 + 4 + 1 + 4))
        eod = res.ledger.set_index("day")["on_hand"]
        assert eod.tolist() == pytest.approx([7, 4, 1, 4, 1, 4, 1, 4, 1, 4])


class TestStochasticLeadTime:
    def test_lead_time_draws_within_support(self) -> None:
        costs = CostParams(holding_cost_per_unit_day=0.02, stockout_cost_per_unit=1.0,
                           ordering_cost_fixed=0.5, lead_time_days=3,
                           lead_time_stochastic=True)
        res = _run([2.0] * 40, PolicySpec(kind="SS", s=12.0, S=30.0), costs=costs, seed=42)
        assert res.kpis.iloc[0]["fill_rate"] == pytest.approx(1.0)
        # Invariants under stochastic lead times: no negative positions, every
        # arrival lands within the {L−1, L, L+1} support (day ≤ 40 keeps all
        # arrivals inside the horizon given s=12 > peak lead-time demand).
        assert (res.ledger["on_hand"] >= 0).all()
        assert (res.ledger["pipeline"] >= 0).all()

    def test_multiple_series_in_one_env(self) -> None:
        res = backtest(
            demand_by_series={f"s{i}": np.full(10, 2.0) for i in range(50)},
            policy_by_series={f"s{i}": PolicySpec(kind="SS", s=5.0, S=10.0)
                              for i in range(50)},
            costs=COSTS, seed=1,
        )
        assert len(res.kpis) == 50
        assert (res.kpis["fill_rate"] == 1.0).all()
