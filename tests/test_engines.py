"""Engine tests: hand-computed ledgers, invariants, and engine equivalence.

Every hand trace below was worked out on paper from the event order in
``jforecast.sim.model`` (morning arrival → demand → end-of-day review), with
deterministic lead times, and is asserted against *both* engines.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jforecast.policies.policies import CostParams
from jforecast.sim.model import LeadTimeSource, PolicySpec, pooled_cycle_service_level
from jforecast.sim.simpy_backtest import simulate_simpy
from jforecast.sim.vectorized import Lanes, simulate_vectorized

ENGINES = [simulate_vectorized, simulate_simpy]
ENGINE_IDS = ["vectorized", "simpy"]

COSTS = CostParams(
    holding_cost_per_unit_day=0.02,
    stockout_cost_per_unit=1.0,
    ordering_cost_fixed=0.5,
    lead_time_days=2,
    lead_time_stochastic=False,
)
STOCHASTIC = CostParams(
    holding_cost_per_unit_day=0.02,
    stockout_cost_per_unit=1.0,
    ordering_cost_fixed=0.5,
    lead_time_days=2,
    lead_time_stochastic=True,
)


def _run(engine, demand, specs, lead_model=COSTS, measure_from=0, uniforms=None):
    demand = np.asarray(demand, dtype=float)
    if demand.ndim == 1:
        demand = demand[None, :]
    lanes = Lanes.from_specs(list(range(len(specs))), specs, [lead_model] * len(specs))
    n_days = demand.shape[1]
    leads = LeadTimeSource(
        [f"s{i}" for i in range(demand.shape[0])],
        seed=0,
        n_days=n_days,
        uniforms=uniforms,
    )
    return engine(demand, lanes, lead_model, leads, measure_from=measure_from, keep_ledger=True)


def _single_lane(result) -> tuple[pd.Series, pd.DataFrame]:
    return result.kpis.iloc[0], result.ledger


@pytest.mark.parametrize(("engine", "name"), list(zip(ENGINES, ENGINE_IDS, strict=True)))
class TestHandComputedLedgers:
    def test_ss_constant_demand(self, engine, name) -> None:
        # Demand 2/day, (s,S) = (5, 10), L = 2, start at S = 10.
        # Reviews: day 2 position 4 ≤ 5 → order 6 (arrives day 4); days 5, 8 likewise.
        kpi, ledger = _single_lane(_run(engine, [2.0] * 10, [PolicySpec("SS", 5.0, 0.0, 10.0)]))
        assert ledger["on_hand"].tolist() == pytest.approx([8, 6, 4, 2, 6, 4, 2, 6, 4, 2])
        assert ledger["order"].tolist() == pytest.approx([0, 0, 6, 0, 0, 6, 0, 0, 6, 0])
        assert ledger["arrived"].tolist() == pytest.approx([0, 0, 0, 0, 6, 0, 0, 6, 0, 0])
        assert kpi["units_filled"] == 20.0 and kpi["fill_rate"] == pytest.approx(1.0)
        assert kpi["holding_cost"] == pytest.approx(0.02 * 44)  # Σ end-of-day stock = 44
        assert kpi["n_orders"] == 3 and kpi["ordering_cost"] == pytest.approx(1.5)
        assert kpi["shortage_cost"] == 0.0
        assert kpi["cycle_service_level"] == pytest.approx(1.0)
        assert kpi["terminal_on_hand"] == 2.0
        assert kpi["terminal_pipeline"] == 6.0  # the day-8 order is still in transit

    def test_ss_lost_sales_and_cycles(self, engine, name) -> None:
        # Demand 6/day, (s,S) = (5, 10), L = 2.
        kpi, ledger = _single_lane(_run(engine, [6.0] * 10, [PolicySpec("SS", 5.0, 0.0, 10.0)]))
        assert ledger["filled"].tolist() == pytest.approx([6, 4, 6, 0, 6, 4, 6, 0, 6, 4])
        assert ledger["lost"].tolist() == pytest.approx([0, 2, 0, 6, 0, 2, 0, 6, 0, 2])
        assert kpi["units_demanded"] == 60.0
        assert kpi["units_filled"] == pytest.approx(42.0)
        assert kpi["fill_rate"] == pytest.approx(0.7)
        assert kpi["shortage_cost"] == pytest.approx(18.0)
        assert kpi["stockout_day_rate"] == pytest.approx(0.5)
        assert kpi["holding_cost"] == pytest.approx(0.02 * 12)  # end-of-day 4 on days 0, 4, 8
        # Orders on days 0, 2, 4, 6, 8 close five cycles; all but the first
        # contain a stockout. The trailing partial cycle (day 9) is not counted.
        assert kpi["n_orders"] == 5 and kpi["n_cycles"] == 5
        assert kpi["n_stockout_cycles"] == 4
        assert kpi["cycle_service_level"] == pytest.approx(0.2)

    def test_qr_fixed_batch(self, engine, name) -> None:
        # Demand 3/day, Q = 6, R = 4, L = 2, start at R + Q = 10.
        kpi, ledger = _single_lane(_run(engine, [3.0] * 10, [PolicySpec("QR", 4.0, 6.0)]))
        assert ledger["on_hand"].tolist() == pytest.approx([7, 4, 1, 4, 1, 4, 1, 4, 1, 4])
        assert ledger["order"].tolist() == pytest.approx([0, 6, 0, 6, 0, 6, 0, 6, 0, 6])
        assert kpi["fill_rate"] == pytest.approx(1.0)
        assert kpi["holding_cost"] == pytest.approx(0.02 * 31)
        assert kpi["n_orders"] == 5
        assert kpi["terminal_pipeline"] == 6.0  # the day-9 order arrives on day 11

    def test_measured_window_excludes_warm_up(self, engine, name) -> None:
        # Same QR lane; only days 5–9 are measured.
        kpi, _ = _single_lane(
            _run(engine, [3.0] * 10, [PolicySpec("QR", 4.0, 6.0)], measure_from=5)
        )
        assert kpi["days"] == 5
        assert kpi["holding_cost"] == pytest.approx(0.02 * (4 + 1 + 4 + 1 + 4))
        assert kpi["n_orders"] == 3 and kpi["n_cycles"] == 3
        assert kpi["units_demanded"] == 15.0

    def test_lane_that_never_orders(self, engine, name) -> None:
        kpi, _ = _single_lane(_run(engine, [0.0] * 10, [PolicySpec("SS", 5.0, 0.0, 10.0)]))
        assert kpi["n_cycles"] == 0 and np.isnan(kpi["cycle_service_level"])
        assert np.isnan(kpi["fill_rate"]) and kpi["total_cost"] == pytest.approx(0.02 * 100)
        assert kpi["terminal_on_hand"] == 10.0

    def test_later_order_overtakes_earlier_one(self, engine, name) -> None:
        # Demand 4/day, (s,S) = (6, 10), L ∈ {1, 2, 3}. Forced leads: day 0 → 3
        # days, day 1 → 1 day. The day-1 order lands on day 2, before the
        # day-0 order (day 3).
        uniforms = np.full((1, 6), 0.5)
        uniforms[0, 0], uniforms[0, 1] = 0.9, 0.1
        _, ledger = _single_lane(
            _run(
                engine,
                [4.0] * 6,
                [PolicySpec("SS", 6.0, 0.0, 10.0)],
                lead_model=STOCHASTIC,
                uniforms=uniforms,
            )
        )
        assert ledger["lead"].tolist()[:3] == [3, 1, 2]
        assert ledger["arrived"].tolist() == pytest.approx([0, 0, 4, 4, 4, 4])
        assert ledger["on_hand"].tolist() == pytest.approx([6, 2, 2, 2, 2, 2])
        assert ledger["pipeline"].iloc[-1] == pytest.approx(8.0)


@pytest.mark.parametrize(("engine", "name"), list(zip(ENGINES, ENGINE_IDS, strict=True)))
class TestInvariants:
    def test_conservation_and_non_negativity(self, engine, name) -> None:
        rng = np.random.default_rng(11)
        n, horizon = 400, 160
        demand = rng.poisson(rng.uniform(0.2, 6.0, size=(n, 1)), size=(n, horizon)).astype(float)
        specs, costs = [], []
        for i in range(n):
            if i % 2:
                s = float(rng.integers(0, 8))
                specs.append(PolicySpec("SS", s, 0.0, s + float(rng.integers(1, 12))))
            else:
                specs.append(
                    PolicySpec("QR", float(rng.integers(0, 10)), float(rng.integers(1, 12)))
                )
            costs.append(
                CostParams(
                    holding_cost_per_unit_day=0.01 * (1 + i % 5),
                    stockout_cost_per_unit=0.5 + 0.1 * (i % 7),
                    ordering_cost_fixed=0.25 * (i % 3),
                    lead_time_days=2,
                    lead_time_stochastic=True,
                )
            )
        lead_model = costs[0]  # one lead-time model per run
        lanes = Lanes.from_specs(
            list(range(n)), specs, costs, initial_on_hand=rng.uniform(0, 12, size=n)
        )
        leads = LeadTimeSource([f"s{i}" for i in range(n)], seed=5, n_days=horizon)
        result = engine(demand, lanes, lead_model, leads, measure_from=20, keep_ledger=True)

        # Sort by (lane, day) — the two engines emit rows in different orders.
        ledger = result.ledger.sort_values(["lane", "day"], kind="stable").reset_index(drop=True)
        by_lane = ledger.groupby("lane", sort=False)

        def cum(col: str) -> np.ndarray:
            return by_lane[col].cumsum().to_numpy()

        start = lanes.initial_on_hand[ledger["lane"].to_numpy()]
        # on_hand  = initial + arrivals − units filled
        np.testing.assert_allclose(
            ledger["on_hand"], start + cum("arrived") - cum("filled"), rtol=0, atol=1e-9
        )
        # pipeline = orders placed − arrivals
        np.testing.assert_allclose(
            ledger["pipeline"], cum("order") - cum("arrived"), rtol=0, atol=1e-9
        )
        # stock never goes negative and demand is either filled or lost
        assert (ledger["on_hand"] >= 0).all() and (ledger["pipeline"] >= 0).all()
        np.testing.assert_allclose(
            ledger["filled"] + ledger["lost"], ledger["demand"], rtol=0, atol=1e-9
        )
        # KPIs re-derived from the measured part of the ledger
        measured = ledger[ledger["day"] >= 20]
        kpi = result.kpis.sort_values("series").reset_index(drop=True)
        np.testing.assert_allclose(
            kpi["units_lost"].to_numpy(), measured.groupby("lane")["lost"].sum().to_numpy()
        )
        np.testing.assert_allclose(
            kpi["holding_cost"].to_numpy(),
            (measured["on_hand"] * lanes.holding_cost[measured["lane"].to_numpy()])
            .groupby(measured["lane"])
            .sum()
            .to_numpy(),
        )

    def test_common_random_numbers_make_results_order_independent(self, engine, name) -> None:
        rng = np.random.default_rng(2)
        horizon = 120
        demand = rng.poisson(2.0, size=(3, horizon)).astype(float)
        spec = PolicySpec("SS", 6.0, 0.0, 14.0)

        alone = engine(
            demand[2:3],
            Lanes.from_specs([0], [spec], [STOCHASTIC]),
            STOCHASTIC,
            LeadTimeSource(["s2"], seed=0, n_days=horizon),
            keep_ledger=True,
        )
        # the same physical series, placed at another row among other lanes
        lanes = Lanes.from_specs(
            [0, 2, 1],
            [PolicySpec("QR", 3.0, 5.0), spec, PolicySpec("SS", 4.0, 0.0, 9.0)],
            [STOCHASTIC] * 3,
        )
        batch = engine(
            demand,
            lanes,
            STOCHASTIC,
            LeadTimeSource(["s0", "s1", "s2"], seed=0, n_days=horizon),
            keep_ledger=True,
        )
        a = alone.kpis.iloc[0].drop("series")
        b = batch.kpis.iloc[1].drop("series")
        pd.testing.assert_series_equal(a, b, check_names=False)
        assert a["n_orders"] > 0

    def test_invalid_inputs_are_rejected(self, engine, name) -> None:
        lanes = Lanes.from_specs([0], [PolicySpec("SS", 1.0, 0.0, 2.0)], [COSTS])
        leads = LeadTimeSource(["s0"], seed=0, n_days=5)
        with pytest.raises(ValueError, match="measure_from"):
            engine(np.zeros((1, 5)), lanes, COSTS, leads, measure_from=5)
        stray = Lanes.from_specs([3], [PolicySpec("SS", 1.0, 0.0, 2.0)], [COSTS])
        with pytest.raises(ValueError, match="outside the demand matrix"):
            engine(np.zeros((1, 5)), stray, COSTS, leads)
        with pytest.raises(ValueError, match="lead-time table"):
            engine(np.zeros((1, 9)), lanes, COSTS, leads)


class TestEnginesAgree:
    @pytest.mark.parametrize("lead_days", [1, 2, 4])
    @pytest.mark.parametrize("stochastic", [False, True])
    def test_ledgers_and_kpis_are_identical(self, lead_days, stochastic) -> None:
        if stochastic and lead_days < 2:
            pytest.skip("three-point lead-time model needs L >= 2")
        rng = np.random.default_rng(7)
        n, horizon = 300, 90
        lead_model = CostParams(
            holding_cost_per_unit_day=0.02,
            stockout_cost_per_unit=1.0,
            ordering_cost_fixed=0.5,
            lead_time_days=lead_days,
            lead_time_stochastic=stochastic,
        )
        demand = rng.negative_binomial(1, 0.5, size=(n, horizon)).astype(float)
        demand[rng.random((n, horizon)) < 0.3] = 0.0
        specs = []
        for i in range(n):
            trigger = float(rng.integers(0, 7))
            if i % 3 == 0:
                specs.append(PolicySpec("QR", trigger, float(rng.integers(1, 9))))
            else:
                specs.append(PolicySpec("SS", trigger, 0.0, trigger + float(rng.integers(0, 10))))
        costs = [
            CostParams(
                holding_cost_per_unit_day=0.01 + 0.004 * (i % 6),
                stockout_cost_per_unit=0.4 + 0.2 * (i % 5),
                ordering_cost_fixed=0.1 * (i % 4),
                lead_time_days=lead_days,
                lead_time_stochastic=stochastic,
            )
            for i in range(n)
        ]
        lanes = Lanes.from_specs(
            list(range(n)), specs, costs, initial_on_hand=rng.uniform(0, 10, size=n)
        )
        leads = LeadTimeSource([f"s{i}" for i in range(n)], seed=9, n_days=horizon)

        fast = simulate_vectorized(
            demand, lanes, lead_model, leads, measure_from=15, keep_ledger=True
        )
        events = simulate_simpy(demand, lanes, lead_model, leads, measure_from=15, keep_ledger=True)
        pd.testing.assert_frame_equal(fast.ledger, events.ledger)
        pd.testing.assert_frame_equal(fast.kpis, events.kpis)
        assert (fast.kpis["cycle_service_level"] < 1).any()  # the panel really has stockouts


class TestLeadTimeSource:
    def test_seed_and_series_stability(self) -> None:
        first = LeadTimeSource(["a", "b"], seed=42, n_days=50)
        again = LeadTimeSource(["a", "b"], seed=42, n_days=50)
        other_seed = LeadTimeSource(["a", "b"], seed=43, n_days=50)
        np.testing.assert_array_equal(
            first.uniforms(np.array([0]), 3), again.uniforms(np.array([0]), 3)
        )
        assert first.uniform(0, 7) != other_seed.uniform(0, 7)
        assert first.uniform(0, 7) != first.uniform(1, 7)  # distinct series, distinct streams

    def test_row_order_does_not_change_a_series_stream(self) -> None:
        ab = LeadTimeSource(["a", "b"], seed=1, n_days=30)
        ba = LeadTimeSource(["b", "a"], seed=1, n_days=30)
        np.testing.assert_array_equal(ab.uniforms(np.array([0]), 5), ba.uniforms(np.array([1]), 5))

    def test_override_validates_shape_and_range(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            LeadTimeSource(["a"], seed=0, n_days=3, uniforms=np.zeros((2, 3)))
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            LeadTimeSource(["a"], seed=0, n_days=3, uniforms=np.array([[0.0, 1.0, 0.5]]))


def test_pooled_cycle_service_level() -> None:
    kpis = pd.DataFrame({"n_cycles": [4, 0, 6], "n_stockout_cycles": [1, 0, 2]})
    assert pooled_cycle_service_level(kpis) == pytest.approx(1 - 3 / 10)
    assert np.isnan(pooled_cycle_service_level(kpis.iloc[1:2]))
