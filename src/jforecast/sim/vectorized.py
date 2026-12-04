"""Vectorized simulation engine: every lane steps in lock-step with numpy.

A *lane* is one simulated (series, policy) pair. Because the dynamics
(:mod:`jforecast.sim.model`) only need per-lane arithmetic, thousands of lanes
advance together: each simulated day is a handful of array operations over all
lanes. That is what makes the in-sample policy optimisation (a grid of ~30
candidate policies per series) and the cost-curve sweeps affordable — about
half a million lanes over two years of demand in well under a minute.

The engine is *the same model* as the event-driven SimPy engine
(:mod:`jforecast.sim.simpy_backtest`); given the same demand and the same
lead-time uniforms the two produce identical ledgers, and a test asserts it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from jforecast.policies.policies import SS, CostParams, lead_time_from_uniform
from jforecast.sim.model import KPI_COLUMNS, LeadTimeSource, PolicySpec


@dataclass(frozen=True)
class Lanes:
    """A batch of lanes: per-lane policy, economics and source series."""

    series: np.ndarray  # (n,) int — row of `demand` and of the lead-time table
    kind: np.ndarray  # (n,) str — "SS" or "QR"
    trigger: np.ndarray  # (n,) s for (s, S); R for (Q, R)
    batch: np.ndarray  # (n,) Q
    order_up_to: np.ndarray  # (n,) S (ignored for (Q, R))
    holding_cost: np.ndarray  # (n,) h per unit-day
    stockout_cost: np.ndarray  # (n,) p per unit short
    ordering_cost: np.ndarray  # (n,) K per order
    initial_on_hand: np.ndarray  # (n,)

    def __len__(self) -> int:
        return int(self.series.shape[0])

    @classmethod
    def from_specs(
        cls,
        series: Sequence[int],
        specs: Sequence[PolicySpec],
        costs: Sequence[CostParams],
        initial_on_hand: Sequence[float] | np.ndarray | None = None,
    ) -> Lanes:
        n = len(specs)
        if not (len(series) == len(costs) == n):
            raise ValueError("series, specs and costs must have the same length")
        start = (
            np.asarray(initial_on_hand, dtype=np.float64)
            if initial_on_hand is not None
            else np.array([s.top_of_cycle_inventory() for s in specs])
        )
        return cls(
            series=np.asarray(series, dtype=np.int64),
            kind=np.array([s.kind for s in specs], dtype=object),
            trigger=np.array([s.trigger for s in specs], dtype=np.float64),
            batch=np.array([s.batch for s in specs], dtype=np.float64),
            order_up_to=np.array(
                [s.order_up_to if s.order_up_to is not None else 0.0 for s in specs],
                dtype=np.float64,
            ),
            holding_cost=np.array([c.holding_cost_per_unit_day for c in costs]),
            stockout_cost=np.array([c.stockout_cost_per_unit for c in costs]),
            ordering_cost=np.array([c.ordering_cost_fixed for c in costs]),
            initial_on_hand=start,
        )


@dataclass(frozen=True)
class SimResult:
    kpis: pd.DataFrame  # one row per lane
    ledger: pd.DataFrame | None  # per lane × day, only when requested


def simulate_vectorized(
    demand: np.ndarray,
    lanes: Lanes,
    lead_model: CostParams,
    leads: LeadTimeSource,
    measure_from: int = 0,
    keep_ledger: bool = False,
) -> SimResult:
    """Advance all lanes through ``demand`` (series × days); KPIs from ``measure_from`` on.

    ``lead_model`` supplies the lead-time model (its cost fields are ignored —
    costs live on the lanes); ``leads`` supplies the per-(series, day) uniforms.
    """
    demand = np.asarray(demand)
    n, horizon = len(lanes), demand.shape[1]
    if not 0 <= measure_from < horizon:
        raise ValueError(f"measure_from must be in [0, {horizon - 1}], got {measure_from}")
    if (lanes.series >= demand.shape[0]).any() or (lanes.series < 0).any():
        raise ValueError("lane series index outside the demand matrix")
    if leads.n_days < horizon or leads.n_series != demand.shape[0]:
        raise ValueError("lead-time table does not cover the demand matrix")

    is_ss = lanes.kind == SS
    width = lead_model.max_lead_time + 2  # slot k = quantity arriving in k days
    on_hand = lanes.initial_on_hand.astype(np.float64).copy()
    pipe = np.zeros((n, width), dtype=np.float64)

    def zeros() -> np.ndarray:
        return np.zeros(n)

    holding, ordering, shortage = zeros(), zeros(), zeros()
    demanded, filled, lost_units, stockout_days, on_hand_sum = (zeros() for _ in range(5))
    n_orders, n_cycles, n_stockout_cycles = zeros(), zeros(), zeros()
    cycle_stockout = np.zeros(n, dtype=bool)
    lead = np.zeros(n, dtype=np.int64)
    ledger_rows: list[np.ndarray] = []

    for t in range(horizon):
        # 1. morning: credit the orders arriving today, shift the pipeline
        arrived = pipe[:, 1].copy()
        pipe[:, 1:-1] = pipe[:, 2:]
        pipe[:, -1] = 0.0
        on_hand += arrived

        # 2. daytime demand (lost sales)
        d = demand[lanes.series, t]
        fill = np.minimum(on_hand, d)
        lost = d - fill
        on_hand -= fill

        # 3. end-of-day review
        position = on_hand + pipe.sum(axis=1)
        order = np.where(
            position <= lanes.trigger,
            np.where(is_ss, np.maximum(lanes.order_up_to - position, 0.0), lanes.batch),
            0.0,
        )
        placing = order > 0
        lead[:] = 0
        if placing.any():
            idx = np.flatnonzero(placing)
            lead[idx] = lead_time_from_uniform(leads.uniforms(lanes.series[idx], t), lead_model)
            pipe[idx, lead[idx]] += order[idx]

        stockout = lost > 0
        cycle_stockout |= stockout

        # 4. bookkeeping (measured window only)
        if t >= measure_from:
            holding += lanes.holding_cost * on_hand
            ordering += lanes.ordering_cost * placing
            shortage += lanes.stockout_cost * lost
            demanded += d
            filled += fill
            lost_units += lost
            stockout_days += stockout
            on_hand_sum += on_hand
            n_orders += placing
            n_cycles += placing  # an order closes the cycle that just ended
            n_stockout_cycles += placing & cycle_stockout
        cycle_stockout[placing] = False  # a new cycle starts with the order

        if keep_ledger:
            ledger_rows.append(
                np.column_stack(
                    [
                        np.full(n, t),
                        d,
                        arrived,
                        fill,
                        lost,
                        on_hand,
                        pipe.sum(axis=1),
                        order,
                        lead,
                    ]
                )
            )

    days = horizon - measure_from
    with np.errstate(divide="ignore", invalid="ignore"):
        kpis = pd.DataFrame(
            {
                "series": lanes.series,
                "days": np.full(n, days),
                "holding_cost": holding,
                "ordering_cost": ordering,
                "shortage_cost": shortage,
                "total_cost": holding + ordering + shortage,
                "units_demanded": demanded,
                "units_filled": filled,
                "units_lost": lost_units,
                "fill_rate": np.divide(
                    filled, demanded, out=np.full(n, np.nan), where=demanded > 0
                ),
                "n_orders": n_orders.astype(np.int64),
                "n_cycles": n_cycles.astype(np.int64),
                "n_stockout_cycles": n_stockout_cycles.astype(np.int64),
                "cycle_service_level": np.divide(
                    n_cycles - n_stockout_cycles,
                    n_cycles,
                    out=np.full(n, np.nan),
                    where=n_cycles > 0,
                ),
                "stockout_day_rate": stockout_days / days,
                "avg_on_hand": on_hand_sum / days,
                "terminal_on_hand": on_hand,
                "terminal_pipeline": pipe.sum(axis=1),
            }
        )
    ledger = None
    if keep_ledger:
        stacked = np.vstack(ledger_rows)
        lane_index = np.tile(np.arange(n), horizon)
        ledger = pd.DataFrame(
            {
                "lane": lane_index,
                "day": stacked[:, 0].astype(np.int64),
                "demand": stacked[:, 1],
                "arrived": stacked[:, 2],
                "filled": stacked[:, 3],
                "lost": stacked[:, 4],
                "on_hand": stacked[:, 5],
                "pipeline": stacked[:, 6],
                "order": stacked[:, 7],
                "lead": stacked[:, 8].astype(np.int64),
            }
        )
    assert list(kpis.columns[1:]) == list(KPI_COLUMNS)
    return SimResult(kpis=kpis, ledger=ledger)
