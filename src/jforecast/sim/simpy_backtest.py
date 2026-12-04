"""Event-driven closed-loop backtest engine on SimPy's event calendar.

Same model as the vectorized engine (:mod:`jforecast.sim.vectorized`): given
the same demand matrix and the same lead-time uniforms, both produce identical
ledgers and KPIs — asserted by a test on random panels that mix policy
classes, stockouts, one-day lead times and overtaking orders.

How the calendar is used:

- **One process per lane** — the series' daily review loop. Each simulated day
  ends with ``yield env.timeout(1)``.
- **One scheduled event per shipment** — at a review, an order becomes
  ``env.timeout(lead)`` whose callback credits the series' inbox when it
  fires. No separate process is started for it.

Why a scheduled event and not ``env.process(shipment)``: SimPy starts a new
process through an *urgent* event that runs only after the creating process
yields. The lane process schedules its own next wake-up (for day ``t + 1``)
before that start event runs, so a one-day shipment would be scheduled *after*
the wake-up for ``t + 1`` and fire only once that day's tick is over — every
one-day lead time would silently take two days. Creating the timeout directly
inside the review step schedules it first; SimPy fires same-time events in
creation order, so the shipment lands before the next tick. (Found by the
review of the first implementation, which had this wrong.)

With integer-day lead times the calendar is equivalent to a day-major loop;
the event-driven form is kept because it is the reference semantics for the
Gymnasium environment and extends to resources and interruptions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import simpy

from jforecast.policies.policies import SS, CostParams, lead_time_from_uniform
from jforecast.sim.model import KPI_COLUMNS, LeadTimeSource
from jforecast.sim.vectorized import Lanes, SimResult


class _Engine:
    """Shared, read-only inputs for all lane processes plus their results."""

    def __init__(
        self,
        demand: np.ndarray,
        lanes: Lanes,
        lead_model: CostParams,
        leads: LeadTimeSource,
        measure_from: int,
        keep_ledger: bool,
    ) -> None:
        self.demand = demand
        self.lanes = lanes
        self.lead_model = lead_model
        self.leads = leads
        self.measure_from = measure_from
        self.keep_ledger = keep_ledger
        self.kpis: list[dict | None] = [None] * len(lanes)
        self.ledger: list[tuple] = []


def _run_lane(env: simpy.Environment, lane: int, engine: _Engine):
    lanes = engine.lanes
    series = int(lanes.series[lane])
    row = engine.demand[series]
    is_ss = lanes.kind[lane] == SS
    trigger = float(lanes.trigger[lane])
    batch = float(lanes.batch[lane])
    order_up_to = float(lanes.order_up_to[lane])
    h, p, k = (
        float(lanes.holding_cost[lane]),
        float(lanes.stockout_cost[lane]),
        float(lanes.ordering_cost[lane]),
    )
    lead_model, leads = engine.lead_model, engine.leads

    on_hand = float(lanes.initial_on_hand[lane])
    pipeline_qty = 0.0
    inbox: list[float] = []  # credited by shipment callbacks before the day's tick

    holding = ordering = shortage = 0.0
    demanded = filled = lost_units = on_hand_sum = 0.0
    stockout_days = n_orders = n_cycles = n_stockout_cycles = 0
    cycle_stockout = False

    for t in range(engine.demand.shape[1]):
        # 1. morning: shipments scheduled for today have fired before this tick
        arrived = sum(inbox)
        inbox.clear()
        on_hand += arrived
        pipeline_qty -= arrived

        # 2. daytime demand (lost sales)
        d = float(row[t])
        fill = min(on_hand, d)
        lost = d - fill
        on_hand -= fill

        # 3. end-of-day review
        position = on_hand + pipeline_qty
        order, lead = 0.0, 0
        if position <= trigger:
            order = max(order_up_to - position, 0.0) if is_ss else batch
            if order > 0:
                lead = lead_time_from_uniform(leads.uniform(series, t), lead_model)
                delivery = env.timeout(lead)
                delivery.callbacks.append(lambda _event, qty=order: inbox.append(qty))
                pipeline_qty += order

        stockout = lost > 0
        cycle_stockout = cycle_stockout or stockout

        # 4. bookkeeping (measured window only)
        if t >= engine.measure_from:
            holding += h * on_hand
            ordering += k * (order > 0)
            shortage += p * lost
            demanded += d
            filled += fill
            lost_units += lost
            stockout_days += stockout
            on_hand_sum += on_hand
            n_orders += order > 0
            n_cycles += order > 0  # an order closes the cycle that just ended
            n_stockout_cycles += (order > 0) and cycle_stockout
        if order > 0:
            cycle_stockout = False  # a new cycle starts with the order

        if engine.keep_ledger:
            engine.ledger.append(
                (lane, t, d, arrived, fill, lost, on_hand, pipeline_qty, order, lead)
            )
        yield env.timeout(1)

    days = engine.demand.shape[1] - engine.measure_from
    engine.kpis[lane] = {
        "series": series,
        "days": days,
        "holding_cost": holding,
        "ordering_cost": ordering,
        "shortage_cost": shortage,
        "total_cost": holding + ordering + shortage,
        "units_demanded": demanded,
        "units_filled": filled,
        "units_lost": lost_units,
        "fill_rate": filled / demanded if demanded > 0 else float("nan"),
        "n_orders": n_orders,
        "n_cycles": n_cycles,
        "n_stockout_cycles": n_stockout_cycles,
        "cycle_service_level": 1.0 - n_stockout_cycles / n_cycles if n_cycles > 0 else float("nan"),
        "stockout_day_rate": stockout_days / days,
        "avg_on_hand": on_hand_sum / days,
        "terminal_on_hand": on_hand,
        "terminal_pipeline": pipeline_qty,
    }


def simulate_simpy(
    demand: np.ndarray,
    lanes: Lanes,
    lead_model: CostParams,
    leads: LeadTimeSource,
    measure_from: int = 0,
    keep_ledger: bool = False,
) -> SimResult:
    """Event-driven twin of :func:`jforecast.sim.vectorized.simulate_vectorized`."""
    demand = np.asarray(demand)
    if demand.ndim != 2:
        raise ValueError("demand must be a (series × days) matrix")
    if not 0 <= measure_from < demand.shape[1]:
        raise ValueError(f"measure_from must be in [0, {demand.shape[1] - 1}]")
    if (lanes.series >= demand.shape[0]).any() or (lanes.series < 0).any():
        raise ValueError("lane series index outside the demand matrix")
    if leads.n_days < demand.shape[1] or leads.n_series != demand.shape[0]:
        raise ValueError("lead-time table does not cover the demand matrix")

    engine = _Engine(demand, lanes, lead_model, leads, measure_from, keep_ledger)
    env = simpy.Environment()
    for lane in range(len(lanes)):
        env.process(_run_lane(env, lane, engine))
    env.run()

    kpis = pd.DataFrame(engine.kpis)  # type: ignore[arg-type]
    assert list(kpis.columns[1:]) == list(KPI_COLUMNS)
    ledger = None
    if keep_ledger:
        ledger = pd.DataFrame(
            engine.ledger,
            columns=[
                "lane",
                "day",
                "demand",
                "arrived",
                "filled",
                "lost",
                "on_hand",
                "pipeline",
                "order",
                "lead",
            ],
        )
    return SimResult(kpis=kpis, ledger=ledger)
