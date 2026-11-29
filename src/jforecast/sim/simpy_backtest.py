"""SimPy closed-loop backtest of replenishment policies on the M5 holdout.

Closed-loop contract: the *environment* is reality — daily demand is the actual
M5 holdout demand (d_1914…d_1941). The forecast influences nothing inside the
simulation except the policy parameters handed in. Reported outcomes are cost
and service level, never forecast accuracy.

Structure — one SimPy environment, one day process per series
(``yield env.timeout(1)`` per simulated day), with an explicit event order
inside each tick (never left to the scheduler):

1. *morning* — collect orders whose (stochastic) lead time elapsed: the
   lead-time orderbook maps arrival day → quantity. Stochastic draws
   ({L−1, L, L+1}, probs {.25, .5, .25}) may reorder crossing orders; the
   orderbook handles overtaking correctly.
2. *daytime* — demand realizes; fill = min(on_hand, demand); unmet demand is
   **lost** (retail lost-sales model) at ``p`` per unit.
3. *end of day* — inventory position (on-hand + pipeline) reviewed; the policy
   orders (up-to ``S`` when position ≤ ``s`` for (s,S); fixed ``Q`` when
   position ≤ ``R`` for (Q,R)); the order enters the orderbook at day ``t+L``.
4. *bookkeeping* — holding charged on end-of-day on-hand; ledger updated.

Why an orderbook rather than one ``env.process`` per shipment: SimPy starts a
process via an urgent event that fires *after* the creating process's next
scheduled wake, so a shipment created during day ``t`` with
``env.timeout(L)`` would resume after the day process's tick at ``t+L`` —
making every arrival effectively ``L+1`` days. The SimPy documentation's own
inventory pattern (``orderbook[t + L]`` collected at day start) avoids this
same-time event-ordering pitfall, and the day-loop still runs on SimPy's
event clock. (Verified empirically before choosing the pattern.)

KPIs per series: total cost (+ components), fill rate (Type II, realized),
cycle service level (share of replenishment cycles with zero lost sales),
average on-hand, stockout-day rate, order count.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import simpy

from jforecast.policies.policies import CostParams


@dataclass
class SeriesState:
    """Mutable per-series state for one closed-loop run."""

    on_hand: float
    pipeline_qty: float = 0.0
    orderbook: dict[int, float] = field(default_factory=dict)  # arrival day → qty


@dataclass(frozen=True)
class PolicySpec:
    """One policy to simulate (either class; unset params are ignored)."""

    kind: str  # "SS" or "QR"
    s: float = 0.0
    S: float = 0.0
    Q: float = 0.0
    R: float = 0.0

    def initial_inventory(self) -> float:
        # Warm-start at the policy's natural top-of-cycle position.
        return self.S if self.kind == "SS" else self.R + self.Q


@dataclass(frozen=True)
class BacktestResult:
    kpis: pd.DataFrame  # per series: costs + service KPIs
    ledger: pd.DataFrame  # per series × day state (kept only if requested)


def _sample_lead_time(rng: np.random.Generator, costs: CostParams) -> int:
    """Stochastic lead time: {L−1, L, L+1} with probs {.25, .5, .25}, min 1."""
    if not costs.lead_time_stochastic:
        return max(1, costs.lead_time_days)
    draw = int(rng.choice([costs.lead_time_days - 1, costs.lead_time_days,
                           costs.lead_time_days + 1], p=[0.25, 0.5, 0.25]))
    return max(1, draw)


def run_series(
    env: simpy.Environment,
    series_id: str,
    demand: np.ndarray,
    policy: PolicySpec,
    costs: CostParams,
    rng: np.random.Generator,
    rows: list[dict],
    kpis: list[dict],
) -> None:
    """One SimPy process: the full closed-loop history of a single series."""
    state = SeriesState(on_hand=float(policy.initial_inventory()))
    demand = np.asarray(demand, dtype=np.float64)

    filled_units = 0.0
    lost_units = 0.0
    stockout_days = 0
    on_hand_sum = 0.0
    holding_cost = 0.0
    shortage_cost = 0.0
    n_orders = 0
    cycle_lost: list[float] = []
    cycle_lost_totals: list[float] = []

    for t, d in enumerate(demand):
        # 1. morning: collect orders whose lead time elapsed today
        arrived_qty = state.orderbook.pop(t, 0.0)
        if arrived_qty:
            state.on_hand += arrived_qty
            state.pipeline_qty -= arrived_qty

        # 2. daytime demand (reality, not forecast)
        fill = min(state.on_hand, d)
        lost = d - fill
        state.on_hand -= fill
        filled_units += fill
        lost_units += lost
        stockout_days += int(lost > 0)
        cycle_lost.append(lost)  # every day counts toward its current cycle

        # 3. end-of-day review
        position = state.on_hand + state.pipeline_qty
        if policy.kind == "SS":
            if position <= policy.s:
                qty = policy.S - position
                if qty > 0:
                    lead = _sample_lead_time(rng, costs)
                    state.orderbook[t + lead] = state.orderbook.get(t + lead, 0.0) + qty
                    state.pipeline_qty += qty
                    n_orders += 1
        else:  # QR
            if position <= policy.R:
                lead = _sample_lead_time(rng, costs)
                state.orderbook[t + lead] = state.orderbook.get(t + lead, 0.0) + policy.Q
                state.pipeline_qty += policy.Q
                n_orders += 1

        # 4. bookkeeping
        holding_cost += costs.holding_cost_per_unit_day * state.on_hand
        shortage_cost += costs.stockout_cost_per_unit * lost
        on_hand_sum += state.on_hand

        rows.append({
            "unique_id": series_id, "day": t, "demand": d, "filled": fill, "lost": lost,
            "on_hand": state.on_hand, "pipeline": state.pipeline_qty,
            "arrived": arrived_qty,
        })

        if n_orders > len(cycle_lost_totals):
            # A new order was placed this tick: the cycle that just ended
            # (from the previous order through today) is complete.
            cycle_lost_totals.append(sum(cycle_lost))
            cycle_lost = []

        yield env.timeout(1)

    cycle_lost_totals.append(sum(cycle_lost))
    total_units = float(demand.sum())
    csl = float(np.mean([cl <= 0 for cl in cycle_lost_totals])) if cycle_lost_totals \
        else float("nan")

    kpis.append({
        "unique_id": series_id,
        "policy_kind": policy.kind,
        "holding_cost": holding_cost,
        "ordering_cost": costs.ordering_cost_fixed * n_orders,
        "shortage_cost": shortage_cost,
        "total_cost": holding_cost + costs.ordering_cost_fixed * n_orders + shortage_cost,
        "units_demanded": total_units,
        "units_filled": filled_units,
        "units_lost": lost_units,
        "fill_rate": filled_units / total_units if total_units > 0 else float("nan"),
        "cycle_service_level": csl,
        "stockout_day_rate": stockout_days / len(demand),
        "avg_on_hand": on_hand_sum / len(demand),
        "n_orders": n_orders,
        "horizon_days": len(demand),
    })


def backtest(
    demand_by_series: dict[str, np.ndarray],
    policy_by_series: dict[str, PolicySpec],
    costs: CostParams,
    seed: int = 42,
    keep_ledger: bool = False,
) -> BacktestResult:
    """Simulate every series in one shared SimPy environment."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    kpis: list[dict] = []

    env = simpy.Environment()
    for uid, demand in demand_by_series.items():
        env.process(run_series(env, uid, demand, policy_by_series[uid], costs,
                               rng, rows, kpis))
    env.run()

    return BacktestResult(kpis=pd.DataFrame(kpis),
                          ledger=pd.DataFrame(rows) if keep_ledger else pd.DataFrame())
