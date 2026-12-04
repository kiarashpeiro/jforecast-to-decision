"""In-sample policy optimisation: simulation-based cost minimisation per series.

The analytical construction (:mod:`jforecast.policies.policies`) fixes a
service level ``alpha`` and takes the batch from the EOQ. Neither is
*cost-optimal* for a given series: the right safety stock and batch depend on
the demand distribution, the lead-time model and the economics together. This
module searches for the cost-minimal parameters directly.

- **Objective** — expected total cost per day (holding + ordering + lost
  sales) as realised in simulation.
- **Scenarios** — the series' *own training demand* over its last
  ``scenario_days`` days, scaled by the forecast level ratio
  ``mu_forecast / mu_history`` so the scenarios carry the forecast level. The
  scored window is never touched.
- **Search grid** — the trigger is ``base + m × safety`` where ``base`` is the
  expected demand over the exposure window, ``safety`` the analytical safety
  stock and ``m ∈ {0, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4}``. ``m = 0`` is the
  "no safety stock" corner, ``m = 1`` the analytical trigger itself. The batch
  is ``{1 unit, 0.5, 1, 2, 4} ×`` the analytical batch (floored at one unit).
  Every candidate of every series is simulated at once with the vectorized
  engine and common random numbers, so candidates are compared under
  identical demand *and* identical lead times. Candidates that coincide
  (e.g. ``safety = 0``) coincide in cost, which keeps the rule below safe.
- **Steady state** — the scenario year is replayed twice; the first pass warms
  the policy up from its analytical top-of-cycle start and only the second
  pass is measured.
- **Switching rule** — the analytical policy is kept unless a candidate beats
  it in-sample by more than ``min_improvement`` (relative). A one-year
  scenario is a finite sample; the margin stops the search from chasing noise.
  ``at_upper_bound`` flags series whose best candidate is ``m = 4`` — for
  those the grid, not the economics, set the answer.

The in-sample improvement is optimistic by construction (the candidate was
*selected* on that scenario). The closed-loop backtest on the held-out window
(:mod:`jforecast.sim.backtest_harness`) is what the optimised policy is
judged on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from jforecast.policies.policies import QR, SS, CostParams
from jforecast.sim.model import LeadTimeSource, PolicySpec
from jforecast.sim.vectorized import Lanes, simulate_vectorized

SAFETY_MULTIPLIERS: tuple[float, ...] = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)
BATCH_MULTIPLIERS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
#: candidate ``j = m_index * N_BATCH + b_index`` (batch-major grid)
N_SAFETY = len(SAFETY_MULTIPLIERS)
N_BATCH = 1 + len(BATCH_MULTIPLIERS)  # the one-unit corner + the scaled batches
N_CANDIDATES = N_SAFETY * N_BATCH
ANALYTICAL_INDEX = SAFETY_MULTIPLIERS.index(1.0) * N_BATCH + 1 + BATCH_MULTIPLIERS.index(1.0)
CANDIDATE_SAFETY = np.repeat(SAFETY_MULTIPLIERS, N_BATCH)
UPPER_SAFETY = SAFETY_MULTIPLIERS[-1]


@dataclass(frozen=True)
class PolicyInputs:
    """Per-series inputs of one optimisation batch (lead-time model shared)."""

    series_ids: list[str]
    kind: np.ndarray  # (n,) "QR" or "SS"
    base: np.ndarray  # (n,) expected demand over the exposure window
    safety: np.ndarray  # (n,) analytical safety stock
    trigger0: np.ndarray  # (n,) analytical trigger
    batch0: np.ndarray  # (n,) analytical batch
    scenario: np.ndarray  # (n, scenario_days) training demand, level-adjusted
    holding_cost: np.ndarray  # (n,) h per unit-day
    stockout_cost: np.ndarray  # (n,) p per unit short
    ordering_cost: np.ndarray  # (n,) K per order
    lead_model: CostParams


def candidate_grid(inputs: PolicyInputs) -> tuple[np.ndarray, np.ndarray]:
    """Candidate ``(trigger, batch)`` pairs, both of shape ``(n, N_CANDIDATES)``.

    The ``m = 1`` column is the analytical trigger itself, so the analytical
    policy is always one of the candidates it is compared with.
    """
    n = len(inputs.series_ids)
    multipliers = np.asarray(SAFETY_MULTIPLIERS)
    triggers = inputs.base[:, None] + multipliers[None, :] * inputs.safety[:, None]
    triggers[:, SAFETY_MULTIPLIERS.index(1.0)] = inputs.trigger0
    batches = np.column_stack(
        [np.ones(n)] + [np.maximum(m * inputs.batch0, 1.0) for m in BATCH_MULTIPLIERS]
    )
    return np.repeat(triggers, N_BATCH, axis=1), np.tile(batches, (1, N_SAFETY))


def optimize_policies(
    inputs: PolicyInputs,
    seed: int = 42,
    min_improvement: float = 0.01,
) -> pd.DataFrame:
    """One row per series: analytical and optimised parameters with their
    in-sample simulated performance."""
    if not 0 <= min_improvement < 1:
        raise ValueError("min_improvement must be in [0, 1)")
    n = len(inputs.series_ids)
    if inputs.scenario.ndim != 2 or inputs.scenario.shape[0] != n or n == 0:
        raise ValueError("scenario must be a (series × days) matrix with one row per series")
    if (inputs.safety < 0).any() or (inputs.trigger0 < 0).any() or (inputs.batch0 <= 0).any():
        raise ValueError("base, safety and trigger must be >= 0 and the batch > 0")
    scenario_days = inputs.scenario.shape[1]
    trigger, batch = candidate_grid(inputs)

    # Lane (i, j) = series i under candidate j, starting at that candidate's
    # own top-of-cycle inventory. The scenario year is replayed twice.
    is_ss = inputs.kind == SS
    order_up_to = np.where(is_ss[:, None], trigger + batch, 0.0)
    lanes = Lanes(
        series=np.repeat(np.arange(n), N_CANDIDATES),
        kind=np.repeat(inputs.kind, N_CANDIDATES),
        trigger=trigger.ravel(),
        batch=batch.ravel(),
        order_up_to=order_up_to.ravel(),
        holding_cost=np.repeat(inputs.holding_cost, N_CANDIDATES),
        stockout_cost=np.repeat(inputs.stockout_cost, N_CANDIDATES),
        ordering_cost=np.repeat(inputs.ordering_cost, N_CANDIDATES),
        initial_on_hand=np.where(is_ss[:, None], order_up_to, trigger + batch).ravel(),
    )
    demand = np.concatenate([inputs.scenario, inputs.scenario], axis=1)
    leads = LeadTimeSource(inputs.series_ids, seed=seed, n_days=2 * scenario_days)
    kpis = simulate_vectorized(
        demand, lanes, inputs.lead_model, leads, measure_from=scenario_days
    ).kpis

    def grid(column: str) -> np.ndarray:
        return kpis[column].to_numpy(dtype=np.float64).reshape(n, N_CANDIDATES)

    rows = np.arange(n)
    cost, fill, csl = grid("total_cost"), grid("fill_rate"), grid("cycle_service_level")
    orders, on_hand = grid("n_orders"), grid("avg_on_hand")
    best = np.argmin(cost, axis=1)  # ties → the lowest index (the smallest stock)
    analytical_cost = cost[rows, ANALYTICAL_INDEX]
    with np.errstate(invalid="ignore", divide="ignore"):
        improvement = (analytical_cost - cost[rows, best]) / analytical_cost
    switch = (improvement > min_improvement) & (best != ANALYTICAL_INDEX)
    chosen = np.where(switch, best, ANALYTICAL_INDEX)

    def pick(values: np.ndarray) -> np.ndarray:
        return values[rows, chosen]

    chosen_safety = CANDIDATE_SAFETY[chosen]
    return pd.DataFrame(
        {
            "unique_id": inputs.series_ids,
            "policy": inputs.kind,
            "base_trigger": inputs.base,
            "safety_stock_analytical": inputs.safety,
            "analytical_trigger": inputs.trigger0,
            "analytical_batch": inputs.batch0,
            "analytical_order_up_to": np.where(is_ss, inputs.trigger0 + inputs.batch0, np.nan),
            "trigger": pick(trigger),
            "batch": pick(batch),
            "order_up_to": np.where(is_ss, pick(trigger) + pick(batch), np.nan),
            # NaN when there is no analytical safety stock to scale
            "safety_multiplier": np.where(inputs.safety > 0, chosen_safety, np.nan),
            "batch_multiplier": pick(batch) / inputs.batch0,
            "cost_day_analytical": analytical_cost / scenario_days,
            "cost_day_optimized": pick(cost) / scenario_days,
            "in_sample_improvement": np.where(switch, improvement, 0.0),
            "switched": switch,
            "at_upper_bound": switch & (inputs.safety > 0) & (chosen_safety == UPPER_SAFETY),
            "fill_rate_analytical": fill[rows, ANALYTICAL_INDEX],
            "fill_rate_optimized": pick(fill),
            "cycle_service_analytical": csl[rows, ANALYTICAL_INDEX],
            "cycle_service_optimized": pick(csl),
            "n_orders_analytical": orders[rows, ANALYTICAL_INDEX],
            "n_orders_optimized": pick(orders),
            "avg_on_hand_analytical": on_hand[rows, ANALYTICAL_INDEX],
            "avg_on_hand_optimized": pick(on_hand),
        }
    )


def to_policy_specs(table: pd.DataFrame, column: str = "optimized") -> dict[str, PolicySpec]:
    """``{unique_id: PolicySpec}`` from a policy table (``analytical`` or ``optimized``)."""
    if column not in ("analytical", "optimized"):
        raise ValueError("column must be 'analytical' or 'optimized'")
    prefix = "analytical_" if column == "analytical" else ""
    specs: dict[str, PolicySpec] = {}
    for rec in table.itertuples(index=False):
        trigger = float(getattr(rec, f"{prefix}trigger"))
        batch = float(getattr(rec, f"{prefix}batch"))
        if rec.policy == SS:
            specs[rec.unique_id] = PolicySpec(
                SS, trigger, 0.0, float(getattr(rec, f"{prefix}order_up_to"))
            )
        elif rec.policy == QR:
            specs[rec.unique_id] = PolicySpec(QR, trigger, batch)
        else:
            raise ValueError(f"{rec.unique_id}: unknown policy class {rec.policy!r}")
    return specs
