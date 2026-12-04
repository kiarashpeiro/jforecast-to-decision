"""Shared model for the closed-loop inventory simulation.

Dynamics (identical in both engines, :mod:`jforecast.sim.vectorized` and
:mod:`jforecast.sim.simpy_backtest`; a test asserts they agree exactly):

Per simulated day ``t`` for one series ("lane"):

1. **Morning** — orders whose lead time elapsed are credited to on-hand.
   An order placed at review ``t`` is available from the morning of ``t + L``.
2. **Daytime** — demand realises. ``fill = min(on_hand, demand)``; unmet
   demand is a **lost sale** (retail lost-sales model) costing ``p`` per unit.
3. **Review (end of day)** — the inventory position
   ``on_hand + pipeline`` is compared with the policy trigger:
   - (s, S): if ``position <= s`` order ``S − position``;
   - (Q, R): if ``position <= R`` order ``Q``.
   An order costs ``K`` when it is *placed* and enters the pipeline with a
   lead time drawn from the lead-time model.
4. **Bookkeeping** — holding cost ``h × on_hand`` on end-of-day stock.

**Common random numbers.** Lead-time randomness is a table of uniforms keyed
by *(series, day)*: every policy that orders the same series on the same day
sees the same lead time. Comparisons between policies are therefore paired
(exact common random numbers), and a series' result never depends on which
other series are simulated alongside it.

**Cycles.** A replenishment cycle runs from the day after an order is placed
through the day the next order is placed. Only cycles that *close* inside the
measured window count, so boundary cycles are never treated as complete. A
lane with no completed cycle has an undefined (NaN) cycle service level.

**Window effects.** Start from a state produced by the policy itself (a
warm-up on training demand) rather than free top-of-cycle stock; terminal
on-hand and pipeline are reported so the residual boundary effect is visible.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from jforecast.policies.policies import KINDS, QR, SS

KPI_COLUMNS: tuple[str, ...] = (
    "days",
    "holding_cost",
    "ordering_cost",
    "shortage_cost",
    "total_cost",
    "units_demanded",
    "units_filled",
    "units_lost",
    "fill_rate",
    "n_orders",
    "n_cycles",
    "n_stockout_cycles",
    "cycle_service_level",
    "stockout_day_rate",
    "avg_on_hand",
    "terminal_on_hand",
    "terminal_pipeline",
)


def series_seed(seed: int, series_id: str) -> list[int]:
    """Stable per-series seed (independent of Python's randomized ``hash``)."""
    return [int(seed), zlib.crc32(str(series_id).encode("utf-8"))]


@dataclass(frozen=True)
class PolicySpec:
    """One policy as the simulator consumes it. Validated on construction."""

    kind: str  # "SS" or "QR"
    trigger: float  # s for (s, S); R for (Q, R)
    batch: float = 0.0  # Q for (Q, R)
    order_up_to: float | None = None  # S for (s, S)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if not np.isfinite(self.trigger) or self.trigger < 0:
            raise ValueError(f"trigger must be finite and >= 0, got {self.trigger!r}")
        if self.kind == QR:
            if not np.isfinite(self.batch) or self.batch <= 0:
                # Q = 0 would place empty orders forever while paying K each time.
                raise ValueError(f"(Q, R) needs a batch Q > 0, got {self.batch!r}")
        else:
            if self.order_up_to is None or not np.isfinite(self.order_up_to):
                raise ValueError("(s, S) needs a finite order-up-to level S")
            if self.order_up_to < self.trigger:
                raise ValueError(f"(s, S) needs S >= s, got s={self.trigger}, S={self.order_up_to}")

    def order_quantity(self, position: float) -> float:
        """Quantity ordered at a review with inventory position ``position``."""
        if position > self.trigger:
            return 0.0
        if self.kind == SS:
            return max(self.order_up_to - position, 0.0)  # type: ignore[operator]
        return self.batch

    def top_of_cycle_inventory(self) -> float:
        """Inventory position right after a replenishment reaches stock."""
        return self.order_up_to if self.kind == SS else self.trigger + self.batch


class LeadTimeSource:
    """Per-(series, day) lead-time uniforms — the common-random-number table.

    Row ``i`` is the first ``n_days`` draws of a generator seeded by
    ``(seed, crc32(series_id))``; identical for every run with the same seed.
    ``uniforms`` replaces the table outright (tests use it to force specific
    lead times).
    """

    def __init__(
        self,
        series_ids: Sequence[str],
        seed: int,
        n_days: int,
        uniforms: np.ndarray | None = None,
    ) -> None:
        if n_days < 1:
            raise ValueError("n_days must be >= 1")
        self.series_ids = list(series_ids)
        self.n_days = int(n_days)
        if uniforms is not None:
            table = np.asarray(uniforms, dtype=np.float64)
            if table.shape != (len(self.series_ids), self.n_days):
                raise ValueError(
                    f"uniforms must have shape ({len(self.series_ids)}, {self.n_days}), "
                    f"got {table.shape}"
                )
            if not ((table >= 0) & (table < 1)).all():
                raise ValueError("uniforms must lie in [0, 1)")
            self._uniforms = table.copy()
            return
        self._uniforms = np.empty((len(self.series_ids), self.n_days), dtype=np.float64)
        for i, series_id in enumerate(self.series_ids):
            self._uniforms[i] = np.random.default_rng(series_seed(seed, series_id)).random(
                self.n_days
            )

    @property
    def n_series(self) -> int:
        return len(self.series_ids)

    def uniform(self, series_index: int, day: int) -> float:
        return float(self._uniforms[series_index, day])

    def uniforms(self, series_indices: np.ndarray, day: int) -> np.ndarray:
        return self._uniforms[series_indices, day]


def validate_demand(demand) -> np.ndarray:
    """Demand must be a non-empty, finite, non-negative vector."""
    values = np.asarray(demand, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("demand must be a non-empty 1-D array")
    if not np.isfinite(values).all():
        raise ValueError("demand contains NaN or infinite values")
    if (values < 0).any():
        raise ValueError("demand contains negative values")
    return values


def pooled_cycle_service_level(kpis: pd.DataFrame) -> float:
    """Cycles without a stockout / completed cycles, pooled over all lanes."""
    total = float(kpis["n_cycles"].sum())
    if total <= 0:
        return float("nan")
    return 1.0 - float(kpis["n_stockout_cycles"].sum()) / total
