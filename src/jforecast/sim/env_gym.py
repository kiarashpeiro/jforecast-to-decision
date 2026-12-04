"""A ~150-line single-echelon periodic-review inventory environment for Gymnasium 1.x.

Why hand-rolled: OR-Gym is stalled before its Gymnasium migration (it pins
``gym<=0.21`` and uses the legacy 4-tuple API and global seeding). This
environment follows the Gymnasium 1.x contract — ``reset() -> (obs, info)``
starting with ``super().reset(seed=seed)``, ``step() -> (obs, reward,
terminated, truncated, info)``, freshly allocated observations — and
``gymnasium.utils.env_checker.check_env`` is enforced by the test suite.

**A step is one replenishment decision plus the day that follows it**, so the
agent acts at the review moment with the same information the analytical
policies use:

1. *review* — the agent sees the end-of-day inventory position (on-hand plus
   pipeline) and places an order ``action``; it costs ``K`` and will arrive
   after the lead time;
2. *next day* — the morning's shipments are credited, demand realises, unmet
   demand is a lost sale costing ``p``;
3. reward = −(ordering + holding + shortage cost) of that day.

This mirrors the backtest engines exactly (arrival → demand → review); a test
replays a deterministic demand stream through an (s, S) controller here and
through the SimPy engine and asserts the two ledgers are identical.

Demand is either an i.i.d. bootstrap of ``demand_history`` (the RL setting) or
a deterministic replay of ``demand_stream`` (for testing).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from jforecast.policies.policies import CostParams, lead_time_from_uniform


class InventoryEnv(gym.Env):
    """Single-echelon, lost-sales, periodic-review inventory control."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        costs: CostParams | None = None,
        demand_history: np.ndarray | None = None,
        demand_stream: np.ndarray | None = None,
        initial_inventory: float | None = None,
        episode_length: int = 28,
        max_order: int = 100,
    ) -> None:
        super().__init__()
        self.costs = costs or CostParams(
            holding_cost_per_unit_day=0.02,
            stockout_cost_per_unit=1.0,
            ordering_cost_fixed=0.5,
            lead_time_days=2,
            lead_time_stochastic=False,
        )
        if demand_history is not None and demand_stream is not None:
            raise ValueError("provide either demand_history or demand_stream, not both")
        if demand_stream is not None:
            stream = np.asarray(demand_stream, dtype=np.float64)
            if (
                stream.ndim != 1
                or stream.size == 0
                or not np.isfinite(stream).all()
                or (stream < 0).any()
            ):
                raise ValueError("demand_stream must be a finite, non-negative vector")
            self._stream = stream
            self._history = None
        else:
            history = np.asarray(
                demand_history if demand_history is not None else [],
                dtype=np.float64,
            )
            if (
                history.ndim != 1
                or history.size == 0
                or not np.isfinite(history).all()
                or (history < 0).any()
            ):
                raise ValueError(
                    "demand_history must be a finite, non-negative vector "
                    "(an empty or missing history is not silently replaced)"
                )
            self._history = history
            self._stream = None
        if episode_length < 1:
            raise ValueError("episode_length must be >= 1")
        self.episode_length = int(episode_length)
        self.max_order = int(max_order)
        self.lead_slots = self.costs.max_lead_time  # pipeline slots: 1 … max lead time

        mean_demand = float(np.mean(self._stream if self._stream is not None else self._history))
        self.initial_inventory = (
            float(initial_inventory)
            if initial_inventory is not None
            else float(np.ceil(mean_demand * (self.costs.lead_time_days + 2)))
        )
        if not np.isfinite(self.initial_inventory) or self.initial_inventory < 0:
            raise ValueError("initial_inventory must be finite and >= 0")

        self.action_space = spaces.Box(
            low=0,
            high=self.max_order,
            shape=(),
            dtype=np.int32,
        )
        # on-hand can never exceed start + everything ordered; the pipeline holds
        # at most one order per slot.
        self._obs_high = self.initial_inventory + self.episode_length * self.max_order
        self.observation_space = spaces.Box(
            low=0,
            high=self._obs_high,
            shape=(self.lead_slots + 1,),
            dtype=np.float64,
        )

    def _get_obs(self) -> np.ndarray:
        return np.array([self.on_hand, *self.pipeline], dtype=np.float64)

    def _get_info(self) -> dict[str, Any]:
        return {
            "t": self.t,
            "last_demand": self.last_demand,
            "last_lost": self.last_lost,
            "last_order": self.last_order,
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)  # Gymnasium contract: seed self.np_random first
        self.t = 0
        self.on_hand = float(self.initial_inventory)
        self.pipeline = [0.0] * self.lead_slots  # pipeline[k] arrives in k + 1 days
        self.last_demand = self.last_lost = self.last_order = 0.0
        return self._get_obs(), self._get_info()

    def _demand(self) -> float:
        if self._stream is not None:
            return float(self._stream[self.t % len(self._stream)])
        return float(self._history[int(self.np_random.integers(0, len(self._history)))])

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        raw = float(np.asarray(action).item())
        if not np.isfinite(raw) or raw < 0 or raw > self.max_order:
            raise ValueError(f"action must lie in [0, {self.max_order}], got {raw}")
        order = int(raw)  # fractional units are truncated, never rounded up

        # 1. review: the agent's order enters the pipeline
        lead = lead_time_from_uniform(self.np_random.random(), self.costs)
        self.pipeline[lead - 1] += order

        # 2. next day: morning receipt, then demand (lost sales)
        arrived = self.pipeline[0]
        del self.pipeline[0]
        self.pipeline.append(0.0)
        self.on_hand += arrived
        demand = self._demand()
        fill = min(self.on_hand, demand)
        lost = demand - fill
        self.on_hand -= fill

        # 3. reward: this day's ordering, holding and shortage cost
        reward = float(
            -(
                self.costs.ordering_cost_fixed * (order > 0)
                + self.costs.holding_cost_per_unit_day * self.on_hand
                + self.costs.stockout_cost_per_unit * lost
            )
        )

        self.last_demand, self.last_lost, self.last_order = demand, lost, float(order)
        self.t += 1
        return self._get_obs(), reward, False, self.t >= self.episode_length, self._get_info()
