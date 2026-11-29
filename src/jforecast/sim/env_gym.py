"""A ~150-line single-echelon periodic-review inventory environment for Gymnasium 1.x.

Why hand-rolled: OR-Gym is stalled pre-Gymnasium (pins ``gym<=0.21``, legacy
4-tuple API, global seeding) — see docs/BENCHMARKS.md. This env follows the
Gymnasium 1.4 contract exactly: ``reset() -> (obs, info)`` with
``super().reset(seed=seed)`` first, ``step() -> (obs, reward, terminated,
truncated, info)``, freshly-allocated observations, and passes
``gymnasium.utils.env_checker.check_env`` (enforced by the test suite).

Dynamics per step (one day = one step, mirroring the SimPy backtest's event
order):

1. an order placed ``lead_time`` steps ago arrives;
2. demand realizes (empirical bootstrap over ``demand_history`` if given,
   else Poisson(μ)); fill = min(on_hand, demand), unmet demand **lost**;
3. the agent's order ``q`` enters the pipeline;
4. reward = −(ordering + holding + shortage cost) for this day;
   holding is charged on end-of-day on-hand.

The action is the order quantity itself (OR-Gym InvManagement style), so an
(s,S) policy can be expressed as ``q = max(0, S − position)`` with ``s`` as the
trigger — making the env directly comparable with the policy layer and usable
for RL experiments.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from jforecast.policies.policies import CostParams


class InventoryEnv(gym.Env):
    """Single-echelon, lost-sales, periodic-review inventory control."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        costs: CostParams | None = None,
        demand_history: np.ndarray | None = None,
        mu: float = 2.0,
        episode_length: int = 28,
        max_order: int = 50,
        max_inventory: int = 500,
    ) -> None:
        super().__init__()
        self.costs = costs or CostParams(
            holding_cost_per_unit_day=0.02, stockout_cost_per_unit=1.0,
            ordering_cost_fixed=0.5, lead_time_days=2, lead_time_stochastic=False,
        )
        self.demand_history = (
            np.asarray(demand_history, dtype=np.float64)
            if demand_history is not None and len(demand_history) else None
        )
        self.mu = float(mu)
        self.episode_length = int(episode_length)
        self.lead_time = int(self.costs.lead_time_days)

        self.action_space = spaces.Box(low=0, high=max_order, shape=(), dtype=np.int32)
        # obs = [on_hand, pipeline t+1, ..., pipeline t+L] (arrival slots)
        self.observation_space = spaces.Box(
            low=0, high=max_inventory, shape=(self.lead_time + 1,), dtype=np.float32,
        )

    def _get_obs(self) -> np.ndarray:
        # Freshly allocated every call (check_env rejects reused buffers).
        return np.array([self.on_hand, *self.pipeline], dtype=np.float32)

    def _get_info(self) -> dict[str, Any]:
        return {"t": self.t, "last_demand": self.last_demand, "last_lost": self.last_lost}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        # First line: seed the np_random Generator (Gymnasium contract).
        super().reset(seed=seed)
        self.t = 0
        self.on_hand = int(round(self.mu * (self.lead_time + 2)))
        self.pipeline = [0.0] * self.lead_time
        self.last_demand = 0.0
        self.last_lost = 0.0
        return self._get_obs(), self._get_info()

    def _sample_demand(self) -> float:
        if self.demand_history is not None:
            idx = int(self.np_random.integers(0, len(self.demand_history)))
            return float(self.demand_history[idx])
        return float(self.np_random.poisson(self.mu))

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        order = int(np.clip(float(np.asarray(action).item()), 0,
                            self.action_space.high.item()))

        # 1. morning receipt: the oldest pipeline slot lands
        arrived = self.pipeline.pop(0)
        self.on_hand += arrived

        # 2. demand realizes (reality), lost-sales fill
        demand = self._sample_demand()
        fill = min(self.on_hand, demand)
        lost = demand - fill
        self.on_hand -= fill
        self.last_demand = demand
        self.last_lost = lost

        # 3. the agent's order enters the pipeline (arrives after lead_time)
        self.pipeline.append(float(order))

        # 4. costs
        holding = self.costs.holding_cost_per_unit_day * self.on_hand
        ordering = self.costs.ordering_cost_fixed * (1 if order > 0 else 0)
        shortage = self.costs.stockout_cost_per_unit * lost
        reward = float(-(holding + ordering + shortage))

        self.t += 1
        terminated = False  # never an MDP-terminal state
        truncated = self.t >= self.episode_length
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def render(self) -> None:  # pragma: no cover - render_modes empty
        return None
