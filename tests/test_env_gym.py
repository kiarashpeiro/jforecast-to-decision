"""Gymnasium env tests: check_env compliance + (s,S) policy equivalence."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from jforecast.policies.policies import CostParams
from jforecast.sim.env_gym import InventoryEnv
from jforecast.sim.simpy_backtest import PolicySpec, backtest


def test_check_env_compliance() -> None:
    env = InventoryEnv(mu=2.0, episode_length=10)
    check_env(env, skip_render_check=True)  # raises on any API violation


def test_reset_seeded_determinism() -> None:
    env = InventoryEnv(demand_history=np.array([1.0, 2.0, 3.0, 4.0]), episode_length=5)
    obs1, _ = env.reset(seed=123)
    obs2, _ = env.reset(seed=123)
    assert np.array_equal(obs1, obs2)
    # Same seed → same demand stream.
    a1 = [env.step(0)[0].sum() for _ in range(5)]
    env.reset(seed=123)
    a2 = [env.step(0)[0].sum() for _ in range(5)]
    assert a1 == a2


def test_zero_order_burns_down_inventory() -> None:
    env = InventoryEnv(demand_history=np.array([1.0] * 10), episode_length=8,
                       costs=CostParams(holding_cost_per_unit_day=0.02,
                                        stockout_cost_per_unit=1.0,
                                        ordering_cost_fixed=0.5, lead_time_days=2,
                                        lead_time_stochastic=False))
    env.reset(seed=7)
    obs, reward, terminated, truncated, _ = env.step(0)
    assert obs[0] == env.mu * 4 - 1  # initial on_hand − 1 unit of demand
    assert truncated is False and terminated is False
    # Hold costs penalize inventory; a lost sale penalizes more per unit here.
    assert reward < 0


def test_order_arrives_after_lead_time() -> None:
    costs = CostParams(holding_cost_per_unit_day=0.02, stockout_cost_per_unit=1.0,
                       ordering_cost_fixed=0.5, lead_time_days=2,
                       lead_time_stochastic=False)
    env = InventoryEnv(costs=costs, demand_history=np.array([0.0] * 10), episode_length=6)
    env.reset(seed=0)  # initial on_hand = mu*(L+2) = 8, zero demand stream
    obs, _, _, _, _ = env.step(5)  # order 5 → newest pipeline slot
    assert obs[2] == 5.0
    obs, _, _, _, _ = env.step(0)  # shifts toward arrival
    assert obs[1] == 5.0
    obs, _, _, _, _ = env.step(0)  # arrives: on_hand 8 + 5
    assert obs[0] == 13.0


def test_ss_policy_matches_simpy_engine() -> None:
    """The (s,S) heuristic in the Gym env must reproduce the SimPy engine's
    service profile on the same deterministic demand stream (same costs, L)."""
    demand = np.full(40, 2.0)
    costs = CostParams(holding_cost_per_unit_day=0.02, stockout_cost_per_unit=1.0,
                       ordering_cost_fixed=0.5, lead_time_days=2,
                       lead_time_stochastic=False)

    # Gym env with an (s,S) controller.
    env = InventoryEnv(costs=costs, demand_history=demand, episode_length=28)
    obs, _ = env.reset(seed=0)
    s, S = 5.0, 10.0
    filled_gym, demanded_gym = 0.0, 0.0
    for _ in range(28):
        position = obs[0] + obs[1:].sum()
        q = max(0.0, S - position) if position <= s else 0.0
        obs, _, _, trunc, info = env.step(q)
        demanded_gym += info["last_demand"]
        filled_gym += info["last_demand"] - info["last_lost"]
        if trunc:
            break
    gym_fill_rate = filled_gym / demanded_gym

    # SimPy engine, same demand stream and policy.
    res = backtest({"s": demand}, {"s": PolicySpec(kind="SS", s=s, S=S)}, costs=costs)
    sim_fill_rate = res.kpis.iloc[0]["fill_rate"]
    assert gym_fill_rate == pytest.approx(sim_fill_rate, abs=1e-9)
    assert gym_fill_rate == pytest.approx(1.0)
