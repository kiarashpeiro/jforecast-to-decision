"""Gymnasium environment tests: API compliance and ledger equality with the engines.

Contract under test (``jforecast.sim.env_gym``): one step is a *review* (the
agent sees the end-of-day inventory position and orders) followed by *the next
day* (morning receipt, demand, lost sales).
"""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from jforecast.policies.policies import CostParams
from jforecast.sim.env_gym import InventoryEnv
from jforecast.sim.model import LeadTimeSource, PolicySpec
from jforecast.sim.simpy_backtest import simulate_simpy
from jforecast.sim.vectorized import Lanes

COSTS = CostParams(
    holding_cost_per_unit_day=0.02,
    stockout_cost_per_unit=1.0,
    ordering_cost_fixed=0.5,
    lead_time_days=2,
    lead_time_stochastic=False,
)


def test_check_env_compliance() -> None:
    check_env(
        InventoryEnv(demand_history=np.array([1.0, 2.0, 3.0, 4.0]), episode_length=10),
        skip_render_check=True,
    )


def test_reset_seeding_is_deterministic_and_streams_differ() -> None:
    env = InventoryEnv(demand_history=np.arange(5.0), episode_length=6)
    obs1, _ = env.reset(seed=123)
    obs2, _ = env.reset(seed=123)
    np.testing.assert_array_equal(obs1, obs2)
    run_a = [float(env.step(0)[0].sum()) for _ in range(6)]
    env.reset(seed=123)
    run_b = [float(env.step(0)[0].sum()) for _ in range(6)]
    env.reset(seed=124)
    run_c = [float(env.step(0)[0].sum()) for _ in range(6)]
    assert run_a == run_b
    assert run_a != run_c


def test_observations_stay_inside_the_declared_space() -> None:
    env = InventoryEnv(demand_history=np.array([0.0, 3.0]), episode_length=40, max_order=9)
    obs, _ = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    rng = np.random.default_rng(0)
    for _ in range(40):
        obs, _, terminated, truncated, _ = env.step(int(rng.integers(0, 10)))
        assert env.observation_space.contains(obs)
        if terminated or truncated:
            break
    assert truncated


def test_step_is_a_review_then_a_day() -> None:
    """Day 0 has no order (the start is above s); the review after it orders."""
    env = InventoryEnv(
        costs=COSTS,
        demand_stream=np.full(10, 6.0),
        initial_inventory=10.0,
        episode_length=4,
    )
    obs, _ = env.reset(seed=0)
    assert obs.tolist() == [10.0, 0.0, 0.0]
    obs, reward, terminated, truncated, info = env.step(0)
    assert obs.tolist() == [4.0, 0.0, 0.0]  # 10 − 6, nothing in transit
    assert reward == pytest.approx(-(0.02 * 4.0))
    assert (terminated, truncated) == (False, False)
    assert (info["last_demand"], info["last_lost"]) == (6.0, 0.0)


def test_order_arrives_after_the_lead_time() -> None:
    """The order placed at a review with L = 2 lands on the second following day."""
    env = InventoryEnv(
        costs=COSTS,
        demand_stream=np.zeros(6),
        initial_inventory=8.0,
        episode_length=6,
    )
    env.reset(seed=0)
    obs, *_ = env.step(5)  # review, then day 1: one day has passed, 5 in transit
    assert obs.tolist() == [8.0, 5.0, 0.0]
    obs, *_ = env.step(0)  # day 2: the order lands
    assert obs.tolist() == [13.0, 0.0, 0.0]


def test_rewards_are_the_days_costs() -> None:
    # L = 1: an order placed at a review is there the next morning.
    env = InventoryEnv(
        costs=CostParams(
            holding_cost_per_unit_day=0.1,
            stockout_cost_per_unit=2.0,
            ordering_cost_fixed=1.0,
            lead_time_days=1,
            lead_time_stochastic=False,
        ),
        demand_stream=np.array([4.0, 10.0, 1.0]),
        initial_inventory=3.0,
        episode_length=3,
    )
    env.reset(seed=0)
    # day 1: 3 ordered (K = 1) arrive; 6 on hand, demand 4 → 2 left (h·2)
    _, reward, terminated, truncated, info = env.step(3)
    assert reward == pytest.approx(-(1.0 + 0.1 * 2.0))
    assert (info["last_lost"], terminated, truncated) == (0.0, False, False)
    # day 2: 2 on hand, demand 10 → 8 lost
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(-(8 * 2.0))
    # day 3: nothing left, demand 1 → 1 lost; episode over
    _, reward, _, truncated, _ = env.step(0)
    assert reward == pytest.approx(-2.0)
    assert truncated


def test_ss_controller_reproduces_the_simpy_ledger_exactly() -> None:
    """An (s,S) controller in the env == the same policy in the event engine.

    The stream has stockouts, so any timing mismatch would show up. The action
    taken at step ``j`` is the order placed at the review that ends day
    ``j − 1`` — exactly the engine's order on day ``j − 1``.
    """
    demand = np.full(12, 6.0)
    s, big_s = 5.0, 10.0
    env = InventoryEnv(
        costs=COSTS, demand_stream=demand, initial_inventory=big_s, episode_length=len(demand)
    )
    obs, _ = env.reset(seed=0)
    rows, actions, pipeline_seen = [], [], []
    for _ in range(len(demand)):
        position = obs[0] + obs[1:].sum()
        action = max(big_s - position, 0.0) if position <= s else 0.0
        obs, reward, _, _, info = env.step(action)
        rows.append((info["last_demand"], info["last_lost"], obs[0]))
        actions.append(action)
        pipeline_seen.append(obs[1:].sum())
        # reward = K·[order] + h·on_hand + p·lost of that day
        assert reward == pytest.approx(-(0.5 * (action > 0) + 0.02 * obs[0] + info["last_lost"]))

    spec = PolicySpec("SS", s, 0.0, big_s)
    lanes = Lanes.from_specs([0], [spec], [COSTS], initial_on_hand=[big_s])
    leads = LeadTimeSource(["x"], seed=0, n_days=len(demand))
    ledger = simulate_simpy(demand[None, :], lanes, COSTS, leads, keep_ledger=True).ledger

    np.testing.assert_allclose(np.asarray(rows), ledger[["demand", "lost", "on_hand"]].to_numpy())
    # The engine's end-of-day pipeline already contains the order placed at that
    # day's review — the agent's next action in the env.
    engine_pipeline = ledger["pipeline"].to_numpy()[:-1]
    np.testing.assert_allclose(
        np.asarray(pipeline_seen[:-1]) + np.asarray(actions[1:]), engine_pipeline
    )
    np.testing.assert_allclose(actions[0], 0.0)
    np.testing.assert_allclose(np.asarray(actions[1:]), ledger["order"].to_numpy()[:-1])
    assert ledger["lost"].sum() > 0  # the stream really stresses the policy


def test_stochastic_lead_time_is_honoured() -> None:
    costs = CostParams(
        holding_cost_per_unit_day=0.02,
        stockout_cost_per_unit=1.0,
        ordering_cost_fixed=0.5,
        lead_time_days=2,
        lead_time_stochastic=True,
    )
    arrival_days = set()
    for seed in range(40):
        env = InventoryEnv(
            costs=costs, demand_stream=np.zeros(6), initial_inventory=0.0, episode_length=6
        )
        env.reset(seed=seed)
        obs, *_ = env.step(4)
        day = 1
        while obs[0] != 4.0:
            obs, *_ = env.step(0)
            day += 1
        arrival_days.add(day)
    assert arrival_days == {1, 2, 3}  # L − 1, L and L + 1 all occur


def test_invalid_actions_and_arguments_are_rejected() -> None:
    env = InventoryEnv(demand_stream=np.ones(5), episode_length=5)
    env.reset(seed=0)
    for bad in (-1, 101, float("nan")):
        with pytest.raises(ValueError, match="action must lie"):
            env.step(bad)
    with pytest.raises(ValueError, match="either demand_history or demand_stream"):
        InventoryEnv(demand_history=np.ones(5), demand_stream=np.ones(5))
    with pytest.raises(ValueError, match="not silently replaced"):
        InventoryEnv()  # no demand given at all
    with pytest.raises(ValueError, match="finite, non-negative"):
        InventoryEnv(demand_history=np.array([1.0, np.nan]))
    with pytest.raises(ValueError, match="episode_length"):
        InventoryEnv(demand_stream=np.ones(5), episode_length=0)
    with pytest.raises(ValueError, match="initial_inventory"):
        InventoryEnv(demand_stream=np.ones(5), initial_inventory=-1.0)


def test_fractional_actions_are_truncated_never_rounded_up() -> None:
    env = InventoryEnv(
        costs=COSTS,
        demand_stream=np.zeros(5),
        initial_inventory=2.0,
        episode_length=5,
        max_order=10,
    )
    env.reset(seed=0)
    obs, *_ = env.step(2.9)
    assert obs[1] == 2.0  # 2.9 → 2 units, one day out
    env.reset(seed=0)
    obs, *_ = env.step(np.array(7))  # array-shaped action, as RL libraries send
    assert obs[1] == 7.0
    assert env.observation_space.contains(obs)
