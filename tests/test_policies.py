"""Policy tests with hand-computed values (formulas verified vs. research report)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jforecast.policies.policies import (
    CostParams,
    empirical_leadtime_quantile,
    normal_loss,
    qr_policy,
    ss_policy,
)

COSTS = CostParams(
    holding_cost_per_unit_day=0.02,
    stockout_cost_per_unit=1.0,
    ordering_cost_fixed=0.5,
    lead_time_days=4,
)


class TestNormalLoss:
    def test_reference_values(self) -> None:
        # Verified numerically against the integral ∫_z^∞ (u−z)φ(u) du.
        assert normal_loss(0.0) == pytest.approx(0.398942, abs=1e-5)
        assert normal_loss(0.5) == pytest.approx(0.197797, abs=1e-5)
        assert normal_loss(1.0) == pytest.approx(0.083315, abs=1e-5)
        assert normal_loss(2.0) == pytest.approx(0.008491, abs=1e-5)


class TestQRPolicy:
    def test_hand_computed(self) -> None:
        # mu=5/day, sigma=2/day, L=4, K=0.5, h=0.02, α=0.95
        p = qr_policy(mu_daily=5.0, sigma_daily=2.0, costs=COSTS, alpha=0.95)
        z = pytest.approx(1.644854, rel=1e-5)
        assert p.z == z
        assert pytest.approx(20.0 + 1.644854 * 4.0, rel=1e-5) == p.R  # μ_L + z·σ_L
        assert p.safety_stock == pytest.approx(1.644854 * 4.0, rel=1e-5)
        assert pytest.approx(math.sqrt(2 * 0.5 * 5 / 0.02), rel=1e-6) == p.Q  # EOQ
        loss_z = 0.103136 - 1.644854 * 0.05  # φ(z) − z·(1−Φ(z))
        assert p.fill_rate == pytest.approx(1 - (4.0 / p.Q) * loss_z, rel=1e-4)
        ordering = 0.5 * 5.0 / p.Q
        holding = 0.02 * (p.Q / 2 + p.safety_stock)
        shortage = 1.0 * loss_z * 4.0 * 5.0 / p.Q
        assert p.expected_ordering_per_day == pytest.approx(ordering, rel=1e-4)
        assert p.expected_holding_per_day == pytest.approx(holding, rel=1e-4)
        assert p.expected_shortage_per_day == pytest.approx(shortage, rel=1e-4)
        assert p.expected_cost_per_day == pytest.approx(ordering + holding + shortage, rel=1e-4)

    def test_alpha_bounds(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            qr_policy(5.0, 2.0, COSTS, alpha=1.0)

    def test_zero_demand_series(self) -> None:
        p = qr_policy(mu_daily=0.0, sigma_daily=0.0, costs=COSTS)
        assert p.Q >= 1.0  # EOQ floor: never return a zero batch
        assert p.expected_shortage_per_day == 0.0


class TestSSPolicy:
    def test_normal_mode(self) -> None:
        # mu=2, sigma=1, τ = P+L = 5 → s = 10 + z·√5
        costs = CostParams(holding_cost_per_unit_day=0.02, stockout_cost_per_unit=1.0,
                           ordering_cost_fixed=0.5, lead_time_days=4)
        p = ss_policy(mu_daily=2.0, sigma_daily=1.0, costs=costs, alpha=0.95)
        assert p.mode == "normal"
        assert p.s == pytest.approx(10.0 + 1.644854 * math.sqrt(5), rel=1e-5)
        assert pytest.approx(p.s + math.sqrt(2 * 0.5 * 2 / 0.02), rel=1e-5) == p.S

    def test_empirical_mode(self) -> None:
        history = np.array([0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0])
        p = ss_policy(
            mu_daily=history.mean(), sigma_daily=history.std(ddof=0),
            costs=COSTS, alpha=0.95, history=history, n_boot=20_000,
            rng=np.random.default_rng(42),
        )
        assert p.mode == "empirical"
        # Protection window τ = P+L = 5: sliding 5-day sums are [3,3,5,6,4,4],
        # q95 ≈ 5.85; bootstrap with 20k draws must land close.
        assert 5.0 <= p.s <= 6.5
        assert pytest.approx(p.s + math.sqrt(2 * 0.5 * 0.7 / 0.02), rel=1e-6) == p.S

    def test_history_shorter_than_protection_uses_normal(self) -> None:
        p = ss_policy(2.0, 1.0, COSTS, history=np.ones(3))
        assert p.mode == "normal"


class TestEmpiricalQuantile:
    def test_deterministic_sliding_windows(self) -> None:
        history = np.array([1.0, 2.0, 3.0, 4.0])
        # All disjoint/overlapping 2-day sums: [3, 5, 7]; q50 (bootstrap) ≈ 5.
        q = empirical_leadtime_quantile(history, 2, 0.5, n_boot=5_000,
                                        rng=np.random.default_rng(0))
        assert q == pytest.approx(5.0, abs=1.0)

    def test_short_history_raises(self) -> None:
        with pytest.raises(ValueError, match="shorter than protection window"):
            empirical_leadtime_quantile(np.ones(3), 4, 0.95)
