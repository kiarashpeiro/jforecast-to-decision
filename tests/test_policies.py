"""Policy tests against independently computed values.

Expected numbers below were worked out by hand (quantiles, square roots and
loss-function values from the standard normal table), not by re-running the
code under test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from jforecast.policies.policies import (
    QR,
    SS,
    CostParams,
    eoq,
    exposure_moments,
    lead_time_from_uniform,
    normal_loss,
    qr_policy,
    ss_policy,
    window_sums,
)
from jforecast.sim.model import PolicySpec, validate_demand
from jforecast.sim.vectorized import Lanes, simulate_vectorized

Z95 = 1.6448536  # Φ⁻¹(0.95)
LOSS_Z95 = 0.0208929  # φ(1.64485) − 1.64485·0.05 = 0.1031356 − 0.0822427

COSTS = CostParams(
    holding_cost_per_unit_day=0.02,
    stockout_cost_per_unit=1.0,
    ordering_cost_fixed=0.5,
    lead_time_days=4,
    lead_time_stochastic=False,
)


class TestCostParams:
    def test_rejects_degenerate_economics(self) -> None:
        base = dict(stockout_cost_per_unit=1.0, ordering_cost_fixed=0.5, lead_time_days=3)
        with pytest.raises(ValueError, match="holding_cost_per_unit_day"):
            CostParams(holding_cost_per_unit_day=0.0, **base)
        with pytest.raises(ValueError, match="stockout_cost_per_unit"):
            CostParams(
                holding_cost_per_unit_day=0.02,
                stockout_cost_per_unit=-1.0,
                ordering_cost_fixed=0.5,
                lead_time_days=3,
            )
        with pytest.raises(ValueError, match="lead_time_days"):
            CostParams(
                holding_cost_per_unit_day=0.02,
                stockout_cost_per_unit=1.0,
                ordering_cost_fixed=0.5,
                lead_time_days=0,
            )

    def test_stochastic_model_needs_two_days(self) -> None:
        with pytest.raises(ValueError, match="lead_time_days >= 2"):
            CostParams(
                holding_cost_per_unit_day=0.02,
                stockout_cost_per_unit=1.0,
                ordering_cost_fixed=0.5,
                lead_time_days=1,
                lead_time_stochastic=True,
            )

    @pytest.mark.parametrize(
        ("review", "lead", "expected"),
        [(1, 4, 4), (1, 1, 1), (7, 3, 9), (2, 5, 6)],
    )
    def test_protection_days_is_review_plus_lead_minus_one(self, review, lead, expected) -> None:
        costs = CostParams(
            holding_cost_per_unit_day=0.02,
            stockout_cost_per_unit=1.0,
            ordering_cost_fixed=0.5,
            lead_time_days=lead,
            review_period_days=review,
            lead_time_stochastic=False,
        )
        assert costs.protection_days == expected


class TestLeadTimeModel:
    def test_three_point_support_and_probabilities(self) -> None:
        costs = CostParams(
            holding_cost_per_unit_day=0.02,
            stockout_cost_per_unit=1.0,
            ordering_cost_fixed=0.5,
            lead_time_days=4,
        )
        uniforms = np.linspace(0.0, 1.0, 1_000_001)[:-1]
        leads = lead_time_from_uniform(uniforms, costs)
        shares = np.bincount(leads, minlength=6)[[3, 4, 5]] / len(uniforms)
        assert shares == pytest.approx([0.25, 0.5, 0.25], abs=1e-5)
        assert leads.mean() == pytest.approx(4.0, abs=1e-5)
        assert leads.var() == pytest.approx(0.5, abs=1e-4)  # E[(L−4)²] = 0.25·2
        assert leads.min() == 3 and leads.max() == 5

    def test_thresholds(self) -> None:
        costs = CostParams(
            holding_cost_per_unit_day=0.02,
            stockout_cost_per_unit=1.0,
            ordering_cost_fixed=0.5,
            lead_time_days=4,
        )
        assert lead_time_from_uniform(0.2499, costs) == 3
        assert lead_time_from_uniform(0.25, costs) == 4
        assert lead_time_from_uniform(0.7499, costs) == 4
        assert lead_time_from_uniform(0.75, costs) == 5

    def test_deterministic_ignores_the_draw(self) -> None:
        costs = CostParams(
            holding_cost_per_unit_day=0.02,
            stockout_cost_per_unit=1.0,
            ordering_cost_fixed=0.5,
            lead_time_days=1,
            lead_time_stochastic=False,
        )
        assert lead_time_from_uniform(0.999, costs) == 1


class TestExposureMoments:
    def test_deterministic_lead(self) -> None:
        # τ = 4 days: mean 4·5, sd √4·2 = 4
        assert exposure_moments(5.0, 2.0, COSTS) == pytest.approx((20.0, 4.0))

    def test_stochastic_lead_adds_mu_squared_var_l(self) -> None:
        costs = CostParams(
            holding_cost_per_unit_day=0.02,
            stockout_cost_per_unit=1.0,
            ordering_cost_fixed=0.5,
            lead_time_days=4,
            lead_time_stochastic=True,
        )
        mean, sd = exposure_moments(5.0, 2.0, costs)
        assert mean == pytest.approx(20.0)
        assert sd == pytest.approx(math.sqrt(4 * 4 + 25 * 0.5))  # 5.3385


class TestPrimitives:
    @pytest.mark.parametrize(
        ("z", "expected"),
        [(0.0, 0.398942), (0.5, 0.197797), (1.0, 0.083315), (1.5, 0.029307), (2.0, 0.008491)],
    )
    def test_normal_loss_table_values(self, z, expected) -> None:
        assert normal_loss(z) == pytest.approx(expected, abs=1e-6)

    def test_normal_loss_equals_its_integral(self) -> None:
        grid = np.linspace(-6, 12, 400_001)
        integral = np.trapezoid(
            np.maximum(grid - 0.7, 0.0) * np.exp(-(grid**2) / 2) / math.sqrt(2 * math.pi), grid
        )
        assert normal_loss(0.7) == pytest.approx(integral, abs=1e-8)

    def test_eoq(self) -> None:
        assert eoq(5.0, 0.5, 0.02) == pytest.approx(math.sqrt(250.0))  # 15.8113883
        assert eoq(0.0, 0.5, 0.02) == 1.0  # floor: never a zero batch
        assert eoq(0.001, 0.5, 0.02) == 1.0
        with pytest.raises(ValueError):
            eoq(5.0, 0.5, 0.0)

    def test_window_sums_are_exact_and_ordered(self) -> None:
        assert window_sums(np.array([1.0, 2.0, 3.0, 4.0]), 2).tolist() == [3.0, 5.0, 7.0]
        assert window_sums(np.array([1.0, 2.0, 3.0, 4.0]), 4).tolist() == [10.0]
        assert window_sums(np.array([1.0, 2.0, 3.0]), 1).tolist() == [1.0, 2.0, 3.0]
        with pytest.raises(ValueError, match="shorter than the window"):
            window_sums(np.ones(3), 4)


class TestQRPolicy:
    def test_hand_computed(self) -> None:
        policy = qr_policy(mu_daily=5.0, sigma_daily=2.0, costs=COSTS, alpha=0.95)
        assert policy.kind == QR
        assert policy.trigger == pytest.approx(20.0 + Z95 * 4.0, rel=1e-6)  # 26.5794
        assert policy.safety_stock == pytest.approx(Z95 * 4.0, rel=1e-6)
        assert policy.batch == pytest.approx(15.8113883, rel=1e-6)
        assert policy.service_level == 0.95
        assert policy.expected_shortage_per_cycle == pytest.approx(4.0 * LOSS_Z95, rel=1e-5)
        assert policy.ordering_cost_per_day == pytest.approx(0.1581139, rel=1e-5)
        assert policy.holding_cost_per_day == pytest.approx(0.2897022, rel=1e-5)
        # (μ/Q)·(σ_exp·loss) = 0.3162278 × 0.0835718 = 0.0264277
        assert policy.shortage_cost_per_day == pytest.approx(0.0264277, rel=1e-5)
        assert policy.total_cost_per_day == pytest.approx(
            0.1581139 + 0.2897022 + 0.0264277, rel=1e-5
        )
        assert np.isnan(policy.order_up_to)

    def test_reorder_point_is_floored_at_zero(self) -> None:
        low_volume = CostParams(
            holding_cost_per_unit_day=0.02,
            stockout_cost_per_unit=1.0,
            ordering_cost_fixed=0.5,
            lead_time_days=4,
            lead_time_stochastic=False,
        )
        policy = qr_policy(0.05, 0.1, low_volume, alpha=0.01)  # 0.2 − 2.3263·0.2 < 0
        assert policy.trigger == 0.0
        assert policy.safety_stock == 0.0
        spec = PolicySpec(kind=QR, trigger=policy.trigger, batch=policy.batch)
        assert spec.trigger >= 0  # never orders nothing forever

    def test_zero_demand(self) -> None:
        policy = qr_policy(0.0, 0.0, COSTS)
        assert policy.batch == 1.0 and policy.trigger == 0.0
        assert policy.ordering_cost_per_day == policy.shortage_cost_per_day == 0.0

    @pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, float("nan")])
    def test_rejects_invalid_alpha(self, bad) -> None:
        with pytest.raises(ValueError, match="alpha"):
            qr_policy(5.0, 2.0, COSTS, alpha=bad)

    def test_rejects_invalid_demand(self) -> None:
        with pytest.raises(ValueError, match="mu"):
            qr_policy(float("nan"), 2.0, COSTS)
        with pytest.raises(ValueError, match="sigma"):
            qr_policy(5.0, -1.0, COSTS)


class TestSSPolicy:
    def test_normal_mode_hand_computed(self) -> None:
        policy = ss_policy(mu_daily=2.0, sigma_daily=1.0, costs=COSTS, alpha=0.95)
        assert (policy.kind, policy.mode) == (SS, "normal")
        assert policy.trigger == pytest.approx(8.0 + Z95 * 2.0, rel=1e-6)  # 11.2897
        assert policy.batch == pytest.approx(10.0)  # √(2·0.5·2/0.02) = √100
        assert policy.order_up_to == pytest.approx(11.2897 + 10.0, rel=1e-6)

    def test_empirical_mode_uses_every_window(self) -> None:
        history = np.array([0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0])
        # τ = 4-day windows: [3, 3, 3, 5, 4, 4, 4]; sorted [3, 3, 3, 4, 4, 4, 5];
        # the 0.95-quantile (linear, index 0.95·6 = 5.7) is 4 + 0.7·(5 − 4) = 4.7.
        policy = ss_policy(0.7, 1.0, COSTS, alpha=0.95, history=history)
        assert policy.mode == "empirical"
        assert policy.trigger == pytest.approx(4.7)
        assert policy.order_up_to == pytest.approx(4.7 + policy.batch)
        # shortage per exposure = mean(max(W − 4.7, 0)) = 0.3 / 7
        assert policy.expected_shortage_per_cycle == pytest.approx(0.3 / 7)
        # the *empirical* service level is the observed frequency 6/7, not α
        assert policy.service_level == pytest.approx(6 / 7)

    def test_empirical_quantile_is_deterministic(self) -> None:
        rng = np.random.default_rng(0)
        history = rng.poisson(0.6, size=600).astype(float)
        first = ss_policy(0.6, 1.0, COSTS, history=history)
        second = ss_policy(0.6, 1.0, COSTS, history=history)
        assert first.trigger == second.trigger  # no Monte-Carlo noise, no seed

    def test_forecast_level_scales_the_reorder_point(self) -> None:
        history = np.array([0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0])
        base = ss_policy(0.7, 1.0, COSTS, history=history)
        doubled = ss_policy(1.4, 1.0, COSTS, history=history, level_ratio=2.0)
        assert doubled.trigger == pytest.approx(2 * base.trigger)
        assert doubled.expected_shortage_per_cycle == pytest.approx(
            2 * base.expected_shortage_per_cycle
        )
        zero = ss_policy(0.0, 1.0, COSTS, history=history, level_ratio=0.0)
        assert zero.trigger == 0.0 and zero.service_level == 1.0

    def test_short_history_falls_back_to_normal(self) -> None:
        policy = ss_policy(2.0, 1.0, COSTS, history=np.ones(3))
        assert policy.mode == "normal"

    def test_rejects_bad_level_ratio(self) -> None:
        with pytest.raises(ValueError, match="level_ratio"):
            ss_policy(1.0, 1.0, COSTS, history=np.ones(20), level_ratio=float("nan"))


class TestPolicySpecValidation:
    def test_zero_batch_is_rejected(self) -> None:
        # Q = 0 would pay K on every review while ordering nothing.
        with pytest.raises(ValueError, match="batch Q > 0"):
            PolicySpec(kind=QR, trigger=5.0, batch=0.0)

    def test_s_above_s_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="S >= s"):
            PolicySpec(kind=SS, trigger=8.0, order_up_to=5.0)

    def test_unknown_kind_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="kind must be one of"):
            PolicySpec(kind="BASE_STOCK", trigger=1.0)

    def test_negative_or_non_finite_trigger_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="trigger"):
            PolicySpec(kind=QR, trigger=-1.0, batch=2.0)
        with pytest.raises(ValueError, match="trigger"):
            PolicySpec(kind=QR, trigger=float("nan"), batch=2.0)

    def test_order_quantity_rule(self) -> None:
        spec = PolicySpec(kind=SS, trigger=5.0, order_up_to=10.0)
        assert spec.order_quantity(5.0) == 5.0  # at the trigger → order
        assert spec.order_quantity(7.5) == 0.0  # above → nothing
        fixed = PolicySpec(kind=QR, trigger=4.0, batch=6.0)
        assert fixed.order_quantity(3.9) == 6.0
        assert fixed.order_quantity(4.1) == 0.0


class TestDemandValidation:
    def test_rejects_empty_nan_and_negative(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            validate_demand(np.array([]))
        with pytest.raises(ValueError, match="NaN or infinite"):
            validate_demand(np.array([1.0, np.nan]))
        with pytest.raises(ValueError, match="negative"):
            validate_demand(np.array([1.0, -0.5]))

    def test_accepts_non_negative_vectors(self) -> None:
        assert validate_demand([0.0, 2.0, 3.0]).tolist() == [0.0, 2.0, 3.0]


class TestLongHorizonService:
    """Same α → comparable realised cycle service for both policy classes."""

    @staticmethod
    def _realised(kind: str, stochastic_lead: bool, seed: int = 3) -> float:
        costs = CostParams(
            holding_cost_per_unit_day=0.02,
            stockout_cost_per_unit=1.0,
            ordering_cost_fixed=0.5,
            lead_time_days=3,
            lead_time_stochastic=stochastic_lead,
        )
        mu, sigma, alpha = 5.0, 2.0, 0.95
        policy = (
            qr_policy(mu, sigma, costs, alpha) if kind == QR else ss_policy(mu, sigma, costs, alpha)
        )
        spec = (
            PolicySpec(kind=QR, trigger=policy.trigger, batch=policy.batch)
            if kind == QR
            else PolicySpec(kind=SS, trigger=policy.trigger, order_up_to=policy.order_up_to)
        )
        horizon, warm = 60_000, 2_000
        demand = np.random.default_rng(seed).normal(mu, sigma, size=(1, horizon)).clip(min=0)
        lanes = Lanes.from_specs([0], [spec], [costs])
        from jforecast.sim.model import LeadTimeSource

        leads = LeadTimeSource(["x"], seed=0, n_days=horizon)
        kpis = simulate_vectorized(demand, lanes, costs, leads, measure_from=warm).kpis
        return float(kpis["cycle_service_level"].iloc[0])

    @pytest.mark.parametrize("stochastic_lead", [False, True])
    def test_service_is_met_and_consistent_across_classes(self, stochastic_lead) -> None:
        csl_qr = self._realised(QR, stochastic_lead)
        csl_ss = self._realised(SS, stochastic_lead)
        # End-of-day review means the position is at or below the trigger when
        # the order is placed, so realised service sits at or above the nominal
        # α — but never below it, and never wildly above.
        for csl in (csl_qr, csl_ss):
            assert 0.95 - 0.005 <= csl <= 0.95 + 0.06, csl
        assert abs(csl_qr - csl_ss) <= 0.03
