"""Replenishment policies: (Q,R) continuous review and (s,S) periodic review.

Notation (Silver–Pyke–Peterson / Hillier–Lieberman conventions; see
docs/METHODOLOGY.md §2 for the derivation and citations):

- ``mu``, ``sigma``   daily demand mean / std (i.i.d. days)
- ``L``               lead time in days (deterministic here; stochastic in the
                      Phase-5 simulator)
- ``P``               review period in days (1 = daily review)
- ``K``               fixed cost per order
- ``h``               holding cost per unit per day
- ``p``               stockout cost per unit short
- ``z``, ``Phi``      standard-normal quantile / CDF
- ``Lz``              standard-normal *loss* function ``L(z) = φ(z) − z·(1−Φ(z))``
                      (deliberately distinct from lead time ``L``)

Two constructions, chosen by demand character (Syntetos–Boylan class from the
warehouse):

- **(Q, R)** — dense demand (``smooth``/``erratic``): Normal lead-time-demand
  approximation, EOQ batch, service-level target α (Type I) with the Type II
  (fill-rate) approximation reported alongside.
- **(s, S)** — intermittent/lumpy demand: Normal formulas break down on
  zero-inflated series, so ``s`` comes from the **empirical distribution of
  (P+L)-day demand windows** over the training history; ``S = s + Q`` with an
  EOQ-style batch.

Both return an analytical expected-cost breakdown. The Phase-5 simulator
refines/validates these numbers under closed-loop dynamics — the analytical
figures are the starting point, never the final word.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class CostParams:
    """Per-unit economics (defaults = repo-wide PipelineConfig values)."""

    holding_cost_per_unit_day: float
    stockout_cost_per_unit: float
    ordering_cost_fixed: float
    lead_time_days: int
    review_period_days: int = 1
    lead_time_stochastic: bool = True


@dataclass(frozen=True)
class QRPolicy:
    """Continuous-review (Q, R) policy with analytical cost/service profile."""

    Q: float
    R: float
    z: float
    safety_stock: float
    cycle_service_level: float
    fill_rate: float
    expected_cost_per_day: float
    expected_holding_per_day: float
    expected_ordering_per_day: float
    expected_shortage_per_day: float


@dataclass(frozen=True)
class SSPolicy:
    """Periodic-review (s, S) policy with analytical cost/service profile."""

    s: float
    S: float
    z: float
    safety_stock: float
    cycle_service_level: float
    expected_cost_per_day: float
    expected_holding_per_day: float
    expected_ordering_per_day: float
    expected_shortage_per_day: float
    mode: str  # 'normal' or 'empirical'


def normal_loss(z: float | np.ndarray) -> float | np.ndarray:
    """Standard-normal loss function ``L(z) = φ(z) − z·(1 − Φ(z))``.

    Verified reference values: L(0) = 0.398942, L(0.5) = 0.197797,
    L(1.0) = 0.083315, L(2.0) = 0.008491.
    """
    z = np.asarray(z, dtype=np.float64)
    out = stats.norm.pdf(z) - z * stats.norm.sf(z)
    return float(out) if out.ndim == 0 else out


def _eoq(mu_daily: float, K: float, h: float) -> float:
    """Economic order quantity with daily demand and daily holding cost."""
    if mu_daily <= 0:
        return 1.0
    return max(1.0, math.sqrt(2.0 * K * mu_daily / h))


def qr_policy(
    mu_daily: float,
    sigma_daily: float,
    costs: CostParams,
    alpha: float = 0.95,
) -> QRPolicy:
    """(Q, R) under Normal lead-time demand.

    ``R = μ_L + z·σ_L`` with ``μ_L = μ·L``, ``σ_L = σ·√L``; ``Q`` from EOQ.
    Fill rate (Type II) uses ``β ≈ 1 − (σ_L/Q)·L(z)``.
    """
    if alpha <= 0 or alpha >= 1:
        raise ValueError("alpha must be in (0, 1)")
    if sigma_daily < 0 or mu_daily < 0:
        raise ValueError("mu/sigma must be non-negative")
    lead = costs.lead_time_days
    mu_L = mu_daily * lead
    sigma_L = sigma_daily * math.sqrt(lead)
    z = float(stats.norm.ppf(alpha))
    Q = _eoq(mu_daily, costs.ordering_cost_fixed, costs.holding_cost_per_unit_day)
    R = mu_L + z * sigma_L
    safety_stock = z * sigma_L

    loss_z = float(normal_loss(z))
    fill_rate = 1.0 - (sigma_L / Q) * loss_z if Q > 0 else 0.0
    fill_rate = min(max(fill_rate, 0.0), 1.0)

    ordering = costs.ordering_cost_fixed * mu_daily / Q
    holding = costs.holding_cost_per_unit_day * (Q / 2.0 + safety_stock)
    shortage = costs.stockout_cost_per_unit * loss_z * sigma_L * mu_daily / Q
    return QRPolicy(
        Q=Q, R=R, z=z, safety_stock=safety_stock,
        cycle_service_level=alpha, fill_rate=fill_rate,
        expected_cost_per_day=ordering + holding + shortage,
        expected_holding_per_day=holding,
        expected_ordering_per_day=ordering,
        expected_shortage_per_day=shortage,
    )


def ss_policy(
    mu_daily: float,
    sigma_daily: float,
    costs: CostParams,
    alpha: float = 0.95,
    history: np.ndarray | None = None,
    n_boot: int = 200,
    rng: np.random.Generator | None = None,
) -> SSPolicy:
    """(s, S) under daily review (P = 1).

    Protection window ``τ = P + L``. Normal mode: ``s = μ_τ + z·σ_τ``.
    Empirical mode (used for intermittent/lumpy series): ``s`` = α-quantile of
    sliding ``τ``-day demand windows over ``history`` — no distributional
    assumption on zero-inflated demand. ``S = s + Q`` (EOQ batch).
    """
    if alpha <= 0 or alpha >= 1:
        raise ValueError("alpha must be in (0, 1)")
    tau = costs.review_period_days + costs.lead_time_days
    z = float(stats.norm.ppf(alpha))
    Q = _eoq(mu_daily, costs.ordering_cost_fixed, costs.holding_cost_per_unit_day)

    use_empirical = history is not None and len(history) >= tau
    if use_empirical:
        s = float(empirical_leadtime_quantile(np.asarray(history), tau, alpha, n_boot, rng))
        mode = "empirical"
        mu_tau = mu_daily * tau
        safety_stock = max(0.0, s - mu_tau)
    else:
        mu_tau = mu_daily * tau
        sigma_tau = sigma_daily * math.sqrt(tau)
        s = mu_tau + z * sigma_tau
        safety_stock = z * sigma_tau
        mode = "normal"

    ordering = costs.ordering_cost_fixed * mu_daily / Q
    holding = costs.holding_cost_per_unit_day * (Q / 2.0 + safety_stock)
    # Analytical shortage under (s,S): use the same tail logic as (Q,R) with
    # protection-window demand; the simulator owns the definitive number.
    sigma_tau = sigma_daily * math.sqrt(tau)
    loss_z = float(normal_loss(z))
    shortage = costs.stockout_cost_per_unit * loss_z * sigma_tau * mu_daily / Q
    return SSPolicy(
        s=s, S=s + Q, z=z, safety_stock=safety_stock,
        cycle_service_level=alpha,
        expected_cost_per_day=ordering + holding + shortage,
        expected_holding_per_day=holding,
        expected_ordering_per_day=ordering,
        expected_shortage_per_day=shortage,
        mode=mode,
    )


def empirical_leadtime_quantile(
    history: np.ndarray,
    tau: int,
    alpha: float,
    n_boot: int = 200,
    rng: np.random.Generator | None = None,
) -> float:
    """α-quantile of ``τ``-day demand totals, bootstrap over the training history.

    Willemain-style block bootstrap: resample ``τ``-day windows (with
    replacement), sum each window, take the empirical α-quantile. For very
    short histories, falls back to all disjoint windows.
    """
    rng = rng or np.random.default_rng(42)
    history = np.asarray(history, dtype=np.float64)
    n = len(history)
    if n < tau:
        raise ValueError(f"history ({n}) shorter than protection window ({tau})")
    n_windows = min(n_boot, max(1, n - tau + 1))
    starts = rng.integers(0, n - tau + 1, size=n_windows)
    totals = np.fromiter(
        (history[s : s + tau].sum() for s in starts), dtype=np.float64, count=n_windows
    )
    return float(np.quantile(totals, alpha))
