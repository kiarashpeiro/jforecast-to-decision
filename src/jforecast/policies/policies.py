"""Replenishment economics and the analytical policy construction.

Notation (Silver–Pyke–Thomas / Hillier–Lieberman conventions):

- ``mu``, ``sigma``  daily demand mean / standard deviation (i.i.d. days)
- ``P``              review period in days (1 = daily review)
- ``L``              lead time in days; deterministic, or the three-point model
                     ``{L−1, L, L+1}`` with probabilities ``{¼, ½, ¼}``
                     (mean ``L``, variance ``½``)
- ``K``              fixed cost per order placed
- ``h``              holding cost per unit per day
- ``p``              stockout cost per unit short (lost sale)
- ``z``, ``phi``, ``Phi``  standard-normal quantile / density / CDF
- ``loss(z)``        standard-normal loss function ``phi(z) − z·(1 − Phi(z))``

**Exposure window.** Reviews happen at the *end* of a day, after that day's
demand. An order placed at review ``t`` is available from the morning of day
``t + L``; the next order can be placed at review ``t + P`` and arrives at
``t + P + L``. The inventory position at review ``t`` must therefore cover
demand on days ``t + 1 … t + P + L − 1`` — that is ``P + L − 1`` days
(:attr:`CostParams.protection_days`). With stochastic lead times the exposure
demand has mean ``mu·τ`` and variance ``τ·sigma² + mu²·Var(L)``.

Two policy classes, each with an analytical construction:

- **(Q, R)** — order a fixed batch ``Q`` whenever the position is at or below
  ``R``. ``R = mu·τ + z·sigma_exp``, ``Q`` from the EOQ.
- **(s, S)** — order up to ``S`` whenever the position is at or below ``s``.
  *Normal mode*: ``s = mu·τ + z·sigma_exp``. *Empirical mode* (intermittent
  and lumpy demand, where the Normal approximation misplaces the tail): ``s``
  is the ``alpha``-quantile of the **empirical distribution of τ-day demand
  windows** over the training history, scaled by the forecast level ratio.

Both return an *analytical* expected-cost breakdown — an approximation used
to initialise the simulation-based optimisation, never reported as the
policy's cost. The simulator owns the definitive number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

QR = "QR"
SS = "SS"
KINDS = (QR, SS)

#: probabilities of lead times ``{L−1, L, L+1}``
THREE_POINT_PROBS: tuple[float, float, float] = (0.25, 0.50, 0.25)


@dataclass(frozen=True)
class CostParams:
    """Per-unit economics of one series. Validated on construction."""

    holding_cost_per_unit_day: float
    stockout_cost_per_unit: float
    ordering_cost_fixed: float
    lead_time_days: int
    review_period_days: int = 1
    lead_time_stochastic: bool = True

    def __post_init__(self) -> None:
        if not self.holding_cost_per_unit_day > 0:
            raise ValueError("holding_cost_per_unit_day must be > 0")
        if self.stockout_cost_per_unit < 0:
            raise ValueError("stockout_cost_per_unit must be >= 0")
        if self.ordering_cost_fixed < 0:
            raise ValueError("ordering_cost_fixed must be >= 0")
        if self.lead_time_days < 1:
            raise ValueError("lead_time_days must be >= 1")
        if self.review_period_days < 1:
            raise ValueError("review_period_days must be >= 1")
        if self.lead_time_stochastic and self.lead_time_days < 2:
            raise ValueError(
                "the three-point lead-time model {L−1, L, L+1} needs lead_time_days >= 2 "
                "(a lead time of 0 is not representable)"
            )

    @property
    def protection_days(self) -> int:
        """Demand days an order must cover under end-of-day review: ``P + L − 1``."""
        return self.review_period_days + self.lead_time_days - 1

    @property
    def lead_time_var(self) -> float:
        """Variance of the lead time: ``½`` for the three-point model, else 0."""
        return 0.5 if self.lead_time_stochastic else 0.0

    @property
    def max_lead_time(self) -> int:
        return self.lead_time_days + int(self.lead_time_stochastic)


def lead_time_from_uniform(uniform, costs: CostParams):
    """Lead time implied by a ``U[0, 1)`` draw; scalar in → scalar, array in → array.

    All randomness of a lead time is carried by the uniform, so two runs that
    see the same uniforms see the same lead times (common random numbers).
    """
    values = np.asarray(uniform, dtype=np.float64)
    if costs.lead_time_stochastic:
        low, mid, _ = THREE_POINT_PROBS
        step = (values >= low).astype(np.int64) + (values >= low + mid).astype(np.int64)
        lead = costs.lead_time_days - 1 + step  # {L−1, L, L+1}
    else:
        lead = np.full(values.shape, costs.lead_time_days, dtype=np.int64)
    return int(lead) if lead.ndim == 0 else lead


def exposure_moments(mu: float, sigma: float, costs: CostParams) -> tuple[float, float]:
    """Mean and standard deviation of demand over the exposure window."""
    tau = costs.protection_days
    mean = mu * tau
    var = tau * sigma**2 + mu**2 * costs.lead_time_var
    return mean, math.sqrt(max(var, 0.0))


def normal_loss(z):
    """Standard-normal loss ``loss(z) = phi(z) − z·(1 − Phi(z))``.

    Reference values (verified against the integral ``∫_z^∞ (u − z) phi(u) du``):
    ``loss(0) = 0.398942``, ``loss(0.5) = 0.197797``, ``loss(1) = 0.083315``,
    ``loss(2) = 0.008491``.
    """
    z = np.asarray(z, dtype=np.float64)
    out = stats.norm.pdf(z) - z * stats.norm.sf(z)
    return float(out) if out.ndim == 0 else out


def eoq(mu_daily: float, ordering_cost: float, holding_cost: float) -> float:
    """Economic order quantity for a daily demand rate (floored at one unit)."""
    if not holding_cost > 0:
        raise ValueError("holding_cost must be > 0")
    if mu_daily <= 0:
        return 1.0
    return max(1.0, math.sqrt(2.0 * ordering_cost * mu_daily / holding_cost))


def window_sums(history: np.ndarray, length: int) -> np.ndarray:
    """All ``n − length + 1`` window sums of a 1-D history (exact, in order)."""
    history = np.asarray(history, dtype=np.float64).ravel()
    if length < 1:
        raise ValueError("window length must be >= 1")
    if history.size < length:
        raise ValueError(f"history ({history.size} days) shorter than the window ({length})")
    running = np.concatenate([[0.0], np.cumsum(history)])
    return running[length:] - running[:-length]


@dataclass(frozen=True)
class AnalyticalPolicy:
    """Analytically constructed policy and its approximate cost breakdown."""

    kind: str  # "QR" or "SS"
    trigger: float  # R for (Q, R); s for (s, S)
    batch: float  # Q
    order_up_to: float  # S = s + Q (NaN for (Q, R))
    mode: str  # "normal" or "empirical"
    safety_stock: float
    service_level: float  # nominal α (normal) / empirical P(D_exp ≤ s)
    expected_shortage_per_cycle: float
    ordering_cost_per_day: float
    holding_cost_per_day: float
    shortage_cost_per_day: float

    @property
    def total_cost_per_day(self) -> float:
        return self.ordering_cost_per_day + self.holding_cost_per_day + self.shortage_cost_per_day


def _cost_breakdown(
    mu: float,
    batch: float,
    safety_stock: float,
    shortage_per_cycle: float,
    costs: CostParams,
) -> tuple[float, float, float]:
    cycles_per_day = mu / batch if batch > 0 else 0.0
    ordering = costs.ordering_cost_fixed * cycles_per_day
    holding = costs.holding_cost_per_unit_day * (batch / 2.0 + safety_stock)
    shortage = costs.stockout_cost_per_unit * cycles_per_day * shortage_per_cycle
    return ordering, holding, shortage


def _validate_demand(mu: float, sigma: float, alpha: float) -> None:
    if not np.isfinite(mu) or mu < 0:
        raise ValueError(f"mu must be finite and >= 0, got {mu!r}")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")


def qr_policy(
    mu_daily: float, sigma_daily: float, costs: CostParams, alpha: float = 0.95
) -> AnalyticalPolicy:
    """(Q, R): fixed EOQ batch, reorder point from the Normal exposure demand."""
    _validate_demand(mu_daily, sigma_daily, alpha)
    mean_exp, sd_exp = exposure_moments(mu_daily, sigma_daily, costs)
    z = float(stats.norm.ppf(alpha))
    batch = eoq(mu_daily, costs.ordering_cost_fixed, costs.holding_cost_per_unit_day)
    trigger = max(0.0, mean_exp + z * sd_exp)
    safety_stock = max(0.0, trigger - mean_exp)
    shortage = sd_exp * float(normal_loss(z)) if trigger > 0 else mean_exp
    ordering, holding, stockout = _cost_breakdown(mu_daily, batch, safety_stock, shortage, costs)
    return AnalyticalPolicy(
        kind=QR,
        trigger=trigger,
        batch=batch,
        order_up_to=float("nan"),
        mode="normal",
        safety_stock=safety_stock,
        service_level=alpha,
        expected_shortage_per_cycle=shortage,
        ordering_cost_per_day=ordering,
        holding_cost_per_day=holding,
        shortage_cost_per_day=stockout,
    )


def ss_policy(
    mu_daily: float,
    sigma_daily: float,
    costs: CostParams,
    alpha: float = 0.95,
    history: np.ndarray | None = None,
    level_ratio: float = 1.0,
) -> AnalyticalPolicy:
    """(s, S): order up to ``S = s + Q`` when the position is at or below ``s``.

    ``history`` (the series' training demand) switches to *empirical mode*: ``s``
    is the ``alpha``-quantile of ``level_ratio ×`` (τ-day window sums), so the
    forecast level scales the reorder point. Without a history long enough for
    at least one window, the Normal construction is used.
    """
    _validate_demand(mu_daily, sigma_daily, alpha)
    tau = costs.protection_days
    z = float(stats.norm.ppf(alpha))
    batch = eoq(mu_daily, costs.ordering_cost_fixed, costs.holding_cost_per_unit_day)

    use_empirical = history is not None and np.size(history) >= tau
    if use_empirical:
        assert history is not None
        if not np.isfinite(level_ratio) or level_ratio < 0:
            raise ValueError(f"level_ratio must be finite and >= 0, got {level_ratio!r}")
        sums = window_sums(history, tau) * level_ratio
        trigger = float(np.quantile(sums, alpha))
        service = float(np.mean(sums <= trigger)) if level_ratio > 0 else 1.0
        shortage = float(np.mean(np.maximum(sums - trigger, 0.0)))
        mode = "empirical"
    else:
        mean_exp, sd_exp = exposure_moments(mu_daily, sigma_daily, costs)
        trigger = max(0.0, mean_exp + z * sd_exp)
        service = alpha
        shortage = sd_exp * float(normal_loss(z)) if trigger > 0 else mean_exp
        mode = "normal"
    safety_stock = max(0.0, trigger - mu_daily * tau)
    ordering, holding, stockout = _cost_breakdown(mu_daily, batch, safety_stock, shortage, costs)
    return AnalyticalPolicy(
        kind=SS,
        trigger=trigger,
        batch=batch,
        order_up_to=trigger + batch,
        mode=mode,
        safety_stock=safety_stock,
        service_level=service,
        expected_shortage_per_cycle=shortage,
        ordering_cost_per_day=ordering,
        holding_cost_per_day=holding,
        shortage_cost_per_day=stockout,
    )
