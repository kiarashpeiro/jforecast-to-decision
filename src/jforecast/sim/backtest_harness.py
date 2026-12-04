"""Closed-loop backtest: three policy sets against the actual held-out demand.

Protocol
--------
For every series the simulator replays ``warmup_days`` (365) **training**
days followed by the 28 scored days, under each of three policy sets:

- ``analytical`` — service-level construction (``alpha`` = 0.95),
  :mod:`jforecast.policies.policies`;
- ``optimized`` — parameters chosen by in-sample cost minimisation,
  :mod:`jforecast.policies.optimize`;
- ``heuristic`` — the no-analytics baseline: no safety stock, order a week of
  supply (:func:`jforecast.policies.build.heuristic_specs`).

Only the 28 scored days are measured. The warm-up puts each policy in the
state it produced itself, so no policy starts from free stock. The policies
are fixed before the window (they depend on training data and the forecast
only); the loop is *closed* because each policy's own orders decide what is on
hand when the next day's demand arrives.

Fairness
--------
Identical demand (the actuals), identical lead-time draws (common random
numbers keyed by series and day) and identical per-series economics for the
three sets. Differences between policy sets are therefore paired per series,
and the comparison table reports a bootstrap confidence interval of the total
cost difference over series.

Engines
-------
The event-driven SimPy engine is authoritative. With ``crosscheck`` (the
default) the same lanes are replayed on the vectorized engine and the run
aborts if any KPI differs: the engines implement one model, and this asserts
it on the real data rather than only in the unit tests.

Cost curves
-----------
``cost_curve_sample.parquet`` holds, for a class-stratified sample of series,
the *in-sample* expected cost and service of the shipped batch at a range of
safety-stock multipliers around the shipped trigger. It is descriptive
(training scenarios only) and shows the trade-off the optimiser navigated.

Artifacts (``data/processed/``): ``backtest_kpis.parquet``,
``backtest_summary.csv``, ``backtest_comparison.csv``, ``backtest_by_class.csv``,
``cost_curve_sample.parquet`` and — when ``ledger_series`` is given —
``backtest_ledger.parquet``.

Caveat
------
M5 records *sales*, not demand: a zero may be a day without demand or a day
the store was out of stock. Sales are treated as demand, which understates
shortages for every policy set alike.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

from jforecast.config import Paths
from jforecast.forecasting.crossval import allocate_sample
from jforecast.forecasting.evaluate_final import holdout_demand
from jforecast.policies.build import (
    ANALYTICAL,
    HEURISTIC,
    OPTIMIZED,
    POLICY_SETS,
    PolicyAssumptions,
    load_assumptions,
    policies_path,
    policy_specs,
)
from jforecast.policies.optimize import SAFETY_MULTIPLIERS
from jforecast.policies.policies import SS, CostParams
from jforecast.sim.model import LeadTimeSource
from jforecast.sim.simpy_backtest import simulate_simpy
from jforecast.sim.vectorized import Lanes, simulate_vectorized
from jforecast.warehouse.wide import load_history_matrix, wide_from_long

ENGINES = {"simpy": simulate_simpy, "vectorized": simulate_vectorized}
#: (candidate, reference) pairs of the comparison table
COMPARISONS: tuple[tuple[str, str], ...] = (
    (OPTIMIZED, ANALYTICAL),
    (HEURISTIC, ANALYTICAL),
    (HEURISTIC, OPTIMIZED),
)
CURVE_MULTIPLIERS: tuple[float, ...] = (
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    2.0,
    2.5,
    3.0,
    4.0,
)


@dataclass(frozen=True)
class BacktestConfig:
    """Protocol settings of one backtest run."""

    warmup_days: int = 365  # training days simulated before the scored window
    engine: str = "simpy"  # authoritative engine
    crosscheck: bool = True  # replay on the other engine and assert equality
    bootstrap_reps: int = 2000  # bootstrap resamples for the cost-difference CI
    cost_curve_sample: int = 60  # series in the in-sample cost-curve sweep
    cost_curve_multipliers: tuple[float, ...] = CURVE_MULTIPLIERS
    ledger_series: tuple[str, ...] = ()  # series whose scored-window ledger is kept

    def __post_init__(self) -> None:
        if self.engine not in ENGINES:
            raise ValueError(f"engine must be one of {tuple(ENGINES)}, got {self.engine!r}")
        if self.warmup_days < 1:
            raise ValueError("warmup_days must be >= 1")
        if self.bootstrap_reps < 100:
            raise ValueError("bootstrap_reps must be >= 100")
        if not set(SAFETY_MULTIPLIERS) <= set(self.cost_curve_multipliers):
            raise ValueError("cost_curve_multipliers must include every search-grid multiplier")


@dataclass(frozen=True)
class BacktestResult:
    kpis: pd.DataFrame  # unique_id × policy set, scored window only
    summary: pd.DataFrame  # policy_set → totals, fill rate, cycle service level
    comparison: pd.DataFrame  # paired differences with bootstrap 95 % CIs
    by_class: pd.DataFrame  # summary per Syntetos–Boylan class × policy set
    curves: pd.DataFrame  # in-sample cost curves of the sample
    out_dir: Path


# ----------------------------------------------------------------- helpers


def _series_costs(rows: pd.DataFrame, assumptions: PolicyAssumptions) -> list[CostParams]:
    lead = assumptions.lead_model
    return [
        CostParams(
            holding_cost_per_unit_day=float(r.holding_cost),
            stockout_cost_per_unit=float(r.stockout_cost),
            ordering_cost_fixed=float(r.ordering_cost),
            lead_time_days=lead.lead_time_days,
            review_period_days=lead.review_period_days,
            lead_time_stochastic=lead.lead_time_stochastic,
        )
        for r in rows.itertuples(index=False)
    ]


def concat_lanes(blocks: list[Lanes]) -> Lanes:
    """One batch of lanes out of several (policy sets run side by side)."""
    if not blocks:
        raise ValueError("no lanes to concatenate")
    return Lanes(
        **{f.name: np.concatenate([getattr(b, f.name) for b in blocks]) for f in fields(Lanes)}
    )


def select_lanes(lanes: Lanes, index: np.ndarray) -> Lanes:
    """The sub-batch of lanes at ``index`` (same series numbering)."""
    return Lanes(**{f.name: getattr(lanes, f.name)[index] for f in fields(Lanes)})


def assert_same_kpis(reference: pd.DataFrame, other: pd.DataFrame, context: str) -> None:
    """Fail loudly if two engines disagree on any KPI of any lane."""
    if list(reference.columns) != list(other.columns) or len(reference) != len(other):
        raise RuntimeError(f"engines returned different KPI shapes ({context})")
    for column in reference.columns:
        x, y = reference[column].to_numpy(), other[column].to_numpy()
        try:
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=True)
        except AssertionError as exc:
            lane = int(np.flatnonzero(~np.isclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=True))[0])
            raise RuntimeError(
                f"SimPy and vectorized engines disagree on {column!r} at lane {lane} ({context})"
            ) from exc


def _simulate(
    demand: np.ndarray,
    lanes: Lanes,
    lead_model: CostParams,
    leads: LeadTimeSource,
    measure_from: int,
    config: BacktestConfig,
    context: str,
) -> pd.DataFrame:
    kpis = ENGINES[config.engine](demand, lanes, lead_model, leads, measure_from=measure_from).kpis
    if config.crosscheck:
        other = [fn for name, fn in ENGINES.items() if name != config.engine][0]
        twin = other(demand, lanes, lead_model, leads, measure_from=measure_from).kpis
        assert_same_kpis(kpis, twin, context)
    return kpis


def bootstrap_ratio_interval(
    delta: np.ndarray,
    reference: np.ndarray,
    reps: int,
    seed: int,
) -> tuple[float, float]:
    """95 % percentile-bootstrap interval of ``Σ delta / Σ reference`` over series.

    Series are the resampling unit (they are independent lanes), so the
    interval reflects how much the *aggregate* cost difference could move if
    the population of series were different.
    """
    delta, reference = np.asarray(delta, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    n = delta.size
    if n == 0 or reference.sum() <= 0:
        raise ValueError("need series and a positive reference total")
    rng = np.random.default_rng(seed)
    stats = np.empty(reps)
    step = max(1, 4_000_000 // n)  # bounded memory per resampling batch
    for start in range(0, reps, step):
        count = min(step, reps - start)
        idx = rng.integers(0, n, size=(count, n))
        stats[start : start + count] = delta[idx].sum(axis=1) / reference[idx].sum(axis=1)
    low, high = np.quantile(stats, [0.025, 0.975])
    return float(low), float(high)


def summarize(kpis: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Totals, fill rate and cycle service level per policy set (optionally per class)."""
    keys = ["policy_set"] if by is None else [by, "policy_set"]
    out = (
        kpis.groupby(keys, sort=False, observed=True)
        .agg(
            n_series=("unique_id", "size"),
            total_cost=("total_cost", "sum"),
            holding_cost=("holding_cost", "sum"),
            ordering_cost=("ordering_cost", "sum"),
            shortage_cost=("shortage_cost", "sum"),
            units_demanded=("units_demanded", "sum"),
            units_filled=("units_filled", "sum"),
            units_lost=("units_lost", "sum"),
            n_orders=("n_orders", "sum"),
            n_cycles=("n_cycles", "sum"),
            n_stockout_cycles=("n_stockout_cycles", "sum"),
            avg_on_hand=("avg_on_hand", "mean"),
            terminal_on_hand=("terminal_on_hand", "sum"),
            terminal_pipeline=("terminal_pipeline", "sum"),
        )
        .reset_index()
    )
    out["fill_rate"] = out["units_filled"] / out["units_demanded"]
    out["cycle_service_level"] = 1.0 - out["n_stockout_cycles"] / out["n_cycles"]
    out["cost_per_unit_filled"] = out["total_cost"] / out["units_filled"]
    for name in ("holding", "ordering", "shortage"):
        out[f"{name}_share"] = out[f"{name}_cost"] / out["total_cost"]
    return out


def compare_policy_sets(kpis: pd.DataFrame, reps: int = 2000, seed: int = 7) -> pd.DataFrame:
    """Paired cost comparison of the policy sets with bootstrap 95 % CIs."""
    wide = kpis.pivot(index="unique_id", columns="policy_set", values="total_cost")
    totals = wide.sum()
    filled = kpis.groupby("policy_set")[["units_filled", "units_demanded"]].sum()
    rows = []
    for i, (candidate, reference) in enumerate(COMPARISONS):
        delta = (wide[candidate] - wide[reference]).to_numpy()
        ref = wide[reference].to_numpy()
        low, high = bootstrap_ratio_interval(delta, ref, reps, seed + i)
        rows.append(
            {
                "candidate": candidate,
                "reference": reference,
                "cost_candidate": float(totals[candidate]),
                "cost_reference": float(totals[reference]),
                "cost_difference": float(delta.sum()),
                "relative_difference": float(delta.sum() / ref.sum()),
                "relative_ci_low": low,
                "relative_ci_high": high,
                "share_series_cheaper": float((delta < 0).mean()),
                "share_series_equal": float((delta == 0).mean()),
                "fill_rate_candidate": float(
                    filled.loc[candidate, "units_filled"] / filled.loc[candidate, "units_demanded"]
                ),
                "fill_rate_reference": float(
                    filled.loc[reference, "units_filled"] / filled.loc[reference, "units_demanded"]
                ),
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- stages


def _department_lanes(rows: pd.DataFrame, assumptions: PolicyAssumptions) -> Lanes:
    """The three policy sets as one lane batch: set ``b`` occupies lanes ``b·n … b·n + n − 1``."""
    uid = rows["unique_id"].to_numpy(dtype=object)
    index = np.arange(len(uid))
    costs = _series_costs(rows, assumptions)
    lead_model = assumptions.lead_model
    blocks = [
        Lanes.from_specs(
            index,
            [
                policy_specs(rows, policy_set, lead_model, assumptions.heuristic_cover_days)[u]
                for u in uid
            ],
            costs,
        )
        for policy_set in POLICY_SETS
    ]
    return concat_lanes(blocks)


def run_backtest(
    paths: Paths,
    assumptions: PolicyAssumptions | None = None,
    config: BacktestConfig | None = None,
    seed: int = 42,
) -> BacktestResult:
    """Replay the three policy sets on the scored window; write the artifacts.

    Without ``assumptions`` the ones stored with the policy table are used, so
    the backtest replays exactly the economics and lead-time model the
    policies were built for.
    """
    config = config or BacktestConfig()
    policy_path = policies_path(paths)
    if not policy_path.exists():
        raise FileNotFoundError("policies.parquet missing — run `jforecast optimize` first")
    assumptions = assumptions or load_assumptions(paths)
    table = pd.read_parquet(policy_path).sort_values("unique_id").reset_index(drop=True)
    if table["unique_id"].duplicated().any():
        raise ValueError("duplicate series in policies.parquet — mixed runs?")

    holdout = holdout_demand(paths)
    horizon = pd.DatetimeIndex(sorted(holdout["ds"].unique()))
    lead_model = assumptions.lead_model

    frames, ledger_frames = [], []
    for dept, rows in table.groupby("dept_id", sort=True):
        rows = rows.sort_values("unique_id").reset_index(drop=True)
        uid = rows["unique_id"].to_numpy(dtype=object)
        n = len(uid)
        history = load_history_matrix(paths, unique_ids=list(uid), last_days=config.warmup_days)
        actual = wide_from_long(holdout[holdout["unique_id"].isin(uid)], "y", uid, horizon)
        demand = np.concatenate([history.mat.astype(np.float64), actual], axis=1)
        del history
        lanes = _department_lanes(rows, assumptions)
        leads = LeadTimeSource(list(uid), seed=seed, n_days=demand.shape[1])
        kpis = _simulate(
            demand, lanes, lead_model, leads, config.warmup_days, config, f"dept {dept}"
        )
        kpis = kpis.drop(columns="series")
        kpis.insert(0, "unique_id", np.tile(uid, len(POLICY_SETS)))
        kpis.insert(1, "policy_set", np.repeat(POLICY_SETS, n))
        frames.append(kpis)

        if config.ledger_series:
            # the same lanes replayed once more with the daily ledger kept
            # (only the scored window is kept, so the artifact stays small)
            local = np.flatnonzero(np.isin(uid, list(config.ledger_series)))
            if local.size:
                for block, policy_set in enumerate(POLICY_SETS):
                    sub = select_lanes(lanes, block * n + local)
                    ledger = simulate_simpy(
                        demand,
                        sub,
                        lead_model,
                        leads,
                        measure_from=config.warmup_days,
                        keep_ledger=True,
                    ).ledger
                    assert ledger is not None
                    ledger = (
                        ledger[ledger["day"] >= config.warmup_days]
                        .sort_values(["day", "lane"], ignore_index=True)
                        .drop(columns="lane")
                    )
                    if len(ledger) != local.size * len(horizon):
                        raise RuntimeError("ledger shape does not match series × scored days")
                    ledger.insert(0, "unique_id", np.tile(uid[local], len(horizon)))
                    ledger.insert(1, "policy_set", policy_set)
                    ledger["ds"] = np.repeat(horizon.to_numpy(), local.size)
                    ledger_frames.append(ledger)
        del lanes, leads, demand

    kpis = pd.concat(frames, ignore_index=True)
    dims = table[["unique_id", "dept_id", "store_id", "sb_class", "policy", "mu_forecast"]]
    kpis = kpis.merge(dims, on="unique_id", how="left", validate="many_to_one")
    demanded = kpis.groupby("unique_id")["units_demanded"].nunique()
    if int(demanded.max()) != 1:
        raise RuntimeError("policy sets saw different demand — lanes are misaligned")

    summary = summarize(kpis)
    comparison = compare_policy_sets(kpis, config.bootstrap_reps, seed)
    by_class = summarize(kpis, by="sb_class")
    curves = cost_curves(table, paths, assumptions, config, seed)

    out_dir = paths.processed
    out_dir.mkdir(parents=True, exist_ok=True)
    kpis.to_parquet(out_dir / "backtest_kpis.parquet", index=False)
    summary.to_csv(out_dir / "backtest_summary.csv", index=False)
    comparison.to_csv(out_dir / "backtest_comparison.csv", index=False)
    by_class.to_csv(out_dir / "backtest_by_class.csv", index=False)
    curves.to_parquet(out_dir / "cost_curve_sample.parquet", index=False)
    if config.ledger_series:
        pd.concat(ledger_frames, ignore_index=True).to_parquet(
            out_dir / "backtest_ledger.parquet", index=False
        )
    return BacktestResult(
        kpis=kpis,
        summary=summary,
        comparison=comparison,
        by_class=by_class,
        curves=curves,
        out_dir=out_dir,
    )


def cost_curves(
    table: pd.DataFrame,
    paths: Paths,
    assumptions: PolicyAssumptions,
    config: BacktestConfig,
    seed: int,
) -> pd.DataFrame:
    """In-sample cost/service of the shipped batch over a range of safety stocks.

    Sample: ``cost_curve_sample`` series, allocated proportionally over the
    Syntetos–Boylan classes (largest remainder) and drawn with a fixed seed.
    """
    eligible = table[table["optimizable"] & (table["mu_forecast"] > 0)]
    sizes = eligible.groupby("sb_class")["unique_id"].size().to_dict()
    allocation = allocate_sample(config.cost_curve_sample, sizes)
    rng = np.random.default_rng(seed)
    chosen: list[str] = []
    for sb_class, count in sorted(allocation.items()):
        pool = eligible.loc[eligible["sb_class"] == sb_class, "unique_id"].to_numpy()
        chosen.extend(rng.choice(pool, size=count, replace=False).tolist())
    sample = table.set_index("unique_id").loc[chosen].reset_index()

    multipliers = np.asarray(config.cost_curve_multipliers, dtype=np.float64)
    n_points = multipliers.size
    analytical = multipliers == 1.0
    lead_model = assumptions.lead_model
    frames = []
    for _, rows in sample.groupby("dept_id", sort=True):
        rows = rows.sort_values("unique_id").reset_index(drop=True)
        uid = rows["unique_id"].to_numpy(dtype=object)
        n = len(uid)
        history = load_history_matrix(
            paths, unique_ids=list(uid), last_days=assumptions.history_days
        ).mat.astype(np.float64)
        scenario = history * rows["level_ratio"].to_numpy(dtype=np.float64)[:, None]
        days = scenario.shape[1]

        base = rows["base_trigger"].to_numpy(dtype=np.float64)
        safety = rows["safety_stock_analytical"].to_numpy(dtype=np.float64)
        trigger = base[:, None] + multipliers[None, :] * safety[:, None]
        trigger[:, analytical] = rows["analytical_trigger"].to_numpy(dtype=np.float64)[:, None]
        batch = np.repeat(rows["batch"].to_numpy(dtype=np.float64)[:, None], n_points, axis=1)
        is_ss = (rows["policy"] == SS).to_numpy()
        order_up_to = np.where(is_ss[:, None], trigger + batch, 0.0)
        lanes = Lanes(
            series=np.repeat(np.arange(n), n_points),
            kind=np.repeat(rows["policy"].to_numpy(dtype=object), n_points),
            trigger=trigger.ravel(),
            batch=batch.ravel(),
            order_up_to=order_up_to.ravel(),
            holding_cost=np.repeat(rows["holding_cost"].to_numpy(dtype=np.float64), n_points),
            stockout_cost=np.repeat(rows["stockout_cost"].to_numpy(dtype=np.float64), n_points),
            ordering_cost=np.repeat(rows["ordering_cost"].to_numpy(dtype=np.float64), n_points),
            initial_on_hand=np.where(is_ss[:, None], order_up_to, trigger + batch).ravel(),
        )
        leads = LeadTimeSource(list(uid), seed=seed, n_days=2 * days)
        kpis = simulate_vectorized(
            np.concatenate([scenario, scenario], axis=1),
            lanes,
            lead_model,
            leads,
            measure_from=days,
        ).kpis
        shipped_trigger = np.repeat(rows["trigger"].to_numpy(dtype=np.float64), n_points)
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": np.repeat(uid, n_points),
                    "sb_class": np.repeat(rows["sb_class"].to_numpy(dtype=object), n_points),
                    "policy": np.repeat(rows["policy"].to_numpy(dtype=object), n_points),
                    "safety_multiplier": np.tile(multipliers, n),
                    "shipped": trigger.ravel() == shipped_trigger,
                    "trigger": trigger.ravel(),
                    "batch": batch.ravel(),
                    "order_up_to": order_up_to.ravel(),
                    "cost_day": kpis["total_cost"].to_numpy() / days,
                    "holding_day": kpis["holding_cost"].to_numpy() / days,
                    "ordering_day": kpis["ordering_cost"].to_numpy() / days,
                    "shortage_day": kpis["shortage_cost"].to_numpy() / days,
                    "fill_rate": kpis["fill_rate"].to_numpy(),
                    "cycle_service_level": kpis["cycle_service_level"].to_numpy(),
                    "avg_on_hand": kpis["avg_on_hand"].to_numpy(),
                    "n_orders": kpis["n_orders"].to_numpy(),
                }
            )
        )
    curves = pd.concat(frames, ignore_index=True)
    return curves.sort_values(["unique_id", "safety_multiplier"]).reset_index(drop=True)
