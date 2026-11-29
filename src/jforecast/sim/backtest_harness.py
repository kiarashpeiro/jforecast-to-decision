"""Backtest harness: policies + actual holdout demand → KPI artifacts.

Runs the SimPy closed-loop backtest (Phase-5 engine) for:

1. **Optimized policies** — the per-series (Q,R)/(s,S) table built by
   :mod:`jforecast.policies.build` (forecast-driven demand rates).
2. **Heuristic baseline** — a naive "order a week of demand when below lead-time
   demand" rule, so the cost curves show exactly what the optimization buys.

Outputs (data/processed/): ``backtest_kpis.parquet`` (per series × policy),
``backtest_summary.csv`` (aggregate by policy), and
``cost_curve_sample.parquet`` (a (s,S) sweep over a sample of series for the
dashboard's cost-curve view).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from jforecast.config import Paths, PipelineConfig
from jforecast.policies.build import build_policies
from jforecast.policies.policies import CostParams
from jforecast.sim.simpy_backtest import PolicySpec, backtest


def _load_holdout_demand(paths: Paths) -> dict[str, np.ndarray]:
    """Actual demand d_1914…d_1941 per series — the closed-loop environment."""
    import duckdb

    con = duckdb.connect()
    df = con.sql(
        f"SELECT unique_id, ds, y FROM "
        f"read_parquet('{(paths.interim / 'sales_long_full.parquet').as_posix()}') "
        f"WHERE ds > (SELECT MAX(ds) FROM read_parquet("
        f"'{(paths.interim / 'sales_long.parquet').as_posix()}')) "
        f"ORDER BY unique_id, ds"
    ).df()
    con.close()
    return {
        uid: g["y"].to_numpy(dtype=np.float64)
        for uid, g in df.groupby("unique_id", sort=False)
    }


def _policies_to_specs(table: pd.DataFrame) -> dict[str, PolicySpec]:
    specs: dict[str, PolicySpec] = {}
    for rec in table.itertuples(index=False):
        if rec.policy == "SS":
            specs[rec.unique_id] = PolicySpec(kind="SS", s=rec.param_s, S=rec.param_S)
        else:
            specs[rec.unique_id] = PolicySpec(kind="QR", Q=rec.param_Q, R=rec.param_R)
    return specs


def heuristic_specs(
    demand_by_series: dict[str, np.ndarray], costs: CostParams,
) -> dict[str, PolicySpec]:
    """Naive baseline: reorder a week of demand when below lead-time demand."""
    specs = {}
    for uid, demand in demand_by_series.items():
        mu = float(demand.mean())
        s = math.ceil(mu * costs.lead_time_days)
        Q = max(1.0, round(mu * 7))
        specs[uid] = PolicySpec(kind="QR", Q=Q, R=float(s))
    return specs


def run_backtest(
    paths: Paths,
    cfg: PipelineConfig | None = None,
    seed: int = 42,
    cost_curve_sample: int = 60,
    keep_ledger: bool = False,
) -> pd.DataFrame:
    """Run optimized + baseline backtests; write KPI artifacts; return the KPI table."""
    cfg = cfg or PipelineConfig(paths=paths)
    costs = CostParams(
        holding_cost_per_unit_day=cfg.holding_cost_per_unit_day,
        stockout_cost_per_unit=cfg.stockout_cost_per_unit,
        ordering_cost_fixed=cfg.ordering_cost_fixed,
        lead_time_days=cfg.lead_time_days,
        lead_time_stochastic=cfg.lead_time_stochastic,
    )
    policy_table = build_policies(paths, cfg)
    demand = _load_holdout_demand(paths)
    demand = {k: v for k, v in demand.items() if k in policy_table["unique_id"].values}

    frames = []
    for label, specs in (
        ("optimized", _policies_to_specs(policy_table)),
        ("heuristic", heuristic_specs(demand, costs)),
    ):
        specs = {k: v for k, v in specs.items() if k in demand}
        res = backtest(demand, specs, costs, seed=seed, keep_ledger=keep_ledger)
        kpi = res.kpis.copy()
        kpi.insert(1, "policy_set", label)
        frames.append(kpi)
        if keep_ledger:
            res.ledger.assign(policy_set=label).to_parquet(
                paths.processed / f"backtest_ledger_{label}.parquet", index=False
            )
    kpis = pd.concat(frames, ignore_index=True)
    kpis = kpis.merge(
        policy_table[["unique_id", "sb_class", "mu_forecast", "unit_price"]],
        on="unique_id", how="left",
    )

    kpis.to_parquet(paths.processed / "backtest_kpis.parquet", index=False)
    summary = (
        kpis.groupby("policy_set")
        .agg(
            total_cost=("total_cost", "sum"),
            holding_cost=("holding_cost", "sum"),
            ordering_cost=("ordering_cost", "sum"),
            shortage_cost=("shortage_cost", "sum"),
            units_demanded=("units_demanded", "sum"),
            units_filled=("units_filled", "sum"),
            units_lost=("units_lost", "sum"),
            n_series=("unique_id", "count"),
        )
        .assign(fill_rate=lambda d: d["units_filled"] / d["units_demanded"],
                cost_per_unit_filled=lambda d: d["total_cost"] / d["units_filled"])
        .reset_index()
    )
    summary.to_csv(paths.processed / "backtest_summary.csv", index=False)

    _build_cost_curves(paths, demand, costs, seed, cost_curve_sample)
    return kpis


def _build_cost_curves(
    paths: Paths,
    demand: dict[str, np.ndarray],
    costs: CostParams,
    seed: int,
    n_sample: int,
    s_multipliers: tuple[float, ...] = (0.6, 0.8, 1.0, 1.2, 1.5, 2.0),
) -> None:
    """(s, S) cost curves for a deterministic sample of series (dashboard view).

    S is held at s + Q_EOQ-analogue (a week of demand), s sweeps around the
    empirical lead-time-demand quantile — the curve shows the cost/service
    trade-off the optimizer navigates.
    """
    from jforecast.policies.policies import empirical_leadtime_quantile

    rng = np.random.default_rng(seed)
    sample_uids = sorted(demand)[:n_sample]
    rows = []
    for uid in sample_uids:
        series_demand = demand[uid]
        mu = float(series_demand.mean())
        Q = max(1.0, round(mu * 7))
        s0 = empirical_leadtime_quantile(series_demand,
                                         costs.lead_time_days + 1, 0.95, rng=rng)
        for m in s_multipliers:
            s = max(1.0, m * s0)
            res = backtest(
                {uid: series_demand}, {uid: PolicySpec(kind="SS", s=s, S=s + Q)},
                costs, seed=seed,
            )
            kpi = res.kpis.iloc[0]
            rows.append({
                "unique_id": uid, "s_multiplier": m, "s": s, "S": s + Q,
                "total_cost": kpi["total_cost"], "fill_rate": kpi["fill_rate"],
                "cycle_service_level": kpi["cycle_service_level"],
                "avg_on_hand": kpi["avg_on_hand"],
            })
    curves = pd.DataFrame(rows)
    curves.to_parquet(paths.processed / "cost_curve_sample.parquet", index=False)
