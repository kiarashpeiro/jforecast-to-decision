"""Export pipeline artifacts to JSON snapshots for the dashboard seed.

The dashboard is a *reader*: it never recomputes. This module writes compact,
deterministic JSON files under ``dashboard/seed/`` that
``dashboard/scripts/seed.mjs`` loads into Prisma/SQLite.

What is exported — and what deliberately is not:

- **aggregates** of every stage (WRMSSE scoreboard, per-store WAPE, backtest
  summary / comparison / by class, policy summary by demand class);
- **small deterministic samples** for the exploratory views: a dozen series
  with their forecast-vs-actual window, a class-stratified slice of the
  policy table, the cost-curve sample and the scored-window ledger.

M5's licence does not permit redistributing the data, so no raw sales table
is exported — only aggregates and a handful of illustrative series.

Keys are camelCase so the seed script maps them onto Prisma fields 1:1;
``NaN`` becomes ``null``.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jforecast.config import Paths
from jforecast.forecasting.crossval import allocate_sample
from jforecast.forecasting.evaluate_final import (
    ENSEMBLE,
    holdout_demand,
    load_final_forecasts,
    model_columns,
)
from jforecast.policies.build import POLICY_SETS, load_assumptions, policies_path
from jforecast.policies.optimize import BATCH_MULTIPLIERS, SAFETY_MULTIPLIERS
from jforecast.warehouse.wide import load_history_matrix

SEED_DIRNAME = "dashboard/seed"
POLICY_FIELDS = (
    "unique_id",
    "dept_id",
    "store_id",
    "sb_class",
    "policy",
    "mu_forecast",
    "mu_history",
    "sigma_history",
    "unit_price",
    "price_imputed",
    "holding_cost",
    "stockout_cost",
    "ordering_cost",
    "base_trigger",
    "safety_stock_analytical",
    "analytical_trigger",
    "analytical_batch",
    "trigger",
    "batch",
    "order_up_to",
    "safety_multiplier",
    "batch_multiplier",
    "cost_day_analytical",
    "cost_day_optimized",
    "in_sample_improvement",
    "switched",
    "at_upper_bound",
    "fill_rate_analytical",
    "fill_rate_optimized",
    "cycle_service_analytical",
    "cycle_service_optimized",
    "optimizable",
)
BACKTEST_KPIS = (
    "total_cost",
    "holding_cost",
    "ordering_cost",
    "shortage_cost",
    "units_lost",
    "fill_rate",
    "cycle_service_level",
    "avg_on_hand",
    "n_orders",
)
CURVE_FIELDS = (
    "unique_id",
    "sb_class",
    "policy",
    "safety_multiplier",
    "shipped",
    "trigger",
    "batch",
    "order_up_to",
    "cost_day",
    "holding_day",
    "ordering_day",
    "shortage_day",
    "fill_rate",
    "cycle_service_level",
    "avg_on_hand",
)
LEDGER_FIELDS = ("on_hand", "pipeline", "order", "lost")


@dataclass(frozen=True)
class ExportConfig:
    """How much the seed carries (samples are small on purpose — the repo ships them)."""

    n_snapshots: int = 12  # forecast-vs-actual series
    history_days: int = 90  # training days shown before the scored window
    n_policy_rows: int = 300  # rows of the policy explorer
    point_column: str = ENSEMBLE  # the point forecast the dashboard features
    seed: int = 7


def _camel(name: str) -> str:
    parts = re.split(r"_+", name)
    return parts[0].lower() + "".join(p[:1].upper() + p[1:] for p in parts[1:])


def _clean(value):
    """Plain Python, rounded, ``None`` for missing numbers."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return float(round(value, 10)) if np.isfinite(value) else None
    return value


def _rounded(values) -> list:
    return [_clean(value) for value in np.asarray(values, dtype=np.float64)]


def _iso_dates(values) -> list[str]:
    return [str(np.datetime64(value, "D")) for value in values]


def records(frame: pd.DataFrame) -> list[dict]:
    """Rows as dicts with camelCase keys."""
    return [
        {_camel(name): _clean(value) for name, value in zip(frame.columns, row, strict=True)}
        for row in frame.itertuples(index=False)
    ]


def _write(out: Path, name: str, payload) -> None:
    (out / name).write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )


def _read_csv(paths: Paths, name: str) -> pd.DataFrame:
    path = paths.processed / name
    if not path.exists():
        raise FileNotFoundError(f"{name} missing from data/processed — run the pipeline first")
    return pd.read_csv(path)


def _stratified(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Class-stratified sample of rows (largest-remainder allocation over ``sb_class``)."""
    n = min(n, len(frame))
    allocation = allocate_sample(n, frame["sb_class"].value_counts().to_dict())
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for sb_class, count in sorted(allocation.items()):
        pool = frame.index[frame["sb_class"] == sb_class].to_numpy()
        chosen.extend(rng.choice(pool, size=count, replace=False).tolist())
    return frame.loc[sorted(chosen)]


def _policy_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Policy statistics per Syntetos–Boylan class × policy class."""
    rows = []
    for (sb_class, kind), group in table.groupby(["sb_class", "policy"], sort=True):
        switched = group["switched"]
        base = float(group["cost_day_analytical"].sum())
        rows.append(
            {
                "sb_class": sb_class,
                "policy": kind,
                "n_series": len(group),
                "n_optimizable": int(group["optimizable"].sum()),
                "n_switched": int(switched.sum()),
                "n_at_upper_bound": int(group["at_upper_bound"].sum()),
                "mean_safety_multiplier": (
                    float(group.loc[switched, "safety_multiplier"].mean())
                    if switched.any()
                    else np.nan
                ),
                "mean_batch_multiplier": (
                    float(group.loc[switched, "batch_multiplier"].mean())
                    if switched.any()
                    else np.nan
                ),
                "cost_day_analytical": base,
                "cost_day_optimized": float(group["cost_day_optimized"].sum()),
                "in_sample_improvement": (
                    float(1.0 - group["cost_day_optimized"].sum() / base) if base > 0 else np.nan
                ),
                "mean_fill_rate_analytical": float(group["fill_rate_analytical"].mean()),
                "mean_fill_rate_optimized": float(group["fill_rate_optimized"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _policy_rows(paths: Paths, table: pd.DataFrame, config: ExportConfig) -> list[dict]:
    """Stratified slice of the policy table, each row with its backtest KPIs."""
    sample = _stratified(table, config.n_policy_rows, config.seed)
    kpis = pd.read_parquet(paths.processed / "backtest_kpis.parquet")
    groups = {uid: g.set_index("policy_set") for uid, g in kpis.groupby("unique_id")}
    rows = records(sample[list(POLICY_FIELDS)])
    for row in rows:
        group = groups[row["uniqueId"]]
        row["backtest"] = {
            policy_set: {_camel(kpi): _clean(group.loc[policy_set, kpi]) for kpi in BACKTEST_KPIS}
            for policy_set in POLICY_SETS
        }
    return rows


def _snapshots(
    paths: Paths, table: pd.DataFrame, holdout: pd.DataFrame, config: ExportConfig
) -> list[dict]:
    """Forecast vs actual: the highest-volume series plus a class-stratified sample."""
    per_series = pd.read_parquet(paths.processed / "per_series_metrics.parquet")
    point = per_series[per_series["model"] == config.point_column]
    if point.empty:
        raise ValueError(f"per_series_metrics.parquet has no rows for {config.point_column!r}")
    candidates = point[point["horizon_units"] > 0].merge(
        table[["unique_id", "sb_class"]], on="unique_id", how="inner"
    )
    n_top = config.n_snapshots // 2
    top = candidates.nlargest(n_top, "horizon_units")
    rest = _stratified(candidates.drop(top.index), config.n_snapshots - len(top), config.seed)
    picks = pd.concat([top, rest]).drop_duplicates("unique_id")

    fcst = load_final_forecasts(paths)
    columns = model_columns(fcst)
    if config.point_column not in fcst.columns:
        fcst[config.point_column] = fcst[columns].mean(axis=1)
    models = [*columns, config.point_column]
    wide_wape = per_series.pivot(index="unique_id", columns="model", values="wape")

    scored = pd.DatetimeIndex(sorted(holdout["ds"].unique()))
    actual = holdout.pivot(index="unique_id", columns="ds", values="y")
    chosen = picks["unique_id"].tolist()
    history = load_history_matrix(paths, unique_ids=chosen, last_days=config.history_days)
    history_row = {uid: i for i, uid in enumerate(history.unique_ids)}
    ledger_path = paths.processed / "backtest_ledger.parquet"
    ledger = pd.read_parquet(ledger_path) if ledger_path.exists() else None

    snapshots = []
    for rec in picks.to_dict("records"):
        uid = rec["unique_id"]
        frame = fcst[fcst["unique_id"] == uid].set_index("ds")
        entry = {
            "uniqueId": uid,
            "itemId": rec["item_id"],
            "deptId": rec["dept_id"],
            "catId": rec["cat_id"],
            "storeId": rec["store_id"],
            "stateId": rec["state_id"],
            "sbClass": rec["sb_class"],
            "horizonUnits": _clean(float(rec["horizon_units"])),
            "absError": _clean(float(rec["abs_error"])),
            "modelWape": {name: _clean(float(value)) for name, value in wide_wape.loc[uid].items()},
            "historyDates": _iso_dates(history.days),
            "history": _rounded(history.mat[history_row[uid]]),
            "dates": _iso_dates(scored),
            "actual": _rounded(actual.loc[uid].to_numpy(dtype=np.float64)),
            "models": {name: _rounded(frame[name].to_numpy()) for name in models},
            "pointColumn": config.point_column,
        }
        if ledger is not None:
            entry["ledger"] = []
            for policy_set in POLICY_SETS:
                rows = ledger[(ledger["unique_id"] == uid) & (ledger["policy_set"] == policy_set)]
                entry["ledger"].append(
                    {
                        "policySet": policy_set,
                        **{_camel(name): _rounded(rows[name].to_numpy()) for name in LEDGER_FIELDS},
                    }
                )
        snapshots.append(entry)
    return snapshots


def export_dashboard(paths: Paths, config: ExportConfig | None = None) -> Path:
    """Write every seed JSON; returns the seed directory."""
    config = config or ExportConfig()
    out = paths.root / SEED_DIRNAME
    out.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(policies_path(paths)).sort_values("unique_id").reset_index(drop=True)
    holdout = holdout_demand(paths)
    scored = pd.DatetimeIndex(sorted(holdout["ds"].unique()))

    # 1. forecast scoreboard (official protocol, validation round)
    wrmsse = _read_csv(paths, "wrmsse_by_model.csv")
    level_columns = [c for c in wrmsse.columns if c.startswith("Level")]
    wrmsse["levels"] = [_rounded(row) for row in wrmsse[level_columns].to_numpy(dtype=np.float64)]
    _write(out, "wrmsse.json", records(wrmsse.drop(columns=level_columns)))
    _write(out, "store_wape.json", records(_read_csv(paths, "final_wape_by_store.csv")))

    # 2. closed-loop backtest
    for source, target in (
        ("backtest_summary.csv", "backtest_summary.json"),
        ("backtest_comparison.csv", "backtest_comparison.json"),
        ("backtest_by_class.csv", "backtest_by_class.json"),
    ):
        _write(out, target, records(_read_csv(paths, source)))

    # 3. policies
    _write(out, "policy_summary.json", records(_policy_summary(table)))
    _write(out, "policies.json", _policy_rows(paths, table, config))
    meta = {_camel(key): _clean(value) for key, value in asdict(load_assumptions(paths)).items()}
    window = _iso_dates(scored)
    meta.update(
        {
            "nSeries": len(table),
            "searchGrid": {
                "safetyMultipliers": list(SAFETY_MULTIPLIERS),
                "batchMultipliers": list(BATCH_MULTIPLIERS),
            },
            "policySets": list(POLICY_SETS),
            "scoredWindow": {
                "start": window[0],
                "end": window[-1],
                "days": len(scored),
            },
            "pointColumn": config.point_column,
        }
    )
    _write(out, "assumptions.json", meta)

    # 4. cost curves (in-sample, class-stratified sample)
    curves = pd.read_parquet(paths.processed / "cost_curve_sample.parquet")
    _write(out, "cost_curves.json", records(curves[list(CURVE_FIELDS)]))

    # 5. forecast-vs-actual snapshots
    _write(out, "series_snapshots.json", _snapshots(paths, table, holdout, config))
    return out
