"""Build the per-series policy table: warehouse statistics + forecasts → policies.

For every M5 series this produces

- its **economics**: holding ``h = price × annual_holding_rate / 365`` per
  unit-day, stockout ``p = price × lost_margin_rate`` per unit short, a fixed
  cost ``K`` per order — all explicit assumptions (M5 publishes no costs);
- its **demand inputs**: the forecast level ``mu_forecast`` (mean point
  forecast over the horizon), the recent-history mean and standard deviation,
  and the level ratio ``mu_forecast / mu_history`` that scales historical
  scenarios to the forecast level;
- the **policy class** from the Syntetos–Boylan classification of the
  warehouse: (Q, R) for dense demand (smooth / erratic), (s, S) for
  intermittent and lumpy demand;
- two parameterisations of that class: the **analytical** policy (service
  level ``alpha``) and the **simulation-optimised** policy
  (:mod:`jforecast.policies.optimize`).

A third policy set — the **heuristic** ("no safety stock, order a week of
supply") — is defined by :func:`policy_specs` from the same forecast; it is
the no-analytics baseline of the backtest.

Information boundary: everything here uses only data up to the end of the
training table (``d_1913``). The price is the last catalogue price on or
before that date, never a price from the scored window.

Work is chunked by department to bound memory: one department's recent
history is resident at a time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jforecast.config import Paths
from jforecast.duck import connect
from jforecast.forecasting.evaluate_final import (
    ENSEMBLE,
    SELECTED,
    SELECTED_FILE,
    ensemble_point,
    forecast_files,
    model_columns,
)
from jforecast.policies.optimize import PolicyInputs, optimize_policies, to_policy_specs
from jforecast.policies.policies import QR, SS, CostParams, qr_policy, ss_policy
from jforecast.sim.model import PolicySpec
from jforecast.warehouse.duckdb_warehouse import DENSE_CLASSES, Warehouse
from jforecast.warehouse.wide import WideHistory, load_history_matrix

ANALYTICAL = "analytical"
OPTIMIZED = "optimized"
HEURISTIC = "heuristic"
POLICY_SETS = (ANALYTICAL, OPTIMIZED, HEURISTIC)


@dataclass(frozen=True)
class PolicyAssumptions:
    """Economics and optimisation settings. Defaults are documented assumptions."""

    annual_holding_rate: float = 0.20  # fraction of price per year → h per unit-day
    lost_margin_rate: float = 0.30  # fraction of price → p per unit short
    ordering_cost_fixed: float = 0.50  # K per order placed
    lead_time_days: int = 3
    lead_time_stochastic: bool = True
    review_period_days: int = 1
    alpha: float = 0.95  # nominal cycle service level of the analytical policy
    history_days: int = 365  # recent-history window for σ, scenarios and the class
    min_improvement: float = 0.01  # relative margin to switch away from analytical
    heuristic_cover_days: int = 7  # the baseline orders this many days of supply
    point_column: str = ENSEMBLE  # forecast column that sets the demand rate

    def __post_init__(self) -> None:
        if self.annual_holding_rate <= 0 or self.lost_margin_rate <= 0:
            raise ValueError("annual_holding_rate and lost_margin_rate must be > 0")
        if self.ordering_cost_fixed < 0:
            raise ValueError("ordering_cost_fixed must be >= 0")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 <= self.min_improvement < 1:
            raise ValueError("min_improvement must be in [0, 1)")
        if self.history_days < 1 or self.heuristic_cover_days < 1:
            raise ValueError("history_days and heuristic_cover_days must be >= 1")
        _ = self.lead_model  # built eagerly: validates the lead model

    @property
    def lead_model(self) -> CostParams:
        """The lead-time model shared by every series (costs live per series)."""
        return CostParams(
            holding_cost_per_unit_day=1.0,
            stockout_cost_per_unit=1.0,
            ordering_cost_fixed=self.ordering_cost_fixed,
            lead_time_days=self.lead_time_days,
            review_period_days=self.review_period_days,
            lead_time_stochastic=self.lead_time_stochastic,
        )


def point_forecast(paths: Paths, column: str = ENSEMBLE) -> pd.Series:
    """Mean point forecast over the horizon per series (the decision layer's demand rate).

    ``column`` names the point forecast to read: a model column of the final
    frames, the mean ``Ensemble`` (computed from the model columns when the
    frames do not carry it), or the CV-selected combination ``Selected``
    (``selected_point.parquet`` from ``jforecast ensemble``). Negative values
    are clipped to zero — a negative *rate* is meaningless.
    """
    if column == SELECTED:
        path = paths.processed / SELECTED_FILE
        if not path.exists():
            raise FileNotFoundError(
                f"{SELECTED_FILE} missing — run `jforecast ensemble` (or pass --point Ensemble)"
            )
        long = pd.read_parquet(path)[["unique_id", "ds", SELECTED]]
    else:
        files = forecast_files(paths, "final")
        if not files:
            raise FileNotFoundError(
                "No final_{DEPT}.parquet in data/processed — run `jforecast forecast --mode final`"
            )
        frames = [pd.read_parquet(f) for f in files]
        if column == ENSEMBLE:
            for frame in frames:
                if ENSEMBLE not in frame.columns:
                    frame[ENSEMBLE] = ensemble_point(frame, model_columns(frame))
        missing = [
            f.name for f, frame in zip(files, frames, strict=True) if column not in frame.columns
        ]
        if missing:
            raise ValueError(f"point forecast column {column!r} missing from {missing}")
        long = pd.concat([f[["unique_id", "ds", column]] for f in frames], ignore_index=True)
    if long.duplicated(["unique_id", "ds"]).any():
        raise ValueError("duplicate (unique_id, ds) in the point forecast — mixed runs?")
    if long[column].isna().any():
        raise ValueError(f"point forecast column {column!r} has missing values")
    return long.groupby("unique_id")[column].mean().clip(lower=0.0)


def latest_prices(paths: Paths) -> pd.DataFrame:
    """Catalogue price per (item, store) as of the end of the training table.

    ``sell_prices.csv`` also covers the scored window; only weeks up to the
    last training day are considered, so no holdout price leaks into ``h``.
    """
    prices = (paths.interim / "prices.parquet").as_posix()
    sales = (paths.interim / "sales_long.parquet").as_posix()
    calendar = (paths.interim / "calendar.parquet").as_posix()
    con = connect(paths)
    try:
        return con.sql(
            f"""
            WITH boundary AS (
                SELECT MAX(wm_yr_wk) AS wk FROM read_parquet('{calendar}')
                WHERE date <= (SELECT MAX(ds) FROM read_parquet('{sales}'))
            )
            SELECT p.item_id, p.store_id, p.sell_price AS price, p.wm_yr_wk
            FROM read_parquet('{prices}') p, boundary
            WHERE p.wm_yr_wk <= boundary.wk
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY p.item_id, p.store_id ORDER BY p.wm_yr_wk DESC
            ) = 1
            """
        ).df()
    finally:
        con.close()


def series_classes(paths: Paths) -> pd.DataFrame:
    """Syntetos–Boylan class per series from the warehouse (whole training history)."""
    with Warehouse.open(paths) as wh:
        return wh.sql("SELECT unique_id, sb_class FROM v_series_summary").df()


def _recent_stats(history: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and (sample) standard deviation of each row."""
    mean = history.mean(axis=1)
    sd = history.std(axis=1, ddof=1) if history.shape[1] > 1 else np.zeros(history.shape[0])
    return mean, np.nan_to_num(sd, nan=0.0)


def _boundary_price(ids: pd.DataFrame, prices: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Price at the training boundary per series, and whether it was imputed.

    A series that was never priced before the boundary (new items) gets the
    median boundary price of its department.
    """
    price = ids.merge(prices, on=["item_id", "store_id"], how="left")["price"].to_numpy(
        dtype=np.float64
    )
    imputed = ~np.isfinite(price)
    with_price = ids.assign(price=np.where(imputed, np.nan, price))
    medians = with_price.groupby("dept_id")["price"].median()
    price = np.where(imputed, ids["dept_id"].map(medians).to_numpy(dtype=np.float64), price)
    if not np.isfinite(price).all() or (price <= 0).any():
        raise ValueError("series without a usable price even after department-median imputation")
    return price, imputed


def build_department(
    ids: pd.DataFrame,
    history: WideHistory,
    mu_forecast: pd.Series,
    prices: pd.DataFrame,
    classes: pd.DataFrame,
    assumptions: PolicyAssumptions,
    seed: int = 42,
) -> pd.DataFrame:
    """Analytical + optimised policies for one department (pure function of its inputs).

    ``history`` holds each series' last ``history_days`` training days, rows
    aligned with ``ids`` (sorted by ``unique_id``).
    """
    ids = ids.sort_values("unique_id").reset_index(drop=True)
    uid = ids["unique_id"].to_numpy(dtype=object)
    if not np.array_equal(history.unique_ids, uid):
        raise ValueError("history rows and the series list are not aligned")
    if history.n_days < assumptions.history_days:
        raise ValueError(
            f"history has {history.n_days} days, history_days is {assumptions.history_days}"
        )

    recent = history.mat[:, -assumptions.history_days :].astype(np.float64)
    mu_hist, sigma = _recent_stats(recent)
    mu = mu_forecast.reindex(uid).to_numpy(dtype=np.float64)
    if np.isnan(mu).any():
        missing = uid[np.isnan(mu)][:5].tolist()
        raise ValueError(f"no point forecast for {int(np.isnan(mu).sum())} series, e.g. {missing}")

    price, imputed = _boundary_price(ids, prices)
    holding = price * assumptions.annual_holding_rate / 365.0
    stockout = price * assumptions.lost_margin_rate
    ordering = np.full(len(uid), assumptions.ordering_cost_fixed)
    lead_model = assumptions.lead_model
    tau = lead_model.protection_days

    sb = ids.merge(classes, on="unique_id", how="left")["sb_class"].to_numpy(dtype=object)
    if pd.isna(sb).any():
        raise ValueError("warehouse has no Syntetos–Boylan class for some series")
    kinds = np.array([QR if c in DENSE_CLASSES else SS for c in sb], dtype=object)

    # level ratio: scale the history to the forecast level (undefined, and
    # unused, when the history is flat zero — such "dormant" series keep the
    # analytical policy, see below)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(mu_hist > 0, mu / np.where(mu_hist > 0, mu_hist, 1.0), 1.0)
    optimizable = mu_hist > 0

    base = mu * tau
    n = len(uid)

    def _costs(i: int) -> CostParams:
        return CostParams(
            holding_cost_per_unit_day=float(holding[i]),
            stockout_cost_per_unit=float(stockout[i]),
            ordering_cost_fixed=float(ordering[i]),
            lead_time_days=lead_model.lead_time_days,
            review_period_days=lead_model.review_period_days,
            lead_time_stochastic=lead_model.lead_time_stochastic,
        )

    safety = np.zeros(n)
    trigger0 = np.zeros(n)
    batch0 = np.ones(n)
    formula_cost = np.full(n, np.nan)
    analytic_service = np.full(n, np.nan)
    for i in range(n):
        if kinds[i] == QR:
            policy = qr_policy(float(mu[i]), float(sigma[i]), _costs(i), assumptions.alpha)
        else:
            policy = ss_policy(
                float(mu[i]),
                float(sigma[i]),
                _costs(i),
                assumptions.alpha,
                history=recent[i],
                level_ratio=float(ratio[i]),
            )
        trigger0[i], batch0[i] = policy.trigger, policy.batch
        safety[i], formula_cost[i] = policy.safety_stock, policy.total_cost_per_day
        analytic_service[i] = policy.service_level

    result = optimize_policies(
        PolicyInputs(
            series_ids=list(uid),
            kind=kinds,
            base=base,
            safety=safety,
            trigger0=trigger0,
            batch0=batch0,
            scenario=recent * ratio[:, None],
            holding_cost=holding,
            stockout_cost=stockout,
            ordering_cost=ordering,
            lead_model=lead_model,
        ),
        seed=seed,
        min_improvement=assumptions.min_improvement,
    )

    # dormant series: a flat-zero scenario carries no information, so the
    # analytical policy stands and the two parameterisations coincide
    keep = ~optimizable
    if keep.any():
        result.loc[keep, ["trigger", "batch"]] = result.loc[
            keep, ["analytical_trigger", "analytical_batch"]
        ].to_numpy()
        result.loc[keep, "order_up_to"] = result.loc[keep, "analytical_order_up_to"]
        result.loc[keep, "batch_multiplier"] = 1.0
        for name in ("cost_day", "fill_rate", "cycle_service", "n_orders", "avg_on_hand"):
            result.loc[keep, f"{name}_optimized"] = result.loc[keep, f"{name}_analytical"]
        result.loc[keep, "in_sample_improvement"] = 0.0
        for name in ("switched", "at_upper_bound"):
            result.loc[keep, name] = False

    for position, (name, values) in enumerate(
        {
            "dept_id": ids["dept_id"].to_numpy(),
            "store_id": ids["store_id"].to_numpy(),
            "sb_class": sb,
            "mu_forecast": mu,
            "mu_history": mu_hist,
            "sigma_history": sigma,
            "level_ratio": ratio,
            "optimizable": optimizable,
            "unit_price": price,
            "price_imputed": imputed,
            "holding_cost": holding,
            "stockout_cost": stockout,
            "ordering_cost": ordering,
            "analytic_service_level": analytic_service,
            "cost_day_analytical_formula": formula_cost,
        }.items()
    ):
        result.insert(1 + position, name, values)
    return result


META_NAME = "policies_meta.json"
TABLE_NAME = "policies.parquet"


def policies_path(paths: Paths) -> Path:
    return paths.processed / TABLE_NAME


def build_policies(
    paths: Paths,
    assumptions: PolicyAssumptions | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Policy table for every series → ``data/processed/policies.parquet``.

    The assumptions are written next to it (``policies_meta.json``) so later
    stages — the backtest, the dashboard — use the same lead-time model and
    economics rather than defaults that may have changed.
    """
    assumptions = assumptions or PolicyAssumptions()
    mu_forecast = point_forecast(paths, assumptions.point_column)
    items = pd.read_parquet(paths.interim / "items.parquet")
    prices = latest_prices(paths)
    classes = series_classes(paths)
    items = items[items["unique_id"].isin(mu_forecast.index)]

    frames = []
    for _, ids in items.groupby("dept_id", sort=True):
        history = load_history_matrix(
            paths, unique_ids=ids["unique_id"].tolist(), last_days=assumptions.history_days
        )
        frames.append(
            build_department(ids, history, mu_forecast, prices, classes, assumptions, seed)
        )
    table = pd.concat(frames, ignore_index=True).sort_values("unique_id").reset_index(drop=True)

    out = policies_path(paths)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    meta = out.with_name(META_NAME)
    meta.write_text(
        json.dumps({**asdict(assumptions), "seed": int(seed)}, indent=1), encoding="utf-8"
    )
    return table


def load_assumptions(paths: Paths) -> PolicyAssumptions:
    """The assumptions a stored policy table was built with."""
    meta = policies_path(paths).with_name(META_NAME)
    if not meta.exists():
        raise FileNotFoundError(
            f"{META_NAME} missing next to policies.parquet — rebuild with `jforecast optimize`"
        )
    payload = json.loads(meta.read_text(encoding="utf-8"))
    payload.pop("seed", None)
    return PolicyAssumptions(**payload)


def heuristic_specs(
    table: pd.DataFrame,
    lead_model: CostParams,
    cover_days: int = 7,
) -> dict[str, PolicySpec]:
    """The no-analytics baseline from the forecast alone.

    (Q, R) with ``R = mu × protection_days`` (the expected demand over the
    exposure window — *no safety stock*) and ``Q = max(1 unit, cover_days ×
    mu)`` ("order ``cover_days`` days of supply").
    """
    if cover_days < 1:
        raise ValueError("cover_days must be >= 1")
    tau = lead_model.protection_days
    return {
        rec.unique_id: PolicySpec(
            QR, float(rec.mu_forecast) * tau, max(1.0, cover_days * float(rec.mu_forecast))
        )
        for rec in table.itertuples(index=False)
    }


def policy_specs(
    table: pd.DataFrame,
    policy_set: str,
    lead_model: CostParams,
    cover_days: int = 7,
) -> dict[str, PolicySpec]:
    """``{unique_id: PolicySpec}`` for one of the three policy sets."""
    if policy_set == ANALYTICAL:
        return to_policy_specs(table, "analytical")
    if policy_set == OPTIMIZED:
        return to_policy_specs(table, "optimized")
    if policy_set == HEURISTIC:
        return heuristic_specs(table, lead_model, cover_days)
    raise ValueError(f"policy_set must be one of {POLICY_SETS}, got {policy_set!r}")
