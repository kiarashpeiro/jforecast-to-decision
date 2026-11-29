"""Build the per-series policy table from warehouse stats + ensemble forecasts.

Policy selection (justified by the Syntetos–Boylan classification in
``v_series_summary``):

- ``smooth`` / ``erratic`` → **(Q, R)** with the Normal lead-time-demand
  approximation
- ``intermittent`` / ``lumpy`` → **(s, S)** with the empirical block-bootstrap
  quantile of the protection-window demand

Demand inputs per series:

- ``mu`` = mean **ensemble forecast** over the next 28 days (the decision layer
  consumes the forecast, not the historical mean — that is the point of the
  forecast→decision loop)
- ``sigma`` = empirical daily std of the training history (forecast residual
  estimation at 30k-series scale is Phase-7 refinement; the empirical σ is
  conservative and stable)

Economics: per-series holding cost scales with the latest known sell price
(``h = price × 20% / 365`` — a standard retail annual-holding-rate assumption);
stockout cost defaults to the config constant. Missing prices fall back to the
catalogue median.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from jforecast.config import Paths, PipelineConfig
from jforecast.policies.policies import CostParams, QRPolicy, SSPolicy, qr_policy, ss_policy
from jforecast.warehouse.duckdb_warehouse import Warehouse

ANNUAL_HOLDING_RATE = 0.20


def build_policy_table(
    summary: pd.DataFrame,
    history_lookup: dict[str, np.ndarray],
    forecast_mean: pd.Series,
    price_lookup: pd.Series,
    costs: CostParams,
    alpha: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Pure-function core: one policy row per series (testable without the warehouse)."""
    rng = np.random.default_rng(seed)
    median_price = float(price_lookup.median()) if len(price_lookup) else 2.0
    rows = []
    for rec in summary.itertuples(index=False):
        uid = rec.unique_id
        mu = float(max(forecast_mean.get(uid, 0.0), 0.0))
        price = float(price_lookup.get(uid, median_price))
        h = max(price * ANNUAL_HOLDING_RATE / 365.0, 1e-6)
        series_costs = replace(costs, holding_cost_per_unit_day=h)
        history = history_lookup.get(uid)
        sigma = float(np.std(history, ddof=1)) if history is not None and len(history) > 1 else 0.0
        sb = rec.sb_class

        if sb in ("smooth", "erratic"):
            pol: QRPolicy | SSPolicy = qr_policy(mu, sigma, series_costs, alpha)
            row = {
                "unique_id": uid, "policy": "QR", "param_Q": pol.Q, "param_R": pol.R,
                "param_s": np.nan, "param_S": np.nan, "z": pol.z,
                "safety_stock": pol.safety_stock, "service_target": alpha,
                "fill_rate_analytical": pol.fill_rate,
                "cost_day_analytical": pol.expected_cost_per_day,
                "holding_day_analytical": pol.expected_holding_per_day,
                "ordering_day_analytical": pol.expected_ordering_per_day,
                "shortage_day_analytical": pol.expected_shortage_per_day,
                "policy_mode": "normal", "sb_class": sb, "mu_forecast": mu,
                "sigma_history": sigma, "unit_price": price, "holding_cost": h,
            }
        else:  # intermittent / lumpy → empirical (s, S)
            pol = ss_policy(
                mu, sigma, series_costs, alpha, history=history, rng=rng,
            )
            row = {
                "unique_id": uid, "policy": "SS", "param_Q": np.nan, "param_R": np.nan,
                "param_s": pol.s, "param_S": pol.S, "z": pol.z,
                "safety_stock": pol.safety_stock, "service_target": alpha,
                "fill_rate_analytical": np.nan,
                "cost_day_analytical": pol.expected_cost_per_day,
                "holding_day_analytical": pol.expected_holding_per_day,
                "ordering_day_analytical": pol.expected_ordering_per_day,
                "shortage_day_analytical": pol.expected_shortage_per_day,
                "policy_mode": pol.mode, "sb_class": sb, "mu_forecast": mu,
                "sigma_history": sigma, "unit_price": price, "holding_cost": h,
            }
        rows.append(row)
    return pd.DataFrame(rows)


def build_policies(
    paths: Paths,
    cfg: PipelineConfig | None = None,
    alpha: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Warehouse-backed policy table for every M5 series → data/processed/policies.parquet."""
    cfg = cfg or PipelineConfig(paths=paths)
    costs = CostParams(
        holding_cost_per_unit_day=cfg.holding_cost_per_unit_day,
        stockout_cost_per_unit=cfg.stockout_cost_per_unit,
        ordering_cost_fixed=cfg.ordering_cost_fixed,
        lead_time_days=cfg.lead_time_days,
    )

    with Warehouse.open(paths) as wh:
        summary = wh.sql("SELECT unique_id, sb_class FROM v_series_summary").df()
        prices = wh.sql(
            "SELECT unique_id, sell_price FROM ("
            "  SELECT i.unique_id, p.sell_price, p.wm_yr_wk,"
            "         ROW_NUMBER() OVER (PARTITION BY i.unique_id ORDER BY p.wm_yr_wk DESC) AS rn"
            "  FROM fact_prices p"
            "  JOIN (SELECT DISTINCT unique_id, item_id, store_id FROM fact_sales) i"
            "    ON p.item_id = i.item_id AND p.store_id = i.store_id"
            ") WHERE rn = 1"
        ).df()
        price_lookup = prices.set_index("unique_id")["sell_price"]
        hist = wh.sql(
            "SELECT unique_id, ds, y FROM fact_sales ORDER BY unique_id, ds"
        ).df()

    history_lookup = {
        uid: g["y"].to_numpy(dtype=np.float64)
        for uid, g in hist.groupby("unique_id", sort=False)
    }

    # Forecast-driven demand rate: mean ensemble forecast over the scored horizon.
    fcst_frames = [pd.read_parquet(p) for p in sorted(paths.processed.glob("final_*.parquet"))]
    if not fcst_frames:
        raise FileNotFoundError("No final_*.parquet — run `jforecast forecast --mode final` first")
    fcst = pd.concat(fcst_frames, ignore_index=True)
    model_cols = [c for c in fcst.columns if c in {
        "Naive", "SeasonalNaive", "SES", "AutoETS", "Theta", "CrostonClassic",
        "CrostonSBA", "ADIDA", "IMAPA", "TSB",
    }]
    fcst["Ensemble"] = fcst[model_cols].clip(lower=0).mean(axis=1)
    forecast_mean = fcst.groupby("unique_id")["Ensemble"].mean().clip(lower=0)

    # Partial-run safe: only series with an ensemble forecast get policies
    # (a full run covers all 30,490).
    summary = summary[summary["unique_id"].isin(forecast_mean.index)]

    table = build_policy_table(summary, history_lookup, forecast_mean, price_lookup,
                               costs, alpha=alpha, seed=seed)
    out = paths.processed / "policies.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    return table
