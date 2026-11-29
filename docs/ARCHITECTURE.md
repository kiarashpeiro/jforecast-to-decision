# Architecture

Living document — each phase finalizes its section. Last updated: Phase 1 (scaffold).

## System overview

```mermaid
flowchart TB
    subgraph Data["Data layer (Phase 2)"]
        K["Kaggle M5 CSVs<br/>sales_train_validation/evaluation<br/>calendar, sell_prices"] --> ING["jforecast.data.ingest<br/>wide → long Parquet"]
        ING --> PQ[("Parquet store<br/>data/interim/*.parquet")]
    end
    subgraph Warehouse["SQL warehouse (Phase 2)"]
        PQ --> DDB[("DuckDB<br/>data/warehouse.duckdb")]
        DDB --> V["Typed views:<br/>fact_sales, dim_item, dim_store,<br/>dim_calendar, fact_prices"]
    end
    subgraph Forecast["Forecast layer (Phase 3)"]
        V --> SF["jforecast.forecasting<br/>10-model StatsForecast ensemble<br/>cross_validation(h=28)"]
        SF --> MET["WAPE / RMSSE / per-store WAPE<br/>vs official M5 benchmarks"]
    end
    subgraph Decision["Decision layer (Phase 4)"]
        MET --> POL["jforecast.policies<br/>(s,S) / (Q,R) + cost model"]
        POL --> OPT["analytical init →<br/>simulation refinement"]
    end
    subgraph Sim["Simulation layer (Phase 5)"]
        OPT --> SIMPY["jforecast.sim.simpy_backtest<br/>closed-loop, stochastic lead times"]
        SF --> GYM["jforecast.sim.env_gym<br/>Gymnasium 1.x (s,S) env"]
        SIMPY --> KPI["cost · fill rate · CSL<br/>avg inventory · stockout rate"]
    end
    subgraph Product["Product layer (Phase 6)"]
        KPI --> EXP["jforecast.reporting.export<br/>dashboard snapshots (JSON/SQLite)"]
        EXP --> PDB[("Prisma<br/>SQLite")]
        PDB --> NEXT["Next.js dashboard<br/>forecast vs actual · per-store WAPE<br/>policy cost curves · backtest KPIs"]
    end
```

## Data contracts

### Canonical long format (Parquet, `data/interim/`)

| table | grain | columns |
|---|---|---|
| `sales_long` | item × store × day | `unique_id`, `ds` (date), `y` (units) |
| `calendar` | day | `ds`, `wm_yr_wk`, events, SNAP flags |
| `prices` | item × store × week | `store_id`, `item_id`, `wm_yr_wk`, `sell_price` |

`unique_id` = `"{item_id}_{store_id}"` — the StatsForecast key convention. `ds` is a real date
derived from the M5 `d_1…d_1913` day index via `calendar.csv` (2011-01-29 + n − 1 days).

### Warehouse views (DuckDB)

DuckDB attaches directly to the Parquet directory (zero-copy, columnar, SQL analytics) — a
genuine SQL warehouse layer without running a server. Views are typed and documented; the
dashboard/API reads aggregates through them at export time.

### Dashboard store (Prisma/SQLite)

SQLite keeps the product surface self-contained and demo-able (no Postgres install needed);
the seed script is deterministic. Models: `Series`, `ForecastPoint`, `DailyMetric`,
`StoreMetric`, `Policy`, `CostCurvePoint`, `BacktestRun`, `RunKpi`.

## Key design decisions

| Decision | Rationale | Rejected alternative |
|---|---|---|
| DuckDB-over-Parquet warehouse | Zero-copy SQL analytics, single-file artifact, no server | Postgres warehouse (ops overhead), raw pandas (no SQL layer keyword, ad-hoc) |
| Hand-rolled Gymnasium env (~150 lines) | OR-Gym is unmigrated to Gymnasium 1.x; our env is auditable and tested | OR-Gym dependency (stalled), PythInv/other half-maintained libs |
| StatsForecast (Nixtla) | 10 models over 30k series in minutes on CPU; proven at M5 scale | Darts (no decision layer, heavier), Prophet-only (single model, slow at this scale) |
| SimPy for closed-loop backtest | Event semantics for stochastic lead times; standard library keyword | Pure-python loop (we still keep a vectorized fallback path for large sweeps) |
| SQLite + Prisma for dashboard | Self-contained product, typed models, migrations | Postgres requirement for a demo repo, JSON files only |
| Metrics: WAPE/RMSSE + cost/service | Matches M5 official metric and actual ops KPIs | MAPE (undefined on zeros — banned by policy) |
