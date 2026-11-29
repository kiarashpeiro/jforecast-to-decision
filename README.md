# JForecast-to-Decision Inventory Platform

**From forecasts to replenishment decisions — measured in dollars and service level, not MAPE.**

> M5 retail data → Nixtla StatsForecast ensembles → (s,S)/(Q,R) policy optimization under lead
> times → SimPy closed-loop backtest → cost & service-level reporting → SQL warehouse
> (DuckDB) + Prisma + Next.js dashboard.

[![CI](https://github.com/kiarashpeiro/jforecast-to-decision/actions/workflows/ci.yml/badge.svg)](https://github.com/kiarashpeiro/jforecast-to-decision/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Why this exists

Most demand-forecasting work stops at the forecast. [Darts](https://github.com/unit8co/darts)
(~9.6k★) ships **no inventory/decision layer**. [OR-Gym](https://github.com/hubbs5/or-gym)
(~460★) is **stalled before its Gymnasium migration** — fighting that dependency rot costs more
than hand-rolling the ~150-line Gymnasium (s,S) environment this repo ships (it lives in
`src/jforecast/sim/env_gym.py`).

JForecast closes the loop: a forecast only matters if it changes *what you order, when you order
it, and what it costs you*. Every stage is evaluated the way supply-chain teams are actually
measured:

| Layer | Metrics (reported) | Explicitly not reported |
|---|---|---|
| Forecast | WAPE, RMSSE, per-store WAPE — scored against the official M5 benchmark methods | MAPE (undefined/biased on intermittent, zero-inflated retail demand) |
| Decision | Reorder points / order-up-to levels, expected holding + stockout + ordering cost under lead time | — |
| Simulation | **Total cost, fill rate (Type II service), cycle service level (Type I), average on-hand inventory, stockout rate** | — |

## Architecture

```mermaid
flowchart LR
    A["M5 CSVs (Kaggle)"] --> B["Ingest<br/>long-format Parquet"]
    B --> C[("DuckDB<br/>SQL warehouse")]
    C --> D["StatsForecast<br/>10-model ensemble"]
    D --> E["Policy optimizer<br/>(s,S) / (Q,R)"]
    D --> F["SimPy closed-loop<br/>backtest"]
    E --> F
    B --> F
    C --> G["Prisma + Next.js<br/>dashboard"]
    F --> G
```

- **Data layer** — M5 competition CSVs are normalized to a long-format Parquet store and exposed
  as typed SQL views through a DuckDB warehouse (`src/jforecast/warehouse/`).
- **Forecast layer** — a 10-model StatsForecast ensemble (intermittent-demand specialists
  Croston/SBA/ADIDA/IMAPA/TSB + classical baselines + ETS/Theta) with conformal prediction
  intervals, cross-validated on the official 28-day horizon and scored against the published M5
  benchmark table.
- **Decision layer** — per-series (s,S) and (Q,R) policies derived from lead-time demand
  distributions (Normal approximation + empirical quantiles for intermittent series), optimized
  against holding, stockout, and ordering costs.
- **Simulation layer** — SimPy closed-loop backtest (stochastic lead times, pipeline inventory)
  plus a Gymnasium 1.x environment for RL-friendly (s,S) control, reporting realized cost and
  service level — never forecast accuracy.
- **Product layer** — a SQL-backed dashboard (Prisma + Next.js): forecast vs. actual, per-store
  WAPE, policy cost curves, and backtest KPIs.

## Repository layout

```
src/jforecast/
  data/          M5 ingest → canonical long-format Parquet
  warehouse/     DuckDB SQL warehouse over Parquet (typed views)
  forecasting/   StatsForecast ensemble, cross-validation, M5 benchmarks
  policies/      (s,S) and (Q,R) construction + cost optimization
  sim/           SimPy closed-loop backtest + Gymnasium (s,S) env
  reporting/     cost/service-level metrics and export for the dashboard
dashboard/       Next.js + Prisma (SQLite) product surface
docs/            methodology, architecture, benchmarks, build workflow
tests/           pytest — data-independent (synthetic series)
```

## Quickstart

```bash
# Python pipeline (uv)
uv sync
uv run jforecast version

# Fetch M5 data (requires Kaggle credentials in ~/.kaggle/kaggle.json)
uv run jforecast ingest --from-kaggle

# Run the full pipeline: forecast → policies → backtest → dashboard seed
uv run jforecast run --level store_item --horizon 28

# Dashboard
cd dashboard && npm install && npm run prisma:push && npm run db:seed && npm run dev
```

## Status

| Phase | Deliverable | Status |
|---|---|---|
| 1 | Repo scaffold, CI, docs skeleton | ✅ |
| 2 | M5 ingest → Parquet → DuckDB warehouse | 🚧 in progress |
| 3 | StatsForecast ensemble + M5 benchmark scoring | ⏳ |
| 4 | (s,S)/(Q,R) policy optimization | ⏳ |
| 5 | SimPy closed-loop backtest + Gymnasium env | ⏳ |
| 6 | Prisma + Next.js dashboard | ⏳ |
| 7 | Judge-verified results & full report | ⏳ |

## Documentation

- [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) — forecast metrics, policy math, backtest design
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — system design and data contracts
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — official M5 benchmark scores we measure against
- [`docs/WORKFLOW.md`](docs/WORKFLOW.md) — build protocol: fan-out → judge review → fix loop

## License

MIT — see [LICENSE](LICENSE). M5 competition data is © Walmart and subject to the
[M5 competition terms](https://mofc.unic.ac.cy/m5-competition/); this repo ships code and derived
metrics, and downloads data via the official Kaggle channel rather than redistributing it.
