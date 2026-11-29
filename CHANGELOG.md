# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-29

### Added

- Project scaffold: `uv`-managed Python package (`jforecast`), ruff lint config, pytest.
- CI workflow: lint + tests for the Python pipeline, build check for the dashboard.
- Documentation skeleton: methodology, architecture, benchmarks, build workflow.
- Phase plan covering: M5 ingest → DuckDB warehouse → StatsForecast ensemble → (s,S)/(Q,R)
  policy optimization → SimPy closed-loop backtest + Gymnasium env → Prisma/Next.js dashboard.
