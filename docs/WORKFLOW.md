# Build workflow

This repo is built with an explicit **fan-out → judge → fix** protocol. Every phase below is a
separate commit pushed to `main`, and no phase is pushed until its judge review comes back clean
(or its findings are demonstrably fixed).

## Phase plan

| # | Phase | Deliverables | Judge gate |
|---|---|---|---|
| 1 | Scaffold | uv package, ruff+pytest, CI, docs skeleton | scaffold review |
| 2 | Data + warehouse | Kaggle ingest → Parquet → DuckDB views, tests | data-contract review (schema, nulls, day-index correctness) |
| 3 | Forecasting | 10-model ensemble, cross-validation, M5 benchmark table | statistical review (protocol, metric definitions, leakage) |
| 4 | Policies | (s,S)/(Q,R) construction + analytical + simulation optimization | mathematical review (formulas, notation, edge cases) |
| 5 | Simulation | SimPy closed-loop backtest + Gymnasium env + harness | correctness review (event ordering, service-level definitions) |
| 6 | Dashboard | Prisma schema + seed + Next.js UI (4 views) | product review (data fidelity, UX, build) |
| 7 | Report | README results, final docs, full judge pass | final scientific + engineering review |

## Protocol per phase

1. **Research fan-out** — parallel research agents on the phase's external facts (APIs, data
   schemas, theory). Findings are verified against official sources and summarized in the phase's
   docs before code is written.
2. **Implement** — the phase's modules + tests, run locally (tests must pass on synthetic data;
   heavy jobs run via the CLI with explicit scale flags).
3. **Judge review** — an independent reviewer agent audits the phase diff against a fixed
   rubric. Findings are triaged: *blocker / should-fix / note*.
4. **Fix loop** — blockers and should-fixes are repaired and re-checked. A phase ships only when
   no blockers remain.
5. **Commit + push** — one commit per phase, conventional-commit message, pushed to `main`.

## Judge rubric

The reviewer scores each phase on:

1. **Correctness** — does the code do what the docs claim? Any silent failure modes?
2. **Scientific validity** — right metrics, no leakage (train/validation splits are
   time-respecting), formulas match cited references, comparisons are apples-to-apples.
3. **Engineering quality** — module boundaries, error handling, typing, lint, test coverage of
   the tricky parts (day-index math, policy math, event ordering).
4. **Reproducibility** — can a stranger with `uv` + Kaggle credentials reproduce every number in
   the README? Fixed seeds, deterministic exports, documented runtimes.
5. **Honesty** — no overclaiming; limitations stated; metrics not cherry-picked; MAPE banned.

## Non-goals

- Beating the ML top-10 on WRMSSE — the forecast layer must be *benchmark-anchored and honest*;
  the novelty is the closed forecast→policy→simulation loop.
- Multi-echelon or perishable inventory — single-echelon, non-perishable scope.
- Real-time inference — batch pipeline with a product surface, by design.
