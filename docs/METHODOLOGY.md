# Methodology

Living document — each phase finalizes its section. Last updated: Phase 1 (scaffold).

## 1. Forecast evaluation (Layer 1)

### 1.1 Metrics — and why MAPE is banned

M5 demand is retail daily sales: heavily zero-inflated (many series sell 0–2 units on most
days, especially in categories like Hobbies). MAPE divides by actuals, so it

- explodes on zero actuals (division by zero / arbitrary caps),
- biases model selection toward models that predict *below* actuals on sparse series.

We therefore report, per the M5 competition's own design:

- **WAPE** (Weighted Absolute Percentage Error): `Σ|y−ŷ| / Σ|y|` — volume-weighted, defined on
  zeros, directly interpretable ("we miss by X% of real demand").
- **RMSSE** (Root Mean Squared Scaled Error), the M5 competition metric: RMSE of our forecast
  scaled by the in-sample one-step seasonal-naive RMSE, averaged across the 12 aggregation
  levels of the M5 hierarchy. `< 1` beats seasonal naive.
- **Per-store WAPE** — the operational lens managers actually use, and what the dashboard shows.

### 1.2 Splits and cross-validation protocol

Two distinct windows, in official M5 terminology:

- **Internal CV window** (diagnostics/model selection): train `d_1 … d_1885`, test
  `d_1886 … d_1913` via `StatsForecast.cross_validation(h=28, n_windows=1)` — the tail of the
  validation-file horizon. Time-ordered, never shuffled. This drives the model-comparison
  summary and per-store WAPE diagnostics.
- **Official validation round** (the headline): train `d_1 … d_1913`, test `d_1914 … d_1941`
  against `sales_train_evaluation.csv` actuals, scored with the official
  `weights_validation.csv` — exactly the committee's public-leaderboard protocol. The training
  frame never contains the scored window (enforced in `crossval.run_final_forecast`).

### 1.3 Benchmark scoring

Published official benchmark WRMSSE exists only for the *private* round — so we reproduce the
official benchmark methods (sNaive, SES, Croston, SBA, ADIDA, iMAPA, TSB, …) on our own split
with the official weights and compare against them directly (see
[BENCHMARKS.md](BENCHMARKS.md) for the protocol and the context table). Success criterion: the
mean ensemble at or better than our reproduced sNaive/SES-class baselines. We do not claim to
beat the ML top-10 — the goal of this repo is the *decision layer*, and the forecast layer must
be honest, reproducible, and benchmark-anchored.

## 2. Decision layer (Layer 2)

### 2.1 Policy classes

Two classical replenishment policies, chosen per series by demand character:

- **(Q, R)** — continuous review, fixed order quantity `Q`, reorder point `R`. Used where
  demand is dense enough for a Normal lead-time-demand approximation.
- **(s, S)** — periodic review, order up to `S` when inventory position ≤ `s`. Used for
  intermittent/lumpy series where fixed `Q` is meaningless.

### 2.2 Lead-time demand

With daily demand mean `μ`, std `σ`, deterministic lead time `L` (plus review period `P` for
periodic review):

- Protection window: `τ = L + P`
- `μ_τ = μ·τ`, `σ_τ = σ·√τ` (i.i.d. daily demand)
- Type I (cycle service level α): `s = μ_τ + z_α·σ_τ`
- Type II (fill rate β) for (Q,R): `β ≈ 1 − σ_τ·L(z)/Q` with standard-normal loss
  `L(z) = φ(z) − z·(1 − Φ(z))`
- **Intermittent series**: Normal approximation breaks down (zero-inflated). We fall back to
  the empirical distribution of lead-time demand over the training window (bootstrap over
  day-blocks) and take quantiles directly.

### 2.3 Cost model

Total expected cost per unit time:

```
TC = (K · D̄)/Q  +  h · Ī  +  p · Ē[short]
```

- `K` fixed ordering cost, `h` holding cost per unit-day, `p` stockout cost per unit short
- `Ī` average on-hand inventory (≈ `Q/2 + SS` under (Q,R); computed exactly by simulation)
- Shortage term computed from the lead-time-demand tail beyond the reorder point

### 2.4 Optimization

Two-stage, per series:

1. **Analytical initialization** — `s`/`R` from the service-level formulas above; `Q`/`S` from
   an EOQ-style batch (`√(2·K·D̄/h)`) rounded to review-cycle multiples.
2. **Simulation-based refinement** — grid/pattern search around the analytical point over the
   closed-loop simulator (Section 3), minimizing simulated total cost subject to a service-level
   floor. This catches what closed-form approximations miss (non-Normal tails, pipeline
   inventory dynamics, order timing).

Every policy parameter is reported with its simulated cost/service profile, so the dashboard can
plot the **cost curve** (cost vs. reorder point) rather than a single magic number.

## 3. Simulation layer (Layer 3)

### 3.1 Closed-loop backtest (SimPy)

Day-by-day periodic review simulated with SimPy 4.x:

1. At each day `t`, observe on-hand + pipeline inventory position.
2. If position ≤ `s` (or `R`): place order (fixed `Q` or up-to `S`).
3. Order arrives after `L` days (stochastic: `L ~ discretized distribution`).
4. Demand for day `t` is drawn from the **actual M5 holdout demand** (not the forecast) — the
   forecast influences only the policy parameters; the environment is reality.
5. Ledger every event: receipts, issues, on-hand, backorders, in-transit.

Reported KPIs: **total cost, fill rate, cycle service level, average on-hand, stockout rate**.
Forecast accuracy is *never* the outcome metric — Section 1 metrics are only inputs to layer 2.

### 3.2 Gymnasium environment

`src/jforecast/sim/env_gym.py` implements a ~150-line single-echelon (s,S) environment
compatible with **Gymnasium 1.x** (`reset() -> (obs, info)`, `step() ->
(obs, reward, terminated, truncated, info)`), verified by
`gymnasium.utils.env_checker.check_env`. Reward = negative instantaneous cost. This is the RL
extension point that OR-Gym abandoned.

## 4. Product layer (Layer 4)

Prisma (SQLite) models mirror the warehouse exports: series metadata, daily forecast vs.
actual, per-store WAPE, policy parameters with cost curves, and backtest run KPIs. Next.js
app-router pages render the four operational views. The dashboard is a *reader* of pipeline
artifacts — it never recomputes, so numbers in the UI are exactly the numbers in the reports.
