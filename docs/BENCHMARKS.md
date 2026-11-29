# Benchmarks

Living document — populated in Phase 3 once the ensemble runs. Last updated: Phase 1 (scaffold).

## What we score against

The official M5-methods repository (github.com/Mcompetitions/M5-methods) and the M5
Competitors' Guide publish benchmark accuracy for classical methods on the official validation
split (final 28 days of `sales_train_validation.csv`, `d_1886…d_1913`), using WRMSSE across the
12 aggregation levels of the M5 hierarchy.

We reproduce the identical split and horizon, compute WAPE/RMSSE for our ensemble, and compare:

| Method (official M5 benchmark) | Validation WRMSSE (official) | Our reproduction | Notes |
|---|---|---|---|
| Naive | TBD | TBD | |
| sNaive (Naive2) | TBD | TBD | M5's primary baseline |
| SES | TBD | TBD | |
| Theta | TBD | TBD | |
| ETS | TBD | TBD | |
| ARIMA | TBD | TBD | |
| **Our 10-model ensemble** | — | TBD | target: ≤ Naive2 |

> The table above is filled with verified numbers from the official M5-methods materials during
> Phase 3 — every number is traceable to a specific published artifact (file + sheet/table).

## Decision-layer scoring

The decision layer is not scored on forecast error. Its scoreboard (from the SimPy closed-loop
backtest, Section 3 of [METHODOLOGY.md](METHODOLOGY.md)):

| KPI | Definition |
|---|---|
| Total cost | holding + ordering + stockout over the backtest window |
| Fill rate | units shipped on time / units demanded (Type II service) |
| Cycle service level | fraction of review cycles with no stockout (Type I service) |
| Average on-hand | mean inventory units across days |
| Stockout rate | fraction of days with on-hand = 0 and unmet demand |

Baselines for the decision layer: (a) fixed heuristic policy (e.g., s = mean demand × L, Q =
round(mean × 7)) and (b) our analytical-only policy without simulation refinement — so the cost
curves show exactly what the optimization buys.
