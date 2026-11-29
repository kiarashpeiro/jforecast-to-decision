# Benchmarks

## Split geometry (official M5 terminology)

| Round | Train | Scored window | Actuals source | Weights file |
|---|---|---|---|---|
| **Validation** (public LB) | d_1…d_1913 (2011-01-29 → 2016-04-24) | **d_1914…d_1941** (2016-04-25 → 2016-05-22) | `sales_train_evaluation.csv` | `weights_validation.csv` |
| Evaluation (private LB) | d_1…d_1941 | d_1942…d_1969 | never public | `weights_evaluation.csv` |

This repo scores the **validation round** — the only round whose actuals are public. The
weights file (42,840 scored series across 12 hierarchy levels, dollar-sales based, summing to
1 per level) is committed at `benchmarks/weights_validation.csv` and loaded by
`jforecast.forecasting.wrmsse`.

## What the official table does — and does not — give us

The committee published benchmark WRMSSE only for the **evaluation (private) round** in
`Scores and Ranks.xlsx` (sheet "Accuracy-Benchmarks (AL)") and IJF paper Table B; no official
validation-round benchmark scores exist anywhere. Comparing our validation-round scores to
those numbers would therefore be apples-to-oranges. Instead, this repo **reproduces the official
benchmark methods on our own split**: the M5 benchmark set (sNaive, SES, Croston, optCroston,
SBA, TSB, ADIDA, iMAPA, MA, …) is largely contained in our StatsForecast ensemble, so every
model column of the same forecast run is scored with the identical protocol — a controlled,
honest comparison. The published evaluation-round numbers below are quoted **for context only**,
with their split clearly flagged.

## Official M5 benchmark WRMSSE — evaluation (private) round, published

Source: `Mcompetitions/M5-methods` → `Scores and Ranks.xlsx` (sheet "Accuracy-Benchmarks (AL)"),
cross-checked digit-for-digit against the IJF paper "M5 accuracy competition: Results, findings
and conclusions" (Table B) and `Accuracy_benchmarks_overall.csv` in the official Drive.

| Benchmark | WRMSSE (Avg, 12 levels) |
|---|---|
| Naive | 1.752010 |
| RF | 1.009529 |
| SES | 0.969140 |
| MA | 0.956015 |
| CRO (Croston) | 0.956635 |
| SBA | 0.957164 |
| ADIDA | 0.954572 |
| iMAPA | 0.959512 |
| TSB | 0.961436 |
| ARIMA_bu | 0.907535 |
| sNaive | 0.847017 |
| ARIMA_td | 0.795654 |
| ES_td | 0.720428 |
| ES_bu (best benchmark) | 0.670981 |
| ARIMAX | 0.690613 |
| Winner (YJ_STU, LightGBM ensemble) | 0.520438 (−22.4% vs ES_bu) |

Top-5 final leaderboard: YJ_STU 0.52044, Matthias 0.52816, mf 0.53572, monsaraida 0.53583,
Alan Lahoud 0.53605.

## Our scoreboard — validation round (d_1914…d_1941), official weights

Filled by `jforecast evaluate final` (WRMSSE replicated 1:1 from the committee's
`Estimate WRMSSE.R`, including the first-non-zero-trimmed in-sample scale):

| Model | WRMSSE (validation round) | Note |
|---|---|---|
| SeasonalNaive (= sNaive) | TBD | our benchmark reproduction |
| SES | TBD | |
| CrostonClassic | TBD | |
| CrostonSBA | TBD | |
| ADIDA | TBD | |
| IMAPA | TBD | |
| TSB | TBD | |
| Naive | TBD | |
| AutoETS(7) | TBD | extra vs official set |
| Theta(7) | TBD | extra vs official set |
| **Ensemble (mean of 10)** | TBD | **our submission** |

Decision-layer scoring is separate — see the backtest KPI table in
[METHODOLOGY.md](METHODOLOGY.md) §3 (cost, fill rate, cycle service level — never forecast
error).

## References

- M5-methods repo: github.com/Mcompetitions/M5-methods (`Scores and Ranks.xlsx`,
  `M5-Competitors-Guide.pdf`)
- Makridakis, Spiliotis, Assimakopoulos (2022), "M5 accuracy competition: Results, findings,
  and conclusions", IJF 38(4) — Table B, Table 3
- Official weights: `weights_validation.csv` (Dollar_Sales over d_1886…d_1913, `weight =
  round(Dollar_Sales × 12 / Σ Dollar_Sales, 12)`, per `Estimate weights.R`)
- Syntetos, Babai & Altay (2009) — ADI/CV² demand-classification cutoffs used by the warehouse
