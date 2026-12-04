"""Closed-loop backtest harness on the synthetic store.

Checked here: the three policy sets see the same demand (the store's scored
days), the summary is a plain aggregation of the per-series KPIs, the ledger
reconciles with the KPIs to the cent, the cost curve reproduces the
optimiser's own number at the shipped point, both engines agree — and a
tampered engine aborts the run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jforecast.config import Paths
from jforecast.forecasting.evaluate_final import holdout_demand
from jforecast.policies.build import (
    ANALYTICAL,
    HEURISTIC,
    POLICY_SETS,
    PolicyAssumptions,
    build_policies,
)
from jforecast.policies.policies import QR, SS, CostParams
from jforecast.sim import backtest_harness as harness
from jforecast.sim.backtest_harness import (
    COMPARISONS,
    BacktestConfig,
    bootstrap_ratio_interval,
    concat_lanes,
    run_backtest,
    select_lanes,
    summarize,
)
from jforecast.sim.model import PolicySpec
from jforecast.sim.vectorized import Lanes

ARTIFACTS = (
    "backtest_kpis.parquet",
    "backtest_summary.csv",
    "backtest_comparison.csv",
    "backtest_by_class.csv",
    "cost_curve_sample.parquet",
)
LEDGER_SERIES = ("FOO_1_CA_1", "HOB_1_TX_1")


def _config(engine: str, **overrides) -> BacktestConfig:
    settings = dict(
        warmup_days=365,
        engine=engine,
        bootstrap_reps=200,
        cost_curve_sample=6,
        ledger_series=LEDGER_SERIES,
    )
    settings.update(overrides)
    return BacktestConfig(**settings)


@pytest.mark.parametrize("engine", ["simpy", "vectorized"])
def test_backtest_end_to_end_on_both_engines(store_writer, tmp_path, engine) -> None:
    paths = store_writer(tmp_path)
    table = build_policies(paths, PolicyAssumptions())
    result = run_backtest(paths, config=_config(engine))
    kpis, summary = result.kpis, result.summary.set_index("policy_set")

    assert len(kpis) == len(POLICY_SETS) * len(table)
    assert kpis["days"].eq(28).all()  # scored window only
    assert set(kpis["policy_set"]) == set(POLICY_SETS)
    assert set(kpis.columns) >= {"total_cost", "fill_rate", "cycle_service_level", "sb_class"}
    for name in (*ARTIFACTS, "backtest_ledger.parquet"):
        assert (paths.processed / name).exists(), name

    # the demand every policy saw is the store's scored days
    actual = holdout_demand(paths).groupby("unique_id")["y"].sum().sort_index()
    seen = kpis.groupby("unique_id")["units_demanded"].first().sort_index()
    np.testing.assert_allclose(seen.to_numpy(), actual.to_numpy())

    # the summary is the plain aggregation of the per-series KPIs
    by_set = kpis.groupby("policy_set").sum(numeric_only=True).loc[summary.index]
    np.testing.assert_allclose(summary["total_cost"], by_set["total_cost"])
    np.testing.assert_allclose(
        summary["fill_rate"],
        by_set["units_filled"] / by_set["units_demanded"],
    )
    np.testing.assert_allclose(
        summary["cycle_service_level"],
        1.0 - by_set["n_stockout_cycles"] / by_set["n_cycles"],
    )
    np.testing.assert_allclose(
        summary["total_cost"],
        summary[["holding_cost", "ordering_cost", "shortage_cost"]].sum(axis=1),
    )

    # paired comparison consistent with the totals; the CI brackets the estimate
    comparison = result.comparison.set_index(["candidate", "reference"])
    for candidate, reference in COMPARISONS:
        row = comparison.loc[(candidate, reference)]
        assert row["cost_candidate"] == pytest.approx(summary.loc[candidate, "total_cost"])
        assert row["cost_reference"] == pytest.approx(summary.loc[reference, "total_cost"])
        assert row["relative_difference"] == pytest.approx(
            row["cost_difference"] / row["cost_reference"]
        )
        assert row["relative_ci_low"] <= row["relative_difference"] <= row["relative_ci_high"]
        assert 0.0 <= row["share_series_cheaper"] + row["share_series_equal"] <= 1.0

    # per-class tables add up to the overall totals
    for name in POLICY_SETS:
        assert result.by_class.loc[result.by_class["policy_set"] == name, "total_cost"].sum() == (
            pytest.approx(summary.loc[name, "total_cost"])
        )

    # no safety stock → less service than the analytical policy
    assert summary.loc[HEURISTIC, "fill_rate"] < summary.loc[ANALYTICAL, "fill_rate"]

    # the ledger is the same lanes' scored days and reconciles with the KPIs
    ledger = pd.read_parquet(paths.processed / "backtest_ledger.parquet")
    assert set(ledger["policy_set"]) == set(POLICY_SETS) and set(ledger["unique_id"]) == set(
        LEDGER_SERIES
    )
    assert len(ledger) == len(POLICY_SETS) * len(LEDGER_SERIES) * 28
    assert ledger["ds"].nunique() == 28
    costs = table.set_index("unique_id")[["holding_cost", "stockout_cost", "ordering_cost"]]
    joined = ledger.join(costs, on="unique_id")
    per_day = pd.DataFrame(
        {
            "holding_cost": joined["on_hand"] * joined["holding_cost"],
            "shortage_cost": joined["lost"] * joined["stockout_cost"],
            "ordering_cost": (joined["order"] > 0) * joined["ordering_cost"],
            "units_demanded": joined["demand"],
        },
        index=joined.index,
    )
    recomputed = per_day.groupby([joined["unique_id"], joined["policy_set"]]).sum()
    stored = kpis.set_index(["unique_id", "policy_set"]).loc[recomputed.index]
    np.testing.assert_allclose(recomputed.to_numpy(), stored[recomputed.columns].to_numpy())

    # the shipped point of each cost curve is the optimiser's own simulation
    curves = result.curves
    assert curves["unique_id"].nunique() == 6
    shipped = curves[curves["shipped"]].merge(
        table[["unique_id", "cost_day_optimized"]], on="unique_id"
    )
    assert set(shipped["unique_id"]) == set(curves["unique_id"])
    assert np.allclose(shipped["cost_day"], shipped["cost_day_optimized"], atol=1e-12)
    assert np.allclose(
        shipped["trigger"], shipped["unique_id"].map(table.set_index("unique_id")["trigger"])
    )


def test_crosscheck_aborts_when_an_engine_is_tampered(store_writer, tmp_path, monkeypatch) -> None:
    paths = store_writer(tmp_path)
    build_policies(paths, PolicyAssumptions())
    real = harness.ENGINES["vectorized"]

    def tampered(*args, **kwargs):
        result = real(*args, **kwargs)
        result.kpis.loc[0, "total_cost"] *= 1.01
        return result

    monkeypatch.setitem(harness.ENGINES, "vectorized", tampered)
    with pytest.raises(RuntimeError, match="disagree on 'total_cost'"):
        run_backtest(paths, config=_config("simpy", cost_curve_sample=3))


def test_crosscheck_can_be_skipped_explicitly(store_writer, tmp_path, monkeypatch) -> None:
    paths = store_writer(tmp_path)
    build_policies(paths, PolicyAssumptions())
    monkeypatch.setitem(harness.ENGINES, "vectorized", None)  # would explode if called
    result = run_backtest(paths, config=_config("simpy", crosscheck=False, cost_curve_sample=3))
    assert len(result.kpis) == 3 * 12


def test_missing_policy_table_is_an_actionable_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="jforecast optimize"):
        run_backtest(Paths.from_root(tmp_path))


def test_summary_pools_service_levels() -> None:
    """Fill rate and cycle service are ratios of totals, not means of ratios."""
    kpis = pd.DataFrame(
        {
            "unique_id": ["a", "a", "b", "b"],
            "policy_set": ["x", "y", "x", "y"],
            "total_cost": [10.0, 8.0, 1.0, 3.0],
            "holding_cost": [6.0, 5.0, 1.0, 2.0],
            "ordering_cost": [1.0, 1.0, 0.0, 1.0],
            "shortage_cost": [3.0, 2.0, 0.0, 0.0],
            "units_demanded": [100.0, 100.0, 2.0, 2.0],
            "units_filled": [99.0, 90.0, 1.0, 2.0],
            "units_lost": [1.0, 10.0, 1.0, 0.0],
            "n_orders": [5, 2, 0, 4],
            "n_cycles": [5, 2, 0, 4],
            "n_stockout_cycles": [1, 2, 0, 1],
            "avg_on_hand": [20.0, 10.0, 1.0, 2.0],
            "terminal_on_hand": [3.0, 1.0, 0.5, 1.0],
            "terminal_pipeline": [0.0, 0.0, 0.0, 0.0],
        }
    )
    out = summarize(kpis).set_index("policy_set")
    assert out.loc["x", "fill_rate"] == pytest.approx(100.0 / 102.0)  # not mean(0.99, 0.5)
    assert out.loc["x", "cycle_service_level"] == pytest.approx(1.0 - 1.0 / 5.0)
    assert out.loc["y", "cycle_service_level"] == pytest.approx(1.0 - 3.0 / 6.0)
    assert out.loc["y", "total_cost"] == pytest.approx(11.0)
    assert out.loc["y", "shortage_share"] == pytest.approx(2.0 / 11.0)
    by = summarize(kpis, by="unique_id")
    assert len(by) == 4 and set(by["unique_id"]) == {"a", "b"}


def test_bootstrap_interval_brackets_a_known_ratio() -> None:
    rng = np.random.default_rng(0)
    delta = rng.normal(-1.0, 5.0, 400)
    reference = np.full(400, 10.0)
    low, high = bootstrap_ratio_interval(delta, reference, reps=400, seed=1)
    assert low < -0.1 < high
    assert bootstrap_ratio_interval(delta, reference, 400, 1) == (low, high)  # seeded
    with pytest.raises(ValueError, match="positive reference"):
        bootstrap_ratio_interval(delta, np.zeros(400), 400, 1)


def test_config_is_validated() -> None:
    with pytest.raises(ValueError, match="engine must be"):
        BacktestConfig(engine="excel")
    with pytest.raises(ValueError, match="search-grid multiplier"):
        BacktestConfig(cost_curve_multipliers=(0.0, 1.0))  # drops grid points
    with pytest.raises(ValueError, match="warmup_days"):
        BacktestConfig(warmup_days=0)
    with pytest.raises(ValueError, match="bootstrap_reps"):
        BacktestConfig(bootstrap_reps=10)


def test_lane_helpers() -> None:
    costs = CostParams(0.02, 1.0, 0.5, lead_time_days=2)
    lanes = Lanes.from_specs(
        [0, 1], [PolicySpec(QR, 2.0, 5.0), PolicySpec(SS, 1.0, 0.0, 6.0)], [costs, costs]
    )
    stacked = concat_lanes([lanes, lanes])
    assert len(stacked) == 4
    assert stacked.series.tolist() == [0, 1, 0, 1]
    assert stacked.initial_on_hand.tolist() == [7.0, 6.0, 7.0, 6.0]
    picked = select_lanes(stacked, np.array([3, 0]))
    assert picked.series.tolist() == [1, 0]
    assert picked.kind.tolist() == [SS, QR]
    with pytest.raises(ValueError, match="no lanes"):
        concat_lanes([])
