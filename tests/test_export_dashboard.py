"""Dashboard export on the synthetic store: every seed file is written, valid
JSON (no NaN), deterministic, and consistent with the artifacts it reads."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from jforecast.forecasting.models import ENSEMBLE_ALIASES
from jforecast.policies.build import PolicyAssumptions, build_policies
from jforecast.reporting.export_dashboard import ExportConfig, export_dashboard
from jforecast.sim.backtest_harness import BacktestConfig, run_backtest

SEED_FILES = (
    "wrmsse.json",
    "store_wape.json",
    "backtest_summary.json",
    "backtest_comparison.json",
    "backtest_by_class.json",
    "policy_summary.json",
    "policies.json",
    "assumptions.json",
    "cost_curves.json",
    "series_snapshots.json",
)
MODELS = ["AutoETS", "Ensemble", "SeasonalNaive"]


def _write_scoreboard(paths, horizon: dict[str, float]) -> None:
    """Hand-written forecast artifacts (the stand-in for `jforecast evaluate`)."""
    items = pd.read_parquet(paths.interim / "items.parquet")
    wrmsse = pd.DataFrame(
        {
            "model": MODELS,
            "wrmsse": [0.70, 0.75, 0.87],
            "wape": [0.50, 0.52, 0.60],
            "Level1": [0.60, 0.64, 0.75],
            "Level2": [0.66, 0.70, 0.82],
            "n_unscored": 0,
        }
    )
    wrmsse.to_csv(paths.processed / "wrmsse_by_model.csv", index=False)
    per_series = items[["unique_id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]].merge(
        pd.DataFrame({"model": MODELS}), how="cross"
    )
    per_series["horizon_units"] = per_series["unique_id"].map(horizon)
    factor = per_series["model"].map(dict(zip(MODELS, [0.5, 0.55, 0.8], strict=True)))
    per_series["abs_error"] = per_series["horizon_units"] * factor
    per_series["wape"] = factor
    per_series.to_parquet(paths.processed / "per_series_metrics.parquet", index=False)
    stores = per_series.groupby(["model", "store_id"], as_index=False)[
        ["abs_error", "horizon_units"]
    ].sum()
    stores["wape"] = stores["abs_error"] / stores["horizon_units"]
    stores[["model", "store_id", "wape", "horizon_units"]].to_csv(
        paths.processed / "final_wape_by_store.csv", index=False
    )


def _load(path):
    def reject(value):  # JSON must not carry NaN / Infinity
        raise ValueError(f"non-finite number {value} in {path.name}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


@pytest.fixture()
def exported(store_writer, tmp_path):
    paths = store_writer(tmp_path)
    items = pd.read_parquet(paths.interim / "items.parquet")
    # distinct volumes so the "top-volume" half of the snapshots is well defined
    horizon = {uid: float(400 - 30 * i) for i, uid in enumerate(items["unique_id"])}
    _write_scoreboard(paths, horizon)
    build_policies(paths, PolicyAssumptions())
    run_backtest(
        paths,
        config=BacktestConfig(
            bootstrap_reps=200, cost_curve_sample=6, ledger_series=tuple(items["unique_id"])
        ),
    )
    out = export_dashboard(paths, ExportConfig(n_snapshots=12, history_days=60, n_policy_rows=8))
    return paths, out, horizon


def test_every_seed_file_is_written_and_valid(exported) -> None:
    _, out, _ = exported
    payloads = {name: _load(out / name) for name in SEED_FILES}
    assert set(p.name for p in out.glob("*.json")) == set(SEED_FILES)

    wrmsse = pd.DataFrame(payloads["wrmsse.json"])
    assert list(wrmsse["model"]) == MODELS
    assert wrmsse.loc[0, "levels"] == [0.60, 0.66] and wrmsse.loc[0, "nUnscored"] == 0

    policies = payloads["policies.json"]
    assert len(policies) == 8  # the configured slice of the 12-series table
    for row in policies:
        assert set(row["backtest"]) == {"analytical", "optimized", "heuristic"}
        for kpis in row["backtest"].values():
            assert kpis["totalCost"] is not None and kpis["avgOnHand"] is not None
    # a fill rate is undefined (null) only for the dormant series, which sold
    # nothing in the scored window
    dormant = [r for r in policies if r["uniqueId"].startswith("FOO_3")]
    assert dormant and all(r["backtest"]["heuristic"]["fillRate"] is None for r in dormant)
    assert all(
        r["backtest"]["heuristic"]["fillRate"] is not None
        for r in policies
        if not r["uniqueId"].startswith("FOO_3")
    )
    classes = {r["sbClass"] for r in policies}
    summary = pd.DataFrame(payloads["policy_summary.json"])
    assert classes == set(summary["sbClass"]) and summary["nSeries"].sum() == 12

    assumptions = payloads["assumptions.json"]
    assert assumptions["nSeries"] == 12 and assumptions["leadTimeDays"] == 3
    assert assumptions["policySets"] == ["analytical", "optimized", "heuristic"]
    assert assumptions["scoredWindow"]["days"] == 28
    assert assumptions["searchGrid"]["safetyMultipliers"][0] == 0.0

    curves = pd.DataFrame(payloads["cost_curves.json"])
    assert curves["uniqueId"].nunique() == 6 and set(curves["shipped"]) == {True, False}
    assert {"costDay", "holdingDay", "shortageDay", "fillRate"} <= set(curves.columns)

    comparison = pd.DataFrame(payloads["backtest_comparison.json"])
    assert len(comparison) == 3 and {"relativeCiLow", "relativeCiHigh"} <= set(comparison.columns)
    assert len(payloads["backtest_summary.json"]) == 3


def test_snapshots_carry_history_actual_forecasts_and_ledger(exported) -> None:
    paths, out, horizon = exported
    snapshots = _load(out / "series_snapshots.json")
    assert len(snapshots) == 12
    top = [s["uniqueId"] for s in snapshots[:6]]
    assert set(top) == set(sorted(horizon, key=horizon.get, reverse=True)[:6])

    by_id = {s["uniqueId"]: s for s in snapshots}
    snap = by_id["FOO_1_CA_1"]
    assert (snap["deptId"], snap["catId"], snap["storeId"], snap["stateId"]) == (
        "FOODS_1",
        "FOODS",
        "CA_1",
        "CA",
    )
    assert len(snap["history"]) == 60 and len(snap["actual"]) == len(snap["dates"]) == 28
    assert snap["dates"][0] > snap["historyDates"][-1]
    assert set(snap["models"]) == {*ENSEMBLE_ALIASES, "Ensemble"}
    assert all(len(v) == 28 for v in snap["models"].values())
    assert snap["pointColumn"] == "Ensemble"
    assert snap["modelWape"]["AutoETS"] == pytest.approx(0.5)
    assert snap["horizonUnits"] == horizon["FOO_1_CA_1"]
    assert [entry["policySet"] for entry in snap["ledger"]] == [
        "analytical",
        "optimized",
        "heuristic",
    ]
    assert all(len(entry["onHand"]) == 28 for entry in snap["ledger"])

    # the actuals are the store's scored days
    full = pd.read_parquet(paths.interim / "sales_long_full.parquet")
    train_end = pd.read_parquet(paths.interim / "sales_long.parquet")["ds"].max()
    scored = full[(full["unique_id"] == "FOO_1_CA_1") & (full["ds"] > train_end)]
    assert snap["actual"] == [float(v) for v in scored["y"]]


def test_export_is_deterministic(exported) -> None:
    paths, out, _ = exported
    before = {name: (out / name).read_bytes() for name in SEED_FILES}
    export_dashboard(paths, ExportConfig(n_snapshots=12, history_days=60, n_policy_rows=8))
    assert before == {name: (out / name).read_bytes() for name in SEED_FILES}
