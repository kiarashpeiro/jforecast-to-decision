"""Policy build on a synthetic M5-layout store: hand-checkable economics,
class routing, the dormant-series rule and — most importantly — the absence
of any dependence on the scored window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from jforecast.policies.build import (
    ANALYTICAL,
    HEURISTIC,
    OPTIMIZED,
    POLICY_SETS,
    PolicyAssumptions,
    build_policies,
    latest_prices,
    load_assumptions,
    point_forecast,
    policy_specs,
)
from jforecast.policies.policies import QR, SS

ENSEMBLE_MEAN = 1.225  # mean over k of (1 + 0.05 k): the mean of the ten synthetic models
TAU = 3  # P + L − 1 = 1 + 3 − 1 days of exposure under the default lead model


def test_point_forecast_is_the_mean_ensemble(store_writer, tmp_path) -> None:
    paths = store_writer(tmp_path)
    mu = point_forecast(paths)
    assert len(mu) == 12 and mu.index.is_unique
    assert mu["FOO_1_CA_1"] == pytest.approx(4.0 * ENSEMBLE_MEAN)
    assert mu["HOB_2_TX_1"] == pytest.approx(10.0 * ENSEMBLE_MEAN)
    assert (mu >= 0).all()

    # a named column is read as it is; a missing one is an error
    for dept in ("FOODS_1", "HOBBIES_1"):
        frame = pd.read_parquet(paths.processed / f"final_{dept}.parquet")
        frame["Selected"] = frame["AutoETS"] * 2.0
        frame.to_parquet(paths.processed / f"final_{dept}.parquet", index=False)
    selected = point_forecast(paths, "Selected")
    assert selected["FOO_1_CA_1"] == pytest.approx(4.0 * 1.15 * 2.0)
    with pytest.raises(ValueError, match="missing from"):
        point_forecast(paths, "Nope")


def test_point_forecast_needs_forecast_files(tmp_path) -> None:
    from jforecast.config import Paths

    paths = Paths.from_root(tmp_path).ensure_dirs()
    with pytest.raises(FileNotFoundError, match="jforecast forecast"):
        point_forecast(paths)


def test_latest_prices_stop_at_the_training_boundary(store_writer, tmp_path) -> None:
    """Post-boundary prices are ten times higher in the fixture: a leak would show."""
    prices = latest_prices(store_writer(tmp_path))
    assert not prices.duplicated(["item_id", "store_id"]).any()
    price = prices.set_index(["item_id", "store_id"])["price"]
    assert price[("FOO_1", "CA_1")] == pytest.approx(2.5)
    assert price[("HOB_1", "TX_1")] == pytest.approx(8.0)
    assert price[("FOO_3", "TX_1")] == pytest.approx(3.0)  # last priced at launch
    assert ("HOB_2", "CA_1") not in price.index  # never priced before the boundary
    assert len(prices) == 10


def test_policy_table_economics_inputs_and_routing(store_writer, tmp_path) -> None:
    paths = store_writer(tmp_path)
    assumptions = PolicyAssumptions()
    table = build_policies(paths, assumptions).set_index("unique_id")
    assert len(table) == 12 and table.index.is_unique
    assert load_assumptions(paths) == assumptions

    # routing: (Q, R) for dense demand, (s, S) otherwise
    dense = table["sb_class"].isin(["smooth", "erratic"])
    assert set(table.loc[dense, "policy"]) == {QR}
    assert set(table.loc[~dense, "policy"]) == {SS}
    assert table.loc["FOO_1_CA_1", "sb_class"] == "smooth"
    assert table.loc["FOO_2_CA_1", "sb_class"] == "intermittent"
    assert table.loc["HOB_1_TX_1", "sb_class"] == "lumpy"
    assert dense.sum() == 6  # FOO_1, FOO_4, HOB_2 × 2 stores

    # economics from the boundary price
    row = table.loc["FOO_1_CA_1"]
    assert row["unit_price"] == pytest.approx(2.5) and not row["price_imputed"]
    assert row["holding_cost"] == pytest.approx(2.5 * assumptions.annual_holding_rate / 365)
    assert row["stockout_cost"] == pytest.approx(2.5 * assumptions.lost_margin_rate)
    assert (table["ordering_cost"] == assumptions.ordering_cost_fixed).all()

    # demand inputs
    assert row["mu_forecast"] == pytest.approx(4.0 * ENSEMBLE_MEAN)
    assert row["base_trigger"] == pytest.approx(row["mu_forecast"] * TAU)
    assert row["mu_history"] > 0 and row["sigma_history"] > 0
    assert row["level_ratio"] == pytest.approx(row["mu_forecast"] / row["mu_history"])

    # never-priced series: department median, and flagged
    hob2 = table.loc["HOB_2_TX_1"]
    assert hob2["price_imputed"] and hob2["unit_price"] == pytest.approx(8.0)

    # a perfectly regular series still carries safety stock — for the lead time:
    # Var(D_exposure) = τ·σ² + μ²·Var(L) with Var(L) = ½ and σ = 0 here
    regular = table.loc["FOO_4_TX_1"]
    assert regular["sigma_history"] == 0.0
    lead_safety = stats.norm.ppf(assumptions.alpha) * regular["mu_forecast"] * np.sqrt(0.5)
    assert regular["safety_stock_analytical"] == pytest.approx(lead_safety)
    assert regular["analytical_trigger"] == pytest.approx(
        regular["mu_forecast"] * TAU + lead_safety
    )

    # dormant series keep the analytical policy
    dormant = table.loc["FOO_3_CA_1"]
    assert not dormant["optimizable"] and not dormant["switched"]
    assert dormant["mu_history"] == 0.0 and dormant["mu_forecast"] == 0.0
    assert dormant["trigger"] == dormant["analytical_trigger"]
    assert dormant["cost_day_optimized"] == dormant["cost_day_analytical"]

    # the switching rule, as documented
    live = table["optimizable"]
    assert not table.loc[~live, "switched"].any()
    assert (
        table.loc[live, "cost_day_optimized"]
        <= table.loc[live, "cost_day_analytical"] * (1 + 1e-12)
    ).all()
    switched = table["switched"]
    assert (
        table.loc[switched, "cost_day_optimized"]
        < table.loc[switched, "cost_day_analytical"] * (1 - assumptions.min_improvement + 1e-12)
    ).all()
    assert table.loc[switched, "safety_multiplier"].notna().all()


def test_policy_sets_are_distinct_and_the_heuristic_is_forecast_only(
    store_writer,
    tmp_path,
) -> None:
    table = build_policies(store_writer(tmp_path), PolicyAssumptions())
    lead_model = PolicyAssumptions().lead_model
    specs = {name: policy_specs(table, name, lead_model) for name in POLICY_SETS}
    for name in POLICY_SETS:
        assert set(specs[name]) == set(table["unique_id"])
    for rec in table.itertuples(index=False):
        heuristic = specs[HEURISTIC][rec.unique_id]
        assert heuristic.kind == QR
        assert heuristic.trigger == pytest.approx(rec.mu_forecast * TAU)  # no safety stock
        assert heuristic.batch == pytest.approx(max(1.0, 7.0 * rec.mu_forecast))
        analytical, optimized = specs[ANALYTICAL][rec.unique_id], specs[OPTIMIZED][rec.unique_id]
        assert analytical.kind == optimized.kind == rec.policy
        if rec.policy == QR:
            assert (analytical.trigger, analytical.batch) == (
                rec.analytical_trigger,
                rec.analytical_batch,
            )
            assert (optimized.trigger, optimized.batch) == (rec.trigger, rec.batch)
            assert analytical.order_up_to is None and optimized.order_up_to is None
        else:
            # (s, S): the spec carries S; the table's "batch" is S − s
            for spec, trigger, order_up_to, batch in (
                (
                    analytical,
                    rec.analytical_trigger,
                    rec.analytical_order_up_to,
                    rec.analytical_batch,
                ),
                (optimized, rec.trigger, rec.order_up_to, rec.batch),
            ):
                assert spec.trigger == trigger
                assert spec.order_up_to == pytest.approx(order_up_to)
                assert spec.order_up_to - spec.trigger == pytest.approx(batch)
    assert any(specs[ANALYTICAL][u] != specs[OPTIMIZED][u] for u in table["unique_id"])
    with pytest.raises(ValueError, match="policy_set must be"):
        policy_specs(table, "nope", lead_model)


def test_policies_ignore_the_scored_window(store_writer, tmp_path) -> None:
    """Two stores that differ *only* in the scored days → identical policies."""
    plain = build_policies(store_writer(tmp_path / "plain", holdout_scale=1.0))
    surged = build_policies(store_writer(tmp_path / "surged", holdout_scale=10.0))
    pd.testing.assert_frame_equal(plain, surged)


def test_assumptions_are_validated() -> None:
    with pytest.raises(ValueError, match="alpha"):
        PolicyAssumptions(alpha=1.0)
    with pytest.raises(ValueError, match="lost_margin_rate"):
        PolicyAssumptions(lost_margin_rate=0.0)
    with pytest.raises(ValueError, match="min_improvement"):
        PolicyAssumptions(min_improvement=1.0)
    with pytest.raises(ValueError, match="lead_time_days"):
        PolicyAssumptions(lead_time_days=1)  # the three-point model needs L ≥ 2
