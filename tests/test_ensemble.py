"""Combination rules: hand-computed behaviour and the CV-only selection.

The selection test builds a world where the answer is known in advance: one
model ("AutoETS") forecasts perfectly on both CV windows and every other
model is unrelated noise. The stacking rule must find it — fitted on the
*other* window when scored — and the selection must pick that rule and
reproduce the perfect forecast on the final horizon.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from jforecast.forecasting.ensemble import (
    CHOICE_FILE,
    RULE_BY_NAME,
    RULES,
    RULES_FILE,
    SELECTED,
    apply_rule,
    select_rule,
    write_selection,
)
from jforecast.forecasting.models import ENSEMBLE_ALIASES
from jforecast.policies.build import point_forecast
from jforecast.warehouse.duckdb_warehouse import Warehouse, series_classes

ALIASES = list(ENSEMBLE_ALIASES)  # Naive, SeasonalNaive, SES, AutoETS, Theta, Croston×5
OTHERS = [name for name in ALIASES if name not in ("AutoETS", "Theta")]
CLASSES = pd.Series(["smooth", "smooth", "lumpy", "lumpy"])


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "AutoETS": [1.0, 2.0, 3.0, 4.0],
            "Theta": [3.0, 4.0, 5.0, 6.0],
            **{name: [10.0, 10.0, 10.0, 10.0] for name in OTHERS},
        }
    )


def test_mean_and_median_rules() -> None:
    frame = _frame()
    np.testing.assert_allclose(RULE_BY_NAME["pair"].apply(frame, CLASSES, None), [2, 3, 4, 5])
    # (AutoETS + Theta + 8 × 10) / 10
    np.testing.assert_allclose(
        RULE_BY_NAME["mean10"].apply(frame, CLASSES, None), [8.4, 8.6, 8.8, 9.0]
    )
    np.testing.assert_allclose(  # the eight non-naive models are all 10
        RULE_BY_NAME["median8"].apply(frame, CLASSES, None), [10.0] * 4
    )


def test_routed_rule_switches_on_the_demand_class() -> None:
    point = RULE_BY_NAME["routed_pair"].apply(_frame(), CLASSES, None)
    # smooth rows: mean of AutoETS and Theta; lumpy rows: Croston family (= 10)
    np.testing.assert_allclose(point, [2.0, 3.0, 10.0, 10.0])


def test_stacking_recovers_a_known_convex_combination() -> None:
    rng = np.random.default_rng(0)
    rows = 400
    frame = pd.DataFrame({name: rng.uniform(0.0, 5.0, rows) for name in ALIASES})
    classes = pd.Series(["smooth"] * (rows // 2) + ["lumpy"] * (rows // 2))
    # smooth demand = 0.7·AutoETS + 0.3·Theta, lumpy demand = Theta exactly
    frame["y"] = np.where(
        classes == "smooth", 0.7 * frame["AutoETS"] + 0.3 * frame["Theta"], frame["Theta"]
    )
    rule = RULE_BY_NAME["nnls"]
    state = rule.fit(frame, classes)
    weights = pd.DataFrame(state, index=ALIASES)
    assert weights.loc["AutoETS", "smooth"] == pytest.approx(0.7, abs=1e-8)
    assert weights.loc["Theta", "smooth"] == pytest.approx(0.3, abs=1e-8)
    assert weights["smooth"].sum() == pytest.approx(1.0) and (weights["smooth"] >= -1e-12).all()
    assert weights.loc["Theta", "lumpy"] == pytest.approx(1.0, abs=1e-8)
    np.testing.assert_allclose(rule.apply(frame, classes, state), frame["y"], atol=1e-9)
    # a class never seen while fitting falls back to the equal-weight mean
    unseen = pd.Series(["erratic"] * rows)
    np.testing.assert_allclose(
        rule.apply(frame, unseen, state), frame[ALIASES].mean(axis=1).to_numpy()
    )


def _write_cv_frames(paths) -> list[pd.Timestamp]:
    """Two CV windows for the synthetic store: AutoETS is perfect, the others noise."""
    full = pd.read_parquet(paths.interim / "sales_long_full.parquet")
    train = pd.read_parquet(paths.interim / "sales_long.parquet")
    items = pd.read_parquet(paths.interim / "items.parquet")
    all_days = sorted(full["ds"].unique())
    train_end = train["ds"].max()
    cutoffs = [train_end - pd.Timedelta(days=28), train_end]
    rng = np.random.default_rng(11)
    for dept, ids in items.groupby("dept_id"):
        frames = []
        for cutoff in cutoffs:
            days = [d for d in all_days if cutoff < d <= cutoff + pd.Timedelta(days=28)]
            block = full[full["unique_id"].isin(ids["unique_id"]) & full["ds"].isin(days)]
            block = block.sort_values(["unique_id", "ds"]).reset_index(drop=True)
            assert len(block) == len(ids) * 28
            frame = pd.DataFrame(
                {
                    "unique_id": block["unique_id"],
                    "ds": block["ds"],
                    "cutoff": cutoff,
                    "y": block["y"].astype(float),
                    "AutoETS": block["y"].astype(float),
                }
            )
            for name in ALIASES:
                if name != "AutoETS":
                    frame[name] = rng.uniform(0.0, 9.0, len(frame))
            frames.append(frame)
        pd.concat(frames, ignore_index=True).to_parquet(
            paths.processed / f"cv_{dept}.parquet", index=False
        )
    return cutoffs


@pytest.fixture()
def cv_world(store_writer, tmp_path):
    paths = store_writer(tmp_path)
    cutoffs = _write_cv_frames(paths)
    return paths, cutoffs


def test_selection_finds_the_perfect_model_without_seeing_its_own_window(cv_world) -> None:
    paths, cutoffs = cv_world
    selection = select_rule(paths)
    assert selection.name == "nnls"
    ranking = selection.ranking.set_index("rule")
    assert ranking.loc["nnls", "rmsse"] == pytest.approx(0.0, abs=1e-9)
    assert ranking.drop("nnls")["rmsse"].min() > 1.0  # every fixed rule carries noise
    assert list(selection.ranking["rule"]) == sorted(
        selection.ranking["rule"], key=lambda r: ranking.loc[r, "rmsse"]
    )
    # stacking weights fitted on both windows: everything on AutoETS, per class
    assert "smooth" in selection.state  # one weight vector per demand class
    for weights in selection.state.values():
        assert weights[ALIASES.index("AutoETS")] == pytest.approx(1.0, abs=1e-8)
    assert sorted(selection.scores["window"].unique()) == [c.strftime("%Y-%m-%d") for c in cutoffs]
    assert selection.scores["rule"].nunique() == len(RULES)
    assert (selection.scores["n_series"] > 0).all()


def test_write_selection_and_point_forecast(cv_world) -> None:
    paths, _ = cv_world
    selection = select_rule(paths)
    point = write_selection(paths, selection)
    assert list(point.columns) == ["unique_id", "ds", SELECTED]
    assert len(point) == 12 * 28 and not point[SELECTED].isna().any()
    choice = json.loads((paths.processed / CHOICE_FILE).read_text(encoding="utf-8"))
    assert choice["rule"] == "nnls" and choice["criterion"].startswith("mean RMSSE")
    assert choice["stacking_weights"]["smooth"][ALIASES.index("AutoETS")] == pytest.approx(1.0)
    assert (paths.processed / RULES_FILE).exists()
    # the selected point forecast follows AutoETS: model k = rate × (1 + 0.05 k)
    assert point_forecast(paths, SELECTED)["FOO_1_CA_1"] == pytest.approx(4.0 * 1.15)


def test_point_forecast_without_a_selection_is_an_actionable_error(store_writer, tmp_path) -> None:
    paths = store_writer(tmp_path)
    with pytest.raises(FileNotFoundError, match="jforecast ensemble"):
        point_forecast(paths, SELECTED)


def test_apply_rule_covers_the_final_horizon(cv_world) -> None:
    paths, _ = cv_world
    point = apply_rule(paths, select_rule(paths))
    final = pd.read_parquet(paths.processed / "final_FOODS_1.parquet")
    merged = final.merge(point, on=["unique_id", "ds"], how="left", validate="one_to_one")
    assert len(merged) == len(final) and not merged[SELECTED].isna().any()
    np.testing.assert_allclose(merged["AutoETS"], merged[SELECTED])


def _numpy_classes(sales: pd.DataFrame) -> dict[str, str]:
    """The Syntetos–Boylan rule, written out independently of the SQL."""
    out = {}
    for uid, group in sales.groupby("unique_id"):
        nonzero = group.loc[group["y"] > 0, "y"].to_numpy(dtype=float)
        n_days, n_nonzero = len(group), len(nonzero)
        adi = n_days / n_nonzero if n_nonzero else None
        cv2 = float((nonzero.std(ddof=1) / nonzero.mean()) ** 2) if n_nonzero > 1 else None
        if n_nonzero == 0:
            klass = "dead"
        elif adi < 1.32 and cv2 is not None and cv2 < 0.49:
            klass = "smooth"
        elif adi < 1.32:
            klass = "erratic"
        elif cv2 is not None and cv2 < 0.49:
            klass = "intermittent"
        else:
            klass = "lumpy"
        out[uid] = klass
    return out


@pytest.mark.parametrize("days", [None, 12, 60, 200])
def test_demand_classes_match_an_independent_implementation(cv_world, days) -> None:
    """Whole history or only its first ``days`` — SQL and numpy must agree."""
    paths, _ = cv_world
    train = pd.read_parquet(paths.interim / "sales_long.parquet")
    with Warehouse.open(paths) as wh:
        before = None
        if days is not None:
            before = train["ds"].min() + pd.Timedelta(days=days)
        sql = series_classes(wh.con, paths, before=before).set_index("unique_id")["sb_class"]
    seen = train if days is None else train[train["ds"] < before]
    expected = pd.Series(_numpy_classes(seen))
    assert sql.sort_index().equals(expected.sort_index())
