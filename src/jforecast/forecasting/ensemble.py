"""Combination rules for the ensemble — chosen on rolling-origin CV only.

The equal-weight mean of the ten models is one way to combine them, not
necessarily the best one. This module defines a small set of rules *a priori*,
scores each on the rolling-origin CV windows, picks the best by CV and applies
that one rule once to the validation round. The scored window (``d_1914 …
d_1941``) plays no part in the choice.

Protocol
--------
- **CV data** — ``cv_{DEPT}.parquet`` from ``jforecast forecast --mode cv``
  (a department-stratified sample of series, several 28-day windows stepping
  back from the end of training).
- **Per window** — RMSSE with the M5 in-sample scale computed from the history
  up to the cutoff (trimmed at the first non-zero day), and the
  Syntetos–Boylan class computed from that same history.
- **Criterion** — mean RMSSE over the sampled series of a window, averaged
  over windows: the unweighted analogue of the competition's bottom level.
  WAPE is reported alongside. Official weights are *not* used: they value the
  dollar sales of the last 28 training days, which a CV cutoff must not see.
- **Stacking** — the non-negative-least-squares rule is fitted on the *other*
  windows when it is scored on one (leave-one-window-out), and on all windows
  when it is applied to the final horizon.

Artifacts (``data/processed/``): ``cv_rule_scores.csv``,
``selected_rule.json`` and ``selected_point.parquet`` (``unique_id, ds,
Selected``), which :mod:`jforecast.forecasting.evaluate_final` scores with
everything else and the policy layer can consume as its demand rate.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from jforecast.config import Paths
from jforecast.duck import connect
from jforecast.forecasting.evaluate import load_cv
from jforecast.forecasting.evaluate_final import (
    SELECTED,
    SELECTED_FILE,
    load_final_forecasts,
)
from jforecast.forecasting.models import ENSEMBLE_ALIASES
from jforecast.forecasting.wrmsse import trimmed_scales
from jforecast.warehouse.duckdb_warehouse import DENSE_CLASSES, Warehouse, series_classes
from jforecast.warehouse.wide import load_history_matrix

__all__ = [
    "CRITERION",
    "RULES",
    "RULE_BY_NAME",
    "SELECTED",
    "SELECTED_FILE",
    "CombinationRule",
    "RuleSelection",
    "apply_rule",
    "cv_rule_scores",
    "select_rule",
    "write_selection",
]

RULES_FILE = "cv_rule_scores.csv"
CHOICE_FILE = "selected_rule.json"

CROSTON = ("CrostonClassic", "CrostonSBA", "ADIDA", "IMAPA", "TSB")
PAIR = ("AutoETS", "Theta")
WITHOUT_NAIVE = tuple(m for m in ENSEMBLE_ALIASES if m not in ("Naive", "SeasonalNaive"))
CRITERION = "mean RMSSE over sampled series, averaged over CV windows"


@dataclass(frozen=True)
class CombinationRule:
    """A way of turning the model forecasts into one point forecast.

    ``fit(frame, classes)`` returns a state from CV windows that carry the
    actuals (``y``); ``apply(frame, classes, state)`` returns the point
    forecast of every row. ``classes`` is aligned with ``frame.index``.
    """

    name: str
    description: str
    fit: Callable[[pd.DataFrame, pd.Series], object]
    apply: Callable[[pd.DataFrame, pd.Series, object], np.ndarray]


def _nothing(frame: pd.DataFrame, classes: pd.Series) -> None:
    return None


def _mean(columns: tuple[str, ...]) -> Callable:
    return lambda frame, classes, state: frame[list(columns)].mean(axis=1).to_numpy()


def _median(columns: tuple[str, ...]) -> Callable:
    return lambda frame, classes, state: frame[list(columns)].median(axis=1).to_numpy()


def _routed(dense: tuple[str, ...], sparse: tuple[str, ...]) -> Callable:
    """One combination for dense demand, another for intermittent / lumpy."""

    def apply(frame: pd.DataFrame, classes: pd.Series, state) -> np.ndarray:
        is_dense = classes.isin(DENSE_CLASSES).to_numpy()
        point = np.empty(len(frame))
        point[is_dense] = frame.loc[is_dense, list(dense)].mean(axis=1).to_numpy()
        point[~is_dense] = frame.loc[~is_dense, list(sparse)].mean(axis=1).to_numpy()
        return point

    return apply


def _models_of(frame: pd.DataFrame) -> list[str]:
    return [m for m in ENSEMBLE_ALIASES if m in frame.columns]


def _stacking_fit(frame: pd.DataFrame, classes: pd.Series) -> dict[str, np.ndarray]:
    """Convex stacking weights per demand class (non-negative least squares)."""
    models = _models_of(frame)
    state: dict[str, np.ndarray] = {}
    for sb_class, group in frame.groupby(classes, observed=True):
        weights, _ = nnls(group[models].to_numpy(dtype=np.float64), group["y"].to_numpy())
        total = weights.sum()
        state[str(sb_class)] = (
            weights / total if total > 0 else np.full(len(models), 1 / len(models))
        )
    return state


def _stacking_apply(frame: pd.DataFrame, classes: pd.Series, state) -> np.ndarray:
    models = _models_of(frame)
    point = np.full(len(frame), np.nan)
    for sb_class, group in frame.groupby(classes, observed=True):
        weights = state.get(str(sb_class)) if state else None
        if weights is None:  # a class never seen while fitting: fall back to the mean
            weights = np.full(len(models), 1 / len(models))
        point[group.index.to_numpy()] = group[models].to_numpy(dtype=np.float64) @ weights
    if np.isnan(point).any():
        raise ValueError("stacking produced no forecast for some rows — classes not aligned?")
    return point


RULES: tuple[CombinationRule, ...] = (
    CombinationRule(
        "mean10", "equal-weight mean of all ten models", _nothing, _mean(tuple(ENSEMBLE_ALIASES))
    ),
    CombinationRule(
        "median10", "median of all ten models", _nothing, _median(tuple(ENSEMBLE_ALIASES))
    ),
    CombinationRule(
        "mean8", "mean without Naive and SeasonalNaive", _nothing, _mean(WITHOUT_NAIVE)
    ),
    CombinationRule(
        "median8", "median without Naive and SeasonalNaive", _nothing, _median(WITHOUT_NAIVE)
    ),
    CombinationRule("pair", "mean of AutoETS and Theta", _nothing, _mean(PAIR)),
    CombinationRule(
        "routed_pair",
        "smooth/erratic: mean of AutoETS and Theta; otherwise: mean of the Croston family",
        _nothing,
        _routed(PAIR, CROSTON),
    ),
    CombinationRule(
        "routed_mean8",
        "smooth/erratic: mean8; otherwise: mean of the Croston family",
        _nothing,
        _routed(WITHOUT_NAIVE, CROSTON),
    ),
    CombinationRule(
        "nnls",
        "per demand class: convex non-negative least-squares stacking weights fitted on CV",
        _stacking_fit,
        _stacking_apply,
    ),
)
RULE_BY_NAME = {rule.name: rule for rule in RULES}


@dataclass(frozen=True)
class RuleSelection:
    """The CV table and the rule it picks."""

    name: str
    description: str
    scores: pd.DataFrame  # rule, window, rmsse, wape, n_series
    ranking: pd.DataFrame  # rule, rmsse, wape (window means), sorted by rmsse
    state: dict | None  # fitted stacking weights of the selected rule


def _first_training_day(paths: Paths) -> pd.Timestamp:
    sales = (paths.interim / "sales_long.parquet").as_posix()
    con = connect(paths)
    try:
        day = con.sql(f"SELECT MIN(ds) FROM read_parquet('{sales}')").fetchall()[0][0]
    finally:
        con.close()
    return pd.Timestamp(day)


def _prepare_window(paths: Paths, block: pd.DataFrame, first_day: pd.Timestamp) -> pd.DataFrame:
    """One CV window, sorted, with its demand class and in-sample scale per row."""
    cutoff = pd.Timestamp(block["cutoff"].iloc[0])
    block = block.sort_values(["unique_id", "ds"], ignore_index=True)
    ids = sorted(block["unique_id"].unique())
    days = (cutoff.normalize() - first_day.normalize()).days + 1  # days up to the cutoff
    history = load_history_matrix(paths, unique_ids=ids, max_days=days)
    scales = pd.Series(trimmed_scales(history.mat), index=pd.Index(history.unique_ids))
    with Warehouse.open(paths) as wh:  # the class sees no day after the cutoff
        classes = series_classes(wh.con, paths, before=cutoff + pd.Timedelta(days=1))
    enriched = block.merge(classes, on="unique_id", how="left", validate="many_to_one")
    if enriched["sb_class"].isna().any():
        raise ValueError("a sampled series has no demand class — warehouse incomplete?")
    enriched["scale"] = enriched["unique_id"].map(scales).to_numpy(dtype=np.float64)
    return enriched


def _score(block: pd.DataFrame, point: np.ndarray) -> dict[str, float]:
    """Mean RMSSE over scored series and WAPE over scored rows.

    A series is scored when its in-sample scale exists (history not flat
    zero) — the same rule the official metric applies.
    """
    positions = block.groupby("unique_id", sort=False).indices
    scale_by_series = block.groupby("unique_id", sort=False)["scale"].first()
    usable = np.isfinite(scale_by_series) & (scale_by_series > 0)
    actual = block["y"].to_numpy(dtype=np.float64)
    squared = (actual - point) ** 2
    rmsse = [
        np.sqrt(squared[positions[uid]].mean()) / scale_by_series[uid]
        for uid in scale_by_series.index[usable]
    ]
    keep = block["unique_id"].isin(scale_by_series.index[usable]).to_numpy()
    total = actual[keep].sum()
    return {
        "rmsse": float(np.mean(rmsse)) if rmsse else float("nan"),
        "wape": float(np.abs(actual - point)[keep].sum() / total) if total > 0 else float("nan"),
        "n_series": len(rmsse),
    }


def _prepare_windows(paths: Paths) -> tuple[pd.DataFrame, dict]:
    """All CV windows prepared once (classes and scales are the expensive part)."""
    cv = load_cv(paths)
    first_day = _first_training_day(paths)
    return cv, {
        cutoff: _prepare_window(paths, cv[cv["cutoff"] == cutoff], first_day)
        for cutoff in sorted(cv["cutoff"].unique())
    }


def cv_rule_scores(
    paths: Paths, rules: tuple[CombinationRule, ...] = RULES
) -> tuple[pd.DataFrame, dict]:
    """Score every rule on every CV window (stacking leave-one-window-out)."""
    _, windows = _prepare_windows(paths)
    rows = []
    for cutoff, block in windows.items():
        for rule in rules:
            state = None
            if rule.fit is not _nothing and len(windows) > 1:
                others = pd.concat(
                    [b for c, b in windows.items() if c != cutoff], ignore_index=True
                )
                state = rule.fit(others, others["sb_class"])
            point = rule.apply(block, block["sb_class"], state)
            rows.append(
                {
                    "rule": rule.name,
                    "window": cutoff.strftime("%Y-%m-%d"),
                    **_score(block, point),
                }
            )
    scores = pd.DataFrame(rows)
    if scores.empty:
        raise ValueError("no CV windows found")
    return scores, windows


def select_rule(paths: Paths, rules: tuple[CombinationRule, ...] = RULES) -> RuleSelection:
    """Pick the rule with the lowest CV RMSSE; fit its state on all windows."""
    scores, windows = cv_rule_scores(paths, rules)
    ranking = (
        scores.groupby("rule", sort=False)[["rmsse", "wape"]]
        .mean()
        .sort_values("rmsse")
        .reset_index()
    )
    rule = RULE_BY_NAME[str(ranking.iloc[0]["rule"])]
    state = None
    if rule.fit is not _nothing:
        every = pd.concat(list(windows.values()), ignore_index=True)
        state = rule.fit(every, every["sb_class"])
    return RuleSelection(
        name=rule.name,
        description=rule.description,
        scores=scores,
        ranking=ranking,
        state=state,
    )


def apply_rule(paths: Paths, selection: RuleSelection) -> pd.DataFrame:
    """The selected rule's point forecast for every series of the validation round."""
    rule = RULE_BY_NAME[selection.name]
    fcst = load_final_forecasts(paths)
    with Warehouse.open(paths) as wh:
        classes = series_classes(wh.con, paths)  # whole training history
    merged = fcst.merge(classes, on="unique_id", how="left", validate="many_to_one")
    if merged["sb_class"].isna().any():
        raise ValueError("a series of the final forecast has no demand class")
    point = rule.apply(merged, merged["sb_class"], selection.state)
    return pd.DataFrame({"unique_id": merged["unique_id"], "ds": merged["ds"], SELECTED: point})


def write_selection(paths: Paths, selection: RuleSelection) -> pd.DataFrame:
    """Write ``cv_rule_scores.csv``, ``selected_rule.json``, ``selected_point.parquet``."""
    out_dir = paths.processed
    out_dir.mkdir(parents=True, exist_ok=True)
    selection.scores.to_csv(out_dir / RULES_FILE, index=False)
    top = selection.ranking.iloc[0]
    payload = {
        "rule": selection.name,
        "description": selection.description,
        "criterion": CRITERION,
        "cv_rmsse": float(top["rmsse"]),
        "cv_wape": float(top["wape"]),
        "windows": sorted(selection.scores["window"].unique().tolist()),
        "ranking": selection.ranking.to_dict(orient="records"),
        "stacking_weights": {
            name: weights.tolist() for name, weights in (selection.state or {}).items()
        },
    }
    (out_dir / CHOICE_FILE).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    point = apply_rule(paths, selection)
    point.to_parquet(out_dir / SELECTED_FILE, index=False)
    return point
