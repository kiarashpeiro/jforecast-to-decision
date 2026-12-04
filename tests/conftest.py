"""Shared test fixtures: a tiny synthetic M5-schema dataset.

Mirrors the official M5 file layout — wide sales CSV with ``d_N`` day columns,
ids carrying the ``_validation`` / ``_evaluation`` round suffix, a calendar
with the ``d`` → ``date`` mapping, weekly sell prices — so every ingest,
warehouse, weights and matrix test runs without network access in well under
a second.
"""

from __future__ import annotations

import datetime as dt

import duckdb
import numpy as np
import pandas as pd
import pytest

from jforecast.config import Paths

START_DATE = dt.date(2011, 1, 29)  # official M5 calendar start

# item, dept, cat, store, state, d_1 … d_7 — hand-computed demand
_SERIES: tuple[tuple[object, ...], ...] = (
    ("FOO_1", "FOOD_1", "FOOD", "CA_1", "CA", 0, 2, 1, 3, 0, 5, 1),
    ("FOO_2", "FOOD_1", "FOOD", "CA_1", "CA", 1, 0, 0, 0, 0, 0, 0),
    ("FOO_1", "FOOD_1", "FOOD", "TX_1", "TX", 3, 3, 3, 3, 3, 3, 3),
    ("FOO_2", "FOOD_1", "FOOD", "TX_1", "TX", 0, 1, 2, 3, 4, 5, 6),
)
_EXTRA_DAY: tuple[int, ...] = (2, 0, 3, 7)  # d_8, only in the evaluation file


def _m5_wide_rows(
    suffix: str = "",
    extra_day: bool = False,
) -> tuple[list[str], list[list[str | int]]]:
    """2 stores × 2 items × 7 days (8 with ``extra_day``) of hand-computed demand.

    ``suffix`` mirrors the real M5 layout: the training file labels every id
    ``…_validation`` and the evaluation file ``…_evaluation``.
    """
    n_days = 8 if extra_day else 7
    header = [
        "id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
        *[f"d_{i}" for i in range(1, n_days + 1)],
    ]
    rows = []
    for k, (item, dept, cat, store, state, *days) in enumerate(_SERIES):
        if extra_day:
            days = [*days, _EXTRA_DAY[k]]
        rows.append([f"{item}_{store}{suffix}", item, dept, cat, store, state, *days])
    return header, rows


def _calendar_rows(n_days: int = 7) -> tuple[list[str], list[list[str | int]]]:
    header = [
        "date",
        "wm_yr_wk",
        "weekday",
        "wday",
        "month",
        "year",
        "d",
        "event_name_1",
        "event_type_1",
        "event_name_2",
        "event_type_2",
        "snap_CA",
        "snap_TX",
        "snap_WI",
    ]
    rows = []
    for i in range(1, n_days + 1):
        date = START_DATE + dt.timedelta(days=i - 1)
        rows.append(
            [
                date.isoformat(),
                11101 + (i - 1) // 7,
                date.strftime("%A"),
                (i % 7) + 1,
                date.month,
                date.year,
                f"d_{i}",
                "EventA" if i == 3 else "",
                "Sport" if i == 3 else "",
                "",
                "",
                1 if i % 2 else 0,
                0,
                1 if i > 5 else 0,
            ]
        )
    return header, rows


def _write_csv(path, header: list[str], rows: list[list[object]]) -> None:
    path.write_text(
        "\n".join([",".join(header)] + [",".join(str(c) for c in r) for r in rows]),
        encoding="utf-8",
    )


def _write_fixture(paths: Paths, evaluation: bool) -> Paths:
    """Write the tiny M5 dataset (optionally including the evaluation file)."""
    paths = Paths.from_root(paths.root).ensure_dirs()
    _write_csv(paths.raw / "sales_train_validation.csv", *_m5_wide_rows("_validation"))
    if evaluation:
        _write_csv(
            paths.raw / "sales_train_evaluation.csv", *_m5_wide_rows("_evaluation", extra_day=True)
        )
    _write_csv(paths.raw / "calendar.csv", *_calendar_rows(8 if evaluation else 7))

    # Prices: every (store, item) gets a price in week 11101 — all 7 fixture
    # days fall in that week, so the full window is valvable (dollar sales).
    _write_csv(
        paths.raw / "sell_prices.csv",
        ["store_id", "item_id", "wm_yr_wk", "sell_price"],
        [
            ["CA_1", "FOO_1", "11101", "2.5"],
            ["CA_1", "FOO_1", "11102", "2.0"],
            ["CA_1", "FOO_2", "11101", "10.0"],
            ["TX_1", "FOO_1", "11101", "2.7"],
            ["TX_1", "FOO_2", "11101", "4.0"],
        ],
    )
    return paths


@pytest.fixture()
def tiny_m5_root(tmp_path) -> Paths:
    """Write the tiny M5 dataset into a temp root and return its Paths."""
    return _write_fixture(Paths.from_root(tmp_path), evaluation=False)


@pytest.fixture()
def tiny_parquet_store(tiny_m5_root: Paths) -> Paths:
    """Run the ingest once for warehouse / weights / matrix tests."""
    from jforecast.data.ingest import ingest

    ingest(tiny_m5_root)
    return tiny_m5_root


@pytest.fixture()
def tiny_full_store(tmp_path) -> Paths:
    """Ingest including the evaluation file: ``sales_long_full`` holds d_1…d_8."""
    from jforecast.data.ingest import ingest

    paths = _write_fixture(Paths.from_root(tmp_path), evaluation=True)
    ingest(paths, evaluation=True)
    return paths


@pytest.fixture()
def tiny_wh(tiny_parquet_store: Paths) -> duckdb.DuckDBPyConnection:
    from jforecast.warehouse.duckdb_warehouse import Warehouse

    wh = Warehouse.open(tiny_parquet_store)
    yield wh.con
    wh.close()


# ---------------------------------------------------------------- synthetic store
# 420 training days + 28 scored days, 2 stores × 6 items. Long enough for a
# 365-day warm-up and a 365-day scenario window; demand patterns span the
# Syntetos–Boylan classes.

STORES = ("CA_1", "TX_1")
ITEMS: tuple[tuple[str, str, str], ...] = (
    # item, dept, category
    ("FOO_1", "FOODS_1", "FOODS"),
    ("FOO_2", "FOODS_1", "FOODS"),
    ("FOO_3", "FOODS_1", "FOODS"),
    ("FOO_4", "FOODS_1", "FOODS"),
    ("HOB_1", "HOBBIES_1", "HOBBIES"),
    ("HOB_2", "HOBBIES_1", "HOBBIES"),
)
TRAIN_DAYS = 420
SCORED_DAYS = 28
BASE_PRICE = {"FOO_1": 2.5, "FOO_2": 4.0, "FOO_3": 3.0, "FOO_4": 1.5, "HOB_1": 8.0, "HOB_2": 20.0}


def _series_days(item: str, rng) -> np.ndarray:
    """448 days of demand for one item (one row per store, seeded by store)."""
    if item == "FOO_1":  # smooth: dense, moderately variable
        return rng.poisson(4.0, 448).astype(float)
    if item == "FOO_2":  # intermittent: 20 % of the days, two units at a time
        return (rng.random(448) < 0.2) * 2.0
    if item == "FOO_3":  # dormant: sold only during the first 50 days
        return np.where(np.arange(448) < 50, rng.poisson(1.0, 448), 0.0).astype(float)
    if item == "FOO_4":  # perfectly regular: two units every day
        return np.full(448, 2.0)
    if item == "HOB_1":  # lumpy: rare, size-varying (CV² of the sizes ≈ 2.9)
        size = rng.choice([1.0, 1.0, 1.0, 1.0, 24.0], 448)
        return np.where(rng.random(448) < 0.1, size, 0.0)
    return rng.poisson(10.0, 448).astype(float)  # HOB_2: dense, high volume


def write_synthetic_store(paths: Paths, holdout_scale: float = 1.0, seed: int = 0) -> Paths:
    """Write a synthetic M5-layout dataset (train + evaluation files).

    ``holdout_scale`` multiplies the demand of the 28 scored days — the
    policy build must not change with it (no look-ahead). Prices after the
    training boundary are ten times higher, so a leak would show.
    """
    paths = Paths.from_root(paths.root).ensure_dirs()
    total = TRAIN_DAYS + SCORED_DAYS
    rng = np.random.default_rng(seed)
    state = {"CA_1": "CA", "TX_1": "TX"}
    days = {}
    for store in STORES:
        for item, _, _ in ITEMS:
            values = _series_days(item, rng)
            values[TRAIN_DAYS:] *= holdout_scale
            days[(store, item)] = values

    def header(n_days: int) -> list[str]:
        return [
            "id",
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
            *[f"d_{i}" for i in range(1, n_days + 1)],
        ]

    for name, suffix, n_days in (
        ("sales_train_validation.csv", "_validation", TRAIN_DAYS),
        ("sales_train_evaluation.csv", "_evaluation", total),
    ):
        rows = [
            [
                f"{item}_{store}{suffix}",
                item,
                dept,
                cat,
                store,
                state[store],
                *days[(store, item)][:n_days].astype(int).tolist(),
            ]
            for store in STORES
            for item, dept, cat in ITEMS
        ]
        _write_csv(paths.raw / name, header(n_days), rows)

    calendar_header, calendar_rows = _calendar_rows(total)
    _write_csv(paths.raw / "calendar.csv", calendar_header, calendar_rows)

    boundary_week = 11101 + (TRAIN_DAYS - 1) // 7
    price_rows = []
    last_week = 11101 + (total - 1) // 7
    for store in STORES:
        for item, _, _ in ITEMS:
            base = BASE_PRICE[item]
            for week in range(11101, last_week + 1):
                if item == "FOO_3" and week > 11103:
                    continue  # priced only at launch: an old price must be used
                if item == "HOB_2" and week <= boundary_week:
                    continue  # never priced before the boundary: imputed
                price = base * (10.0 if week > boundary_week else 1.0)
                price_rows.append([store, item, str(week), f"{price:.2f}"])
    _write_csv(
        paths.raw / "sell_prices.csv", ["store_id", "item_id", "wm_yr_wk", "sell_price"], price_rows
    )
    return paths


@pytest.fixture()
def store_writer():
    """Factory: write + ingest a synthetic store (with scored days and forecasts).

    ``store_writer(root, holdout_scale=…)`` returns the ingested ``Paths``;
    the keyword arguments go to :func:`write_synthetic_store`.
    """
    from jforecast.data.ingest import ingest

    def _write(root, **kwargs) -> Paths:
        paths = write_synthetic_store(Paths.from_root(root), **kwargs)
        ingest(paths, evaluation=True)
        write_synthetic_forecasts(paths)
        return paths

    return _write


@pytest.fixture()
def synthetic_store(tmp_path, store_writer) -> Paths:
    """Ingested synthetic store with the evaluation file (scored days available)."""
    return store_writer(tmp_path)


def write_synthetic_forecasts(paths: Paths) -> dict[str, float]:
    """Final-horizon forecast frames for every series of the synthetic store.

    Model ``k`` forecasts ``rate × (1 + 0.05 k)`` for an item, so the mean
    ensemble forecast is ``rate × 1.225`` — the number the tests expect as
    the policy layer's demand rate.
    """
    from jforecast.forecasting.models import ENSEMBLE_ALIASES

    rate = {"FOO_1": 4.0, "FOO_2": 0.4, "FOO_3": 0.0, "FOO_4": 2.0, "HOB_1": 0.4, "HOB_2": 10.0}
    items = pd.read_parquet(paths.interim / "items.parquet")
    calendar = pd.read_parquet(paths.interim / "calendar.parquet")
    last = pd.read_parquet(paths.interim / "sales_long.parquet")["ds"].max()
    horizon = calendar.loc[calendar["date"] > last, "date"].reset_index(drop=True)
    assert len(horizon) == SCORED_DAYS
    for dept, ids in items.groupby("dept_id"):
        frames = [
            pd.DataFrame(
                {
                    "unique_id": uid,
                    "ds": horizon,
                    **{
                        model: rate[item] * (1.0 + 0.05 * k)
                        for k, model in enumerate(ENSEMBLE_ALIASES)
                    },
                }
            )
            for uid, item in zip(ids["unique_id"], ids["item_id"], strict=True)
        ]
        pd.concat(frames, ignore_index=True).to_parquet(
            paths.processed / f"final_{dept}.parquet", index=False
        )
    return {f"{item}_{store}": rate[item] for store in STORES for item, _, _ in ITEMS}
