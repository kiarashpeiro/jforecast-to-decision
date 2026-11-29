"""The StatsForecast ensemble for M5 daily retail demand.

Composition (10 models), chosen for zero-inflated daily retail demand:

- Classical: ``Naive``, ``SeasonalNaive(7)``, ``SES``, ``AutoETS(7)``, ``Theta(7)``
- Intermittent-demand specialists: ``CrostonClassic``, ``CrostonSBA``,
  ``ADIDA``, ``IMAPA``, ``TSB``

Design notes (verified against StatsForecast 2.x sources):

- The intermittent specialists produce point forecasts only; their prediction
  intervals are *conformal* (``ConformalIntervals``), computed by internal
  rolling-origin CV on the training data. Intervals therefore require
  ``level`` at forecast time and ≥ ``2·h + 1`` observations per series.
- ``fallback_model`` replaces any per-series failure with a SeasonalNaive
  forecast (inheriting the failed model's alias so columns stay aligned).
- Targets are cast to float32 (StatsForecast's ``GroupedArray`` would do it
  anyway); this halves memory on the 58M-row M5 long table.
- On Windows, StatsForecast parallelism uses spawn: all run entry points live
  behind ``if __name__ == "__main__"`` guards (CLI launcher scripts generated
  by pip/uv carry the same guard), so ``n_jobs > 1`` is safe.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from statsforecast import StatsForecast
from statsforecast.models import (
    ADIDA,
    IMAPA,
    TSB,
    AutoETS,
    CrostonClassic,
    CrostonSBA,
    Naive,
    SeasonalNaive,
    SimpleExponentialSmoothing,
    Theta,
)
from statsforecast.utils import ConformalIntervals

if TYPE_CHECKING:
    import pandas as pd

ENSEMBLE_ALIASES: tuple[str, ...] = (
    "Naive",
    "SeasonalNaive",
    "SES",
    "AutoETS",
    "Theta",
    "CrostonClassic",
    "CrostonSBA",
    "ADIDA",
    "IMAPA",
    "TSB",
)

#: The official M5 seasonality: daily data, weekly (7-day) pattern dominant.
SEASON_LENGTH = 7


def build_ensemble(
    h: int = 28,
    n_jobs: int = 1,
    conformal: bool = True,
    with_arima: bool = False,
) -> StatsForecast:
    """Build the ensemble.

    ``conformal=False`` skips prediction intervals entirely (used in unit tests
    with series shorter than the ``2·h + 1`` conformal minimum). ``with_arima``
    adds ``AutoARIMA(7)`` — exact on the pilot, but an order of magnitude
    slower at full M5 scale, so it is opt-in.
    """
    ci = ConformalIntervals(h=h, n_windows=2) if conformal else None

    models: list = [
        Naive(alias="Naive", prediction_intervals=ci),
        SeasonalNaive(season_length=SEASON_LENGTH, alias="SeasonalNaive",
                      prediction_intervals=ci),
        SimpleExponentialSmoothing(alpha=0.1, alias="SES", prediction_intervals=ci),
        AutoETS(season_length=SEASON_LENGTH, alias="AutoETS", prediction_intervals=ci),
        Theta(season_length=SEASON_LENGTH, alias="Theta", prediction_intervals=ci),
        CrostonClassic(alias="CrostonClassic", prediction_intervals=ci),
        CrostonSBA(alias="CrostonSBA", prediction_intervals=ci),
        ADIDA(alias="ADIDA", prediction_intervals=ci),
        IMAPA(alias="IMAPA", prediction_intervals=ci),
        TSB(alpha_d=0.2, alpha_p=0.2, alias="TSB", prediction_intervals=ci),
    ]
    if with_arima:
        from statsforecast.models import AutoARIMA

        models.append(AutoARIMA(season_length=SEASON_LENGTH, alias="AutoARIMA",
                                prediction_intervals=ci))

    return StatsForecast(
        models=models,
        freq="D",
        n_jobs=n_jobs,
        fallback_model=SeasonalNaive(season_length=SEASON_LENGTH, alias="SeasonalNaive"),
    )


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Project to the StatsForecast contract (``unique_id``/``ds``/``y``) with float32 y."""
    out = df[["unique_id", "ds", "y"]].copy()
    out["ds"] = out["ds"].astype("datetime64[ns]")
    out["y"] = out["y"].astype("float32")
    return out
