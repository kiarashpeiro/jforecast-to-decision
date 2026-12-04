"""Forecast metrics — the M5 definitions, and no MAPE.

All functions are vectorized over numpy matrices (series × time):

- **WAPE** = Σ|y − ŷ| / Σ|y| — volume-weighted, well-defined on zero actuals.
  MAPE is deliberately absent: it is undefined on the zero-demand days that
  dominate retail data and penalizes under-forecasts far more than
  over-forecasts, which biases model selection on intermittent series.
- **RMSSE** = RMSE(horizon) / scale, with the M5 scale
  ``sqrt( mean( (y_t − y_{t−1})² ) )`` over the history *before* the scored
  window, trimmed at the first non-zero day (see
  :func:`jforecast.forecasting.wrmsse.trimmed_scales` for the official
  per-level variant).
"""

from __future__ import annotations

import numpy as np

from jforecast.forecasting.wrmsse import trimmed_scales


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Weighted Absolute Percentage Error over a scored window.

    ``actual`` and ``predicted`` are aligned arrays. Returns NaN when the
    actual volume is zero (the ratio is undefined).
    """
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape:
        raise ValueError(f"shape mismatch: {actual.shape} vs {predicted.shape}")
    total = actual.sum()
    if total == 0:
        return float("nan")
    return float(np.abs(actual - predicted).sum() / total)


def rmsse_scale(history: np.ndarray, season_length: int = 1) -> np.ndarray:
    """Per-series RMSSE denominator (``history`` is series × days).

    With the M5 default ``season_length = 1`` this is exactly the committee's
    scale (:func:`trimmed_scales`). A seasonal step ``s > 1`` is offered for
    diagnostics only — it is *not* the official metric.

    Rows whose (trimmed) history is constant yield NaN: they cannot be scored.
    """
    history = np.asarray(history, dtype=np.float64)
    if history.ndim != 2:
        raise ValueError("history must be 2-D (series × days)")
    if season_length == 1:
        return trimmed_scales(history)
    if history.shape[1] <= season_length:
        raise ValueError("history must have more days than the seasonal step")
    nonzero = history > 0
    starts = np.where(nonzero.any(axis=1), nonzero.argmax(axis=1), 0)
    scales = np.full(history.shape[0], np.nan)
    for i, s in enumerate(starts):
        trimmed = history[i, s:]
        if trimmed.size <= season_length:
            continue
        denom = np.mean((trimmed[season_length:] - trimmed[:-season_length]) ** 2)
        if denom > 0:
            scales[i] = np.sqrt(denom)
    return scales


def rmsse(actual: np.ndarray, predicted: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-series RMSSE from aligned horizon arrays and a pre-computed scale."""
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape or actual.shape[0] != scale.shape[0]:
        raise ValueError("actual/predicted must align; scale must have one entry per series")
    rmse = np.sqrt(np.mean((actual - predicted) ** 2, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return rmse / np.asarray(scale, dtype=np.float64)
