# app/core/metrics.py
"""
Core metric helpers for model evaluation and ensemble weighting.

This module exposes:
- SMAPE, MAPE, MASE, RMSE
- a utility to choose a weighting metric per configuration

Fixes
-----
- smape: now ignores positions where either actual or forecast is non‑finite
  (NaN/inf); returns NaN only when there is no finite overlap. This makes
  SMAPE robust to partial‑history gaps while preserving semantics.
- mape: ignores zero‑actual positions, divides by (|a| + eps) for robustness,
  and now also drops positions where either actual or forecast is non‑finite.
- mase: masks out non‑finite positions consistently before computing MAE terms.
  When the naïve MAE over the masked slice is ~0 (e.g., perfect naïve), fall
  back to the canonical scale = mean absolute first‑difference of the masked
  actuals so MASE remains finite and meaningful.
"""

from __future__ import annotations

from typing import Callable, Iterable
import numpy as np


def smape(a: Iterable[float], f: Iterable[float], eps: float = 1e-9) -> float:
    """
    Symmetric Mean Absolute Percentage Error.

    Behavior
    --------
    - Robust to values near zero through an `eps` stabilizer in the denominator.
    - Ignores positions where either `actual` or `forecast` is non‑finite
      (NaN/inf). Returns NaN only if no finite overlap exists.

    Parameters
    ----------
    a : Iterable[float]
        Actual values.
    f : Iterable[float]
        Forecast values.
    eps : float
        Small constant added to the denominator for numerical stability.

    Returns
    -------
    float
        SMAPE in [0, +inf) or NaN when there is no finite overlap.
    """
    a_arr = np.array(a, dtype=float)
    f_arr = np.array(f, dtype=float)
    mask = np.isfinite(a_arr) & np.isfinite(f_arr)
    if not np.any(mask):
        return float("nan")
    a_m = a_arr[mask]
    f_m = f_arr[mask]
    denom = np.abs(a_m) + np.abs(f_m) + eps
    return float(np.mean(2.0 * np.abs(f_m - a_m) / denom))


def mape(a: Iterable[float], f: Iterable[float], eps: float = 1e-9) -> float:
    """
    Mean Absolute Percentage Error.

    Rules
    -----
    - Positions where |actual| <= eps are ignored.
    - Positions where either `actual` or `forecast` is non‑finite are ignored.
    - For retained positions, divide by (|actual| + eps) for robustness.

    Returns
    -------
    float
        MAPE in [0, +inf) or NaN when there is no evaluable overlap.
    """
    a_arr = np.array(a, dtype=float)
    f_arr = np.array(f, dtype=float)
    mask = (np.abs(a_arr) > eps) & np.isfinite(a_arr) & np.isfinite(f_arr)
    if not np.any(mask):
        return float("nan")
    a_m = a_arr[mask]
    f_m = f_arr[mask]
    denom = np.abs(a_m) + eps
    return float(np.mean(np.abs(f_m - a_m) / denom))


def mase(
    actual: Iterable[float],
    forecast: Iterable[float],
    naive_forecast: Iterable[float],
    eps: float = 1e-9,
) -> float:
    """
    Mean Absolute Scaled Error.

    Behavior
    --------
    - Computes MASE over positions where all three series (actual, forecast,
      naive_forecast) are finite.
    - If the provided naïve MAE over the masked slice is (near) zero, falls
      back to the canonical MASE scale: mean absolute first‑difference of the
      masked `actual` array (provided the masked length >= 2). Returns NaN if
      there is no evaluable overlap after masking or the scale is degenerate.

    Returns
    -------
    float
        MASE >= 0 or NaN when undefined.
    """
    a_arr = np.array(actual, dtype=float)
    f_arr = np.array(forecast, dtype=float)
    n_arr = np.array(naive_forecast, dtype=float)

    mask = np.isfinite(a_arr) & np.isfinite(f_arr) & np.isfinite(n_arr)
    if not np.any(mask):
        return float("nan")

    a_m = a_arr[mask]
    f_m = f_arr[mask]
    n_m = n_arr[mask]

    mae_f = float(np.mean(np.abs(a_m - f_m)))
    mae_naive = float(np.mean(np.abs(a_m - n_m)))

    if mae_naive <= eps:
        # Canonical scale: mean absolute first difference of actuals (masked slice)
        if a_m.size >= 2:
            scale = float(np.mean(np.abs(np.diff(a_m))))
        else:
            scale = 0.0
        if scale <= eps:
            return float("nan")
        return mae_f / scale

    return mae_f / (mae_naive + eps)


def rmse(a: Iterable[float], f: Iterable[float]) -> float:
    """
    Root Mean Squared Error.

    Notes
    -----
    - Positions where either `actual` or `forecast` is non‑finite will propagate
      NaNs. For overlap-evaluations where inputs are pre-aligned and finite,
      this is the desired behavior.
    """
    a_arr = np.array(a, dtype=float)
    f_arr = np.array(f, dtype=float)
    return float(np.sqrt(np.mean((f_arr - a_arr) ** 2)))


def choose_weighting_metric(
    name: str, eps: float
) -> Callable[[Iterable[float], Iterable[float], Iterable[float]], float]:
    """
    Returns a callable that consumes (actual, forecast, naive) and computes an error.
    Name can be "SMAPE", "MAPE", or "COMPOSITE" (0.5*SMAPE + 0.5*MASE).

    Notes
    -----
    - The returned functions inherit the robust masking behavior described above.
    """

    def metric_smape(a, f, n):
        del n
        return smape(a, f, eps=eps)

    def metric_mape(a, f, n):
        del n
        return mape(a, f, eps=eps)

    def metric_composite(a, f, n):
        return 0.5 * smape(a, f, eps=eps) + 0.5 * mase(a, f, n, eps=eps)

    name_u = (name or "SMAPE").upper()
    if name_u == "MAPE":
        return metric_mape
    if name_u == "COMPOSITE":
        return metric_composite
    return metric_smape
