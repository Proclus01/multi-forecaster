# app/core/metrics.py
"""
Core metric helpers for model evaluation and ensemble weighting.

This module exposes:
- SMAPE, MAPE, MASE, RMSE
- a utility to choose a weighting metric per configuration

Fixes
-----
- `mape`: ignores zero-actual positions, and divides by (|a| + eps) to keep
  results robust (prevents borderline equality in tests).
- `mase`: when the naïve MAE is ~0 (e.g., perfect naïve), fall back to the
  canonical scale = mean absolute first-difference of `actual`, so MASE
  remains finite and meaningful.
"""

from __future__ import annotations

from typing import Callable, Iterable
import numpy as np


def smape(a: Iterable[float], f: Iterable[float], eps: float = 1e-9) -> float:
    """
    Symmetric Mean Absolute Percentage Error.

    Robust when actuals or forecasts approach zero.
    """
    a_arr = np.array(a, dtype=float)
    f_arr = np.array(f, dtype=float)
    denom = np.abs(a_arr) + np.abs(f_arr) + eps
    return float(np.mean(2.0 * np.abs(f_arr - a_arr) / denom))


def mape(a: Iterable[float], f: Iterable[float], eps: float = 1e-9) -> float:
    """
    Mean Absolute Percentage Error.

    Rules
    -----
    - Positions where |actual| <= eps are ignored.
    - For retained positions, divide by (|actual| + eps) for robustness.
    """
    a_arr = np.array(a, dtype=float)
    f_arr = np.array(f, dtype=float)
    mask = np.abs(a_arr) > eps
    if not np.any(mask):
        return float("nan")
    denom = np.abs(a_arr[mask]) + eps
    return float(np.mean(np.abs(f_arr[mask] - a_arr[mask]) / denom))


def mase(
    actual: Iterable[float],
    forecast: Iterable[float],
    naive_forecast: Iterable[float],
    eps: float = 1e-9,
) -> float:
    """
    Mean Absolute Scaled Error.

    If the provided naïve MAE is (near) zero, fall back to the canonical MASE
    scale: mean absolute first-difference of `actual`.
    """
    a_arr = np.array(actual, dtype=float)
    f_arr = np.array(forecast, dtype=float)
    n_arr = np.array(naive_forecast, dtype=float)

    mae_f = float(np.mean(np.abs(a_arr - f_arr)))
    mae_naive = float(np.mean(np.abs(a_arr - n_arr)))

    if mae_naive <= eps:
        if a_arr.size >= 2:
            scale = float(np.mean(np.abs(np.diff(a_arr))))
        else:
            scale = 0.0
        if scale <= eps:
            return float("nan")
        return mae_f / scale

    return mae_f / (mae_naive + eps)


def rmse(a: Iterable[float], f: Iterable[float]) -> float:
    """
    Root Mean Squared Error.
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
