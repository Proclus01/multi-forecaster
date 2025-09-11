# tests/test_models_backtest_mape_zero_safe.py
"""
Test: Robust MAPE in model backtest should be finite even when the test-year actuals contain zeros.

Purpose
-------
- Enforces the recommendation to replace sklearn.metrics.mean_absolute_percentage_error
  with app.core.metrics.mape inside ForecastModel.backtest.
- We construct a small dataset where the backtest year includes several zero actuals.
- Using the robust MAPE (which ignores zero-actual positions) must yield a finite value.

Notes
-----
- This test will fail until models/base.py switches to the robust MAPE helper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
import pytest

from app.models.src.seasonal_naive import SeasonalNaiveModel


@dataclass
class _BacktestConfig:
    """
    Minimal configuration for the SeasonalNaiveModel during backtest.

    Attributes
    ----------
    backtest_year : int
        Year that will be used as the 'test' fold in ForecastModel.backtest.
    forecast_year : int
        Passed to model for internal logic; we set it equal to backtest_year here.
    month_fallback_stat : str
        Defines fallback statistic for month-of-year patching (kept for completeness).
    """

    backtest_year: int
    forecast_year: int
    month_fallback_stat: str = "mean"


def _build_history_with_zeros(backtest_year: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a tidy history and seasonal pivot where the backtest_year (e.g., 2024)
    contains some zero actuals, and the previous year is non-zero so predictions
    will differ at those zero positions (exercising division by zero behavior).

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        (full_df, seasonal_pivot) suitable for ForecastModel.backtest(...)
    """
    train_year = backtest_year - 1
    idx_train = pd.date_range(f"{train_year}-01-01", periods=12, freq="MS")
    idx_test = pd.date_range(f"{backtest_year}-01-01", periods=12, freq="MS")

    # Non-zero seasonal pattern for train year
    base = 100.0
    train_vals = [base + 5 * np.sin(2 * np.pi * (i) / 12.0) for i in range(12)]

    # Test year with zeros at a few months (2, 5, 8), non-zero elsewhere
    test_vals = []
    for i in range(12):
        if (i + 1) in (2, 5, 8):
            test_vals.append(0.0)
        else:
            test_vals.append(base + 3 * np.cos(2 * np.pi * (i) / 12.0))

    df = pd.DataFrame(
        {"ds": list(idx_train) + list(idx_test), "y": train_vals + test_vals}
    )

    pivot = (
        df.assign(year=df["ds"].dt.year, month=df["ds"].dt.month)
        .pivot_table(index="month", columns="year", values="y", aggfunc="first")
        .reindex(index=range(1, 13))
        .astype(float)
    )
    return df, pivot


def test_backtest_mape_is_finite_with_zeros():
    """
    The backtest should yield a finite MAPE with zeros in actuals when robust MAPE is used.
    """
    backtest_year = 2024
    full_df, seasonal_pivot = _build_history_with_zeros(backtest_year)

    cfg = _BacktestConfig(backtest_year=backtest_year, forecast_year=backtest_year)
    model = SeasonalNaiveModel("SeasonalNaive", cfg)

    res = model.backtest(full_df=full_df, seasonal_pivot=seasonal_pivot)

    # Enforce that MAPE is finite (robust metric ignores zero-actual positions)
    assert np.isfinite(res["MAPE"]), f"MAPE is not finite: {res['MAPE']}"
    # RMSE should also be finite by construction
    assert np.isfinite(res["RMSE"]), f"RMSE is not finite: {res['RMSE']}"
