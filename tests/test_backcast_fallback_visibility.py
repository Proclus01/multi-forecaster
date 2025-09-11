# tests/test_backcast_fallback_visibility.py
"""
Test: Backcast fallback visibility for early FY missing months.

Purpose
-------
- When early months of the forecast year are missing but later months exist (i.e.,
  last_observed_date is mid-year or later), the pipeline currently fills the early
  missing months via month-of-year fallbacks (not a true backcast).
- This test validates two aspects (to be implemented):
  1) The operator logs an INFO message indicating that early-FY missing months will
     be filled via fallback rather than backcast modeling.
  2) The resulting forecast frame includes those early months with finite per-model
     values, confirming the fallback fill.

Notes
-----
- The INFO log expectation will fail until the logging is added to app/pipeline.py
  (operator.forecast or pipeline.run).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
import pandas as pd
import pytest

from app.domain import SeriesState
from app.pipeline import ForecastPipeline, ForecastConfig


def _build_state_with_early_fy_gaps(forecast_year: int = 2025) -> SeriesState:
    """
    Construct a SeriesState where months 1–3 in the forecast year are missing,
    while months 4–8 are present, resulting in last_observed_date at August.

    History includes two prior full years to keep models deterministic and fast.
    """
    rng = np.random.RandomState(0)
    # History: 2023-2024
    hist_idx = pd.date_range("2023-01-01", periods=24, freq="MS")
    hist_vals = [100.0 + 10 * np.sin(2 * np.pi * (i % 12) / 12.0) for i in range(24)]
    hist_df = pd.DataFrame({"ds": hist_idx, "y": hist_vals})

    # Forecast year: present months 4..8 only; months 1..3 are missing
    fy_present_months = [4, 5, 6, 7, 8]
    fy_rows: List[dict] = []
    for m in fy_present_months:
        ds = pd.to_datetime(f"{forecast_year}-{m:02d}-01")
        val = 100.0 + 5.0 * np.cos(2 * np.pi * (m - 1) / 12.0)
        fy_rows.append({"ds": ds, "y": float(max(0.0, val))})
    fy_df = pd.DataFrame(fy_rows)

    full_df_all = pd.concat([hist_df, fy_df], ignore_index=True).sort_values("ds")
    full_df_base = full_df_all[full_df_all["ds"].dt.year < forecast_year].copy()

    months = range(1, 13)
    pivot = (
        full_df_all.assign(
            year=full_df_all["ds"].dt.year, month=full_df_all["ds"].dt.month
        )
        .pivot_table(index="month", columns="year", values="y", aggfunc="first")
        .reindex(index=months)
        .astype(float)
    )
    # Ensure missing months 1..3 are NaN
    for m in (1, 2, 3):
        pivot.loc[m, forecast_year] = np.nan

    all_years = [
        y for y in sorted(pivot.columns.astype(int).tolist()) if y <= forecast_year
    ]
    hist_years = [y for y in all_years if y < forecast_year]

    seasonal_pivot_all = pivot[all_years]
    seasonal_pivot_base = pivot[hist_years]
    last_observed_date = full_df_all["ds"].max()

    return SeriesState(
        series_id="FY_GAPS",
        forecast_year=forecast_year,
        full_df_all=full_df_all,
        seasonal_pivot_all=seasonal_pivot_all,
        full_df_base=full_df_base,
        seasonal_pivot_base=seasonal_pivot_base,
        history_years=hist_years,
        last_observed_date=last_observed_date,
    )


def test_backcast_fallback_is_logged_and_values_present(
    tmp_path, caplog: pytest.LogCaptureFixture
):
    """
    Expectation (post-implementation):
    - An INFO log explicitly states that early-FY missing months will be filled via
      month-of-year fallback (not backcast).
    - The result includes months 1..3 with finite per-model values.
    """
    state = _build_state_with_early_fy_gaps(2025)
    cfg = ForecastConfig(
        forecast_year=state.forecast_year,
        models=["SeasonalNaive"],  # fast, deterministic
        aggregator_mode="FIXED",
        aggregator="SIMPLE_MEAN",
        configure_logging=False,
        show_progress=False,
        write_excel_results=False,
    )
    pipe = ForecastPipeline(cfg)

    caplog.set_level(logging.INFO)
    result = pipe.run(state, save_dir=str(tmp_path / "out"))

    # Verify early months are present and per-model values are finite
    early_ds = [pd.to_datetime(f"{state.forecast_year}-{m:02d}-01") for m in (1, 2, 3)]
    # df_fc contains Ensemble + per-model cols; SeasonalNaive column should exist
    assert "SeasonalNaive" in result.df_fc.columns
    for ds in early_ds:
        assert ds in result.df_fc.index
        assert np.isfinite(float(result.df_fc.loc[ds, "SeasonalNaive"]))

    # Verify an INFO log was emitted (content string defined by the implementation)
    # We look for a generic phrase; adjust to exact message in implementation.
    assert (
        "Backcast disabled" in caplog.text
        or "filled via month-of-year fallback" in caplog.text
    )
