"""
Confirm OOF uses robust MAPE (ignores zero-actual positions) — no infs/NaNs when zeros present.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.models import ModelController
from app.pipeline import ForecastConfig
from app.domain import SeriesState


def _build_series_state_with_zeros() -> SeriesState:
    # Create 3 years history (2022-2024) with some zeros; forecast year 2025
    idx = pd.date_range("2022-01-01", periods=36, freq="MS")
    y = []
    for i, ds in enumerate(idx):
        base = 100 + 10 * np.sin(2 * np.pi * (ds.month - 1) / 12.0)
        val = base if (i % 7 != 0) else 0.0  # inject zeros periodically
        y.append(float(val))
    df = pd.DataFrame({"ds": idx, "y": y})

    fy = 2025
    months = range(1, 13)
    pivot = (
        df.assign(year=df["ds"].dt.year, month=df["ds"].dt.month)
        .pivot_table(index="month", columns="year", values="y", aggfunc="first")
        .reindex(index=months)
        .astype(float)
    )
    pivot[fy] = np.nan
    all_years = [y for y in sorted(pivot.columns.astype(int).tolist()) if y <= fy]
    hist_years = [y for y in all_years if y < fy]
    seasonal_pivot_all = pivot[all_years]
    seasonal_pivot_base = pivot[hist_years]

    return SeriesState(
        series_id="T0",
        forecast_year=fy,
        full_df_all=df.copy(),
        seasonal_pivot_all=seasonal_pivot_all,
        full_df_base=df[df["ds"].dt.year < fy].copy(),
        seasonal_pivot_base=seasonal_pivot_base,
        history_years=hist_years,
        last_observed_date=df["ds"].max(),
    )


def test_oof_mape_is_robust():
    state = _build_series_state_with_zeros()
    cfg = ForecastConfig(
        forecast_year=state.forecast_year,
        models=["SeasonalNaive"],  # fast/deterministic
        configure_logging=False,
        show_progress=False,
        parallel_jobs=1,
        write_excel_results=False,
    )
    mc = ModelController(cfg)
    bundle = mc.build_oof(state)
    # Ensure robust MAPE did not blow up to inf/NaN despite zeros in actuals
    for v in bundle.avg_mape.values():
        assert np.isfinite(v)
