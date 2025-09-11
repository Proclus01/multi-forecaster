# tests/test_oof_partial_gaps.py
"""
OOF should remain robust when historical years have partial-month gaps.

Expectations
-----------
- build_oof should yield finite per-model predictions (gaps are patched via
  month-of-year fallbacks).
- The 'actual' column in oof_df may legitimately contain NaNs where history
  has gaps; this preserves chronological alignment for holdout selection.
- Metrics dictionaries should contain finite values (robust metrics + masking
  in stacker .fit handle non-finite targets correctly).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.models import ModelController
from app.pipeline import ForecastConfig
from app.domain import SeriesState


def _build_series_state_partial_gaps() -> SeriesState:
    # History: 2022-2024, with some NaNs in each historical year; forecast year 2025 (all NaN)
    idx = pd.date_range("2022-01-01", periods=36, freq="MS")
    rng = np.random.RandomState(123)
    y = []
    for i, ds in enumerate(idx):
        base = 100 + 10 * np.sin(2 * np.pi * (ds.month - 1) / 12.0)
        noise = rng.normal(0.0, 2.0)
        val = max(0.0, base + noise)
        y.append(float(val))
    df = pd.DataFrame({"ds": idx, "y": y})

    # Introduce gaps: set a few months per year to NaN
    gaps = {(2022, 3), (2022, 7), (2023, 2), (2023, 11), (2024, 5)}
    mask = df["ds"].apply(lambda d: (d.year, d.month) in gaps)
    df.loc[mask, "y"] = np.nan

    fy = 2025
    months = range(1, 13)
    pivot = (
        df.assign(year=df["ds"].dt.year, month=df["ds"].dt.month)
        .pivot_table(index="month", columns="year", values="y", aggfunc="first")
        .reindex(index=months)
        .astype(float)
    )
    # Ensure forecast-year column exists with NaNs to force forecasting
    pivot[fy] = np.nan
    all_years = [y for y in sorted(pivot.columns.astype(int).tolist()) if y <= fy]
    hist_years = [y for y in all_years if y < fy]
    seasonal_pivot_all = pivot[all_years]
    seasonal_pivot_base = pivot[hist_years]

    full_df_all = df[df["ds"].dt.year <= fy].copy()
    full_df_base = df[df["ds"].dt.year < fy].copy()

    return SeriesState(
        series_id="PG",
        forecast_year=fy,
        full_df_all=full_df_all,
        seasonal_pivot_all=seasonal_pivot_all,
        full_df_base=full_df_base,
        seasonal_pivot_base=seasonal_pivot_base,
        history_years=hist_years,
        last_observed_date=full_df_all["ds"].max(),
    )


def test_oof_handles_partial_gaps():
    state = _build_series_state_partial_gaps()
    cfg = ForecastConfig(
        forecast_year=state.forecast_year,
        models=["SeasonalNaive", "MonteCarlo"],
        configure_logging=False,
        show_progress=False,
        parallel_jobs=1,
        write_excel_results=False,
        mc_simulations=200,
    )
    mc = ModelController(cfg)
    bundle = mc.build_oof(state)

    # oof_df can be empty for short histories; otherwise:
    if not bundle.oof_df.empty:
        assert "actual" in bundle.oof_df.columns

        # All per-model prediction columns should be finite.
        model_cols = [c for c in bundle.oof_df.columns if c != "actual"]
        assert np.isfinite(bundle.oof_df[model_cols].values).all()

        # The 'actual' column may contain NaNs for gap months, but should have some finite values too.
        assert bundle.oof_df["actual"].notna().sum() > 0

        # Shapes remain consistent
        assert bundle.X.shape[1] == len(mc.model_names)
        assert bundle.X.shape[0] == bundle.y.shape[0]

    # Metrics should be finite (robust definitions + masking)
    for v in bundle.avg_mape.values():
        assert np.isfinite(v)
    for v in bundle.avg_smape.values():
        assert np.isfinite(v)
    for v in bundle.avg_mase.values():
        assert np.isfinite(v)
