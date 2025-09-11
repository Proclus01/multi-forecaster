"""
Verify per‑model fill behavior in full_year_df according to the new flag
(write_model_actuals_in_full_year).
"""

import numpy as np
import pandas as pd

from app.adapters.location_adapter import LocationDataAdapter, LocationDataAdapterConfig
from app.pipeline import ForecastPipeline, ForecastConfig
from tests.conftest import build_location_data


def test_full_year_model_fill_behaviors(tmp_path):
    # Build state from synthetic location data
    year = 2025
    data = build_location_data(years=(2021, 2022, 2023, 2024, year))
    state = LocationDataAdapter(LocationDataAdapterConfig(forecast_year=year)).adapt(
        data, "HQ"
    )

    # Identify months with known actuals in FY
    known_months = state.seasonal_pivot_all[year].dropna().index.tolist()
    known_ds = [pd.to_datetime(f"{year}-{int(m):02d}-01") for m in known_months]

    # Run pipeline with model fill = actuals
    cfg_a = ForecastConfig(
        forecast_year=year,
        models=["SeasonalNaive"],
        configure_logging=False,
        show_progress=False,
        write_excel_results=False,
        write_full_year_output=True,
        write_model_actuals_in_full_year=True,
    )
    pipe_a = ForecastPipeline(cfg_a)
    res_a = pipe_a.run(state, save_dir=str(tmp_path / "outA"))
    # Per-model columns are filled with actuals for known months
    model_cols = [
        c
        for c in res_a.full_year_df.columns
        if c not in ["Ensemble", "High_Midpoint", "Low_Midpoint"]
    ]
    for ds in known_ds:
        for c in model_cols:
            assert np.isfinite(res_a.full_year_df.loc[ds, c])

    # Run pipeline with model fill = blank
    cfg_b = ForecastConfig(
        forecast_year=year,
        models=["SeasonalNaive"],
        configure_logging=False,
        show_progress=False,
        write_excel_results=False,
        write_full_year_output=True,
        write_model_actuals_in_full_year=False,
    )
    pipe_b = ForecastPipeline(cfg_b)
    res_b = pipe_b.run(state, save_dir=str(tmp_path / "outB"))
    for ds in known_ds:
        for c in model_cols:
            assert np.isnan(float(res_b.full_year_df.loc[ds, c]))
