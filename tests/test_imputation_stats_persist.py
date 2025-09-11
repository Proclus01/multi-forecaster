# tests/test_imputation_stats_persist.py
"""
Test: Stacker imputation diagnostics are persisted and round-trip from the store.

Purpose
-------
- After aggregating with a stacker (e.g., RidgeStackingFunctional), the pipeline
  should persist the last imputation diagnostics (percentage of cells/rows imputed,
  missing columns added, etc.) into the saved state.
- This test verifies that the saved state contains an imputation_stats dictionary with
  expected numeric fields.

Notes
-----
- The test will fail until app/pipeline.py is updated to capture and persist
  functional._last_imputation_stats into the state (e.g., under "imputation_stats").
"""

from __future__ import annotations

from typing import Set

import numpy as np
import pandas as pd

from app.adapters.location_adapter import LocationDataAdapter, LocationDataAdapterConfig
from app.pipeline import ForecastPipeline, ForecastConfig
from app.storage.store import ForecastStore
from tests.conftest import build_location_data


def test_imputation_stats_round_trip(tmp_path):
    # Build a realistic SeriesState using the LocationDataAdapter fixture logic
    year = 2025
    data = build_location_data(years=(2021, 2022, 2023, 2024, year))
    state = LocationDataAdapter(LocationDataAdapterConfig(forecast_year=year)).adapt(
        data, "HQ"
    )

    # Use Ridge stacker to exercise imputation pipeline (even if no imputation occurs,
    # the stats should be present and persisted)
    cfg = ForecastConfig(
        forecast_year=year,
        models=["SeasonalNaive", "MonteCarlo"],  # two simple models
        aggregator_mode="FIXED",
        aggregator="RIDGE_STACKING",
        ridge_non_negative=False,
        configure_logging=False,
        show_progress=False,
        write_excel_results=False,
    )
    pipe = ForecastPipeline(cfg)
    result = pipe.run(state, save_dir=str(tmp_path / "out"))

    # Load the saved state and verify imputation stats presence and shape
    store = ForecastStore(base_dir=str(tmp_path / "out"))
    rid = store.get_latest(state.series_id, state.forecast_year)
    assert rid is not None
    saved_state = store.load_state(state.series_id, state.forecast_year, rid)
    assert isinstance(saved_state, dict)

    # Expect an 'imputation_stats' entry containing a dictionary with key metrics
    assert "imputation_stats" in saved_state and isinstance(
        saved_state["imputation_stats"], dict
    )
    stats = saved_state["imputation_stats"]

    required_keys: Set[str] = {
        "cells_total",
        "cells_imputed",
        "pct_cells_imputed",
        "rows_total",
        "rows_fully_imputed",
        "pct_rows_fully_imputed",
        "missing_columns_added",
    }
    assert required_keys.issubset(stats.keys())
    # Values should be numeric and non-negative
    for k in required_keys:
        v = float(stats[k])
        assert v >= 0.0
