# tests/conftest.py
"""
Global pytest fixtures and helpers.

- Builds a small, deterministic synthetic dataset with clear yearly seasonality.
- Creates a SeriesState via the LocationDataAdapter.
- Provides a ForecastConfig tuned for tests (fast models, small grids, no Excel).
- Uses a temporary output directory for pipeline/store IO.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import pytest

from app.adapters.location_adapter import (
    LocationData,
    LocationDataAdapter,
    LocationDataAdapterConfig,
)
from app.domain import SeriesState
from app.pipeline import ForecastConfig
from app.storage.store import ForecastStore


# ---------- Synthetic data generation ----------

def _synthetic_year(months=12, base=100.0, amp=25.0, noise=3.0, seed=0) -> Dict[int, float]:
    rng = np.random.RandomState(seed)
    out = {}
    for m in range(1, months + 1):
        seasonal = base + amp * np.sin(2 * np.pi * (m - 1) / 12.0)
        y = max(0.0, seasonal + rng.normal(0.0, noise))
        out[m] = float(round(y, 2))
    return out


def build_location_data(years=(2021, 2022, 2023, 2024, 2025)) -> LocationData:
    """
    Build a nested dict in the exact shape expected by LocationDataAdapter.
    For the forecast year (2025), deliberately leave some months missing (NaN) to simulate the task.
    """
    repo: LocationData = {
        "HQ": {"Actual": {}, "Budget": {}},
        "EU": {"Actual": {}, "Budget": {}},
    }
    seeds = {
        "HQ": {2021: 1, 2022: 2, 2023: 3, 2024: 4, 2025: 5},
        "EU": {2021: 7, 2022: 8, 2023: 9, 2024: 10, 2025: 11},
    }
    for loc in repo.keys():
        for y in years:
            repo[loc]["Actual"][y] = _synthetic_year(seed=seeds[loc][y])
            # zero-out (i.e., missing) some 2025 months – adapter will convert zeros→NaN for fy
            if y == 2025:
                for m in (1, 2, 3, 7, 8):  # "missing" months this year
                    repo[loc]["Actual"][y][m] = 0.0
        # optional budgets (not used by tests, but ensure shape correctness)
        repo[loc]["Budget"][2025] = {m: v * 1.05 for m, v in repo[loc]["Actual"][2024].items()}
    return repo


# ---------- Pytest fixtures ----------

@pytest.fixture(scope="session")
def forecast_year() -> int:
    return 2025


@pytest.fixture(scope="session")
def location_data(forecast_year) -> LocationData:
    return build_location_data(years=(2021, 2022, 2023, 2024, forecast_year))


@pytest.fixture(scope="session")
def adapter_cfg(forecast_year) -> LocationDataAdapterConfig:
    return LocationDataAdapterConfig(forecast_year=forecast_year, treat_zero_as_missing_in_forecast_year=True)


@pytest.fixture(scope="session")
def series_state_HQ(location_data, adapter_cfg) -> SeriesState:
    """
    Canonical SeriesState for HQ built through the Adapter under test.
    """
    return LocationDataAdapter(adapter_cfg).adapt(location_data, "HQ")


@pytest.fixture(scope="session")
def series_state_EU(location_data, adapter_cfg) -> SeriesState:
    return LocationDataAdapter(adapter_cfg).adapt(location_data, "EU")


@pytest.fixture(scope="session")
def fast_config(forecast_year) -> ForecastConfig:
    """
    Test-optimized ForecastConfig:
      - Restrict models/grids
      - Disable Excel workbook writing to reduce IO surface area
      - Single job (parallel_jobs=1) to avoid manager overhead on CI
    """
    cfg = ForecastConfig(
        forecast_year=forecast_year,
        random_state=123,
        log_level="WARNING",
        external_log_level="ERROR",
        configure_logging=False,
        models=[
            # Keep models deterministic & fast; Prophet/NP are environment optional
            "SeasonalNaive",
            "MonteCarlo",
            "HoltWinters",
            "ARIMA",
        ],
        aggregator_mode="AUTO_CC",
        validation_tail_months=4,
        overfit_ratio_tol=0.50,  # slightly relaxed to avoid flakiness
        overfit_abs_tol=0.10,
        # Tight search spaces for speed
        arima_p=range(0, 2),
        arima_d=range(0, 2),
        arima_q=range(0, 2),
        parallel_jobs=1,
        mc_simulations=500,      # fast bootstrap for tests
        write_excel_results=False,
        show_progress=False,
    )
    return cfg


@pytest.fixture()
def tmp_outdir(tmp_path) -> str:
    """
    Temporary base output directory for forecast artifacts per test.
    """
    d = tmp_path / "forecasts"
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


@pytest.fixture()
def forecast_store(tmp_outdir) -> ForecastStore:
    return ForecastStore(base_dir=tmp_outdir)
