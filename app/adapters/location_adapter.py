# app/adapters/location_adapter.py
"""
Adapter that converts a hierarchical location_data structure (data.py) into a canonical SeriesState.

Updates (2025-09-11)
--------------------
- Default forecast_year now uses the current UTC year to avoid aging defaults.
- Documentation clarified. Behavior remains backward-compatible; tests typically
  pass an explicit forecast_year via fixtures.
- New: ensure_forecast_year_column behavior
  The adapter now guarantees that the seasonal pivot includes a column for the
  requested forecast_year even if no Actuals exist for that year in the source
  data. The inserted column is NaN-only and used downstream purely as a signal
  that all 12 months require forecasting. This mirrors the CSV CLI behavior and
  prevents KeyError when the pipeline indexes pivot[forecast_year].

Design notes
------------
- The injected forecast-year column (when absent) is NaN-only, excluded from
  training years (history_years), and will not pollute model training.
- When Actuals do exist for forecast_year, behavior is unchanged. If zeros are
  used upstream to encode missing for the current year, you can opt into
  treat_zero_as_missing_in_forecast_year=True to coerce zeros to NaN for that
  year only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict

import numpy as np
import pandas as pd

from ..domain import SeriesState


# Public type alias mirroring your data.py structure
LocationData = Dict[str, Dict[str, Dict[int, Dict[int, float]]]]


@dataclass
class LocationDataAdapterConfig:
    """
    Configuration for LocationDataAdapter.

    Parameters
    ----------
    forecast_year : int
        Target forecast year; defaults to the current UTC year for freshness.
    treat_zero_as_missing_in_forecast_year : bool
        For the forecast year only, treat zeros as missing (NaN). This is useful
        when upstream systems encode "missing" as 0.0, while historical years
        contain valid zeros infrequently or never.
    ensure_forecast_year_column : bool
        If True (default), ensure the seasonal pivot has a forecast_year column
        even when no Actuals exist for that year. The column will be inserted as
        all-NaN values and sorted by year along with other columns. This makes
        downstream logic robust when indexing pivot[forecast_year].
    """

    forecast_year: int = field(default_factory=lambda: datetime.utcnow().year)
    treat_zero_as_missing_in_forecast_year: bool = True
    ensure_forecast_year_column: bool = True


class LocationDataAdapter:
    """
    Transforms location_data[location] into a SeriesState with canonical shapes.

    Responsibilities
    ----------------
    - Build a tidy monthly history (full_df_all) with strictly finite 'y' values.
    - Construct months×years seasonal pivots for:
        * seasonal_pivot_all: all years <= forecast_year
        * seasonal_pivot_base: strictly years < forecast_year (training-only)
    - Guarantee a forecast_year column exists in seasonal_pivot_all when
      ensure_forecast_year_column=True, even if no Actuals exist for that year.
    """

    def __init__(self, cfg: LocationDataAdapterConfig):
        self.cfg = cfg

    def adapt(self, data_repo: LocationData, location: str) -> SeriesState:
        """
        Convert a hierarchical dictionary into a canonical SeriesState.

        Parameters
        ----------
        data_repo : LocationData
            Mapping location -> {"Actual": {year: {month: value}}, "Budget": {...}}.
        location : str
            Key present in `data_repo`.

        Returns
        -------
        SeriesState
            Canonical state used by the rest of the pipeline.
        """
        if location not in data_repo:
            raise KeyError(f"Unknown location: {location}")

        raw = data_repo[location]
        if isinstance(raw, dict) and ("Actual" not in raw or not raw["Actual"]):
            # Require at least some Actuals in history for model training / stats
            raise ValueError("NO_ACTUAL_DATA")

        # Build a wide month-indexed frame of all known Actual/Budget columns
        months = range(1, 12 + 1)
        df = pd.DataFrame(index=months)
        df.index.name = "month"

        for cat in ("Actual", "Budget"):
            if cat not in raw:
                continue
            for yr, month_map in raw[cat].items():
                col = f"{int(yr)}_{cat}"
                # Map 1..12 explicitly; missing months become NaN
                df[col] = [float(month_map.get(m, np.nan)) for m in months]

        # Determine years present in Actuals and filter to <= forecast_year
        fy = int(self.cfg.forecast_year)
        actual_cols = [c for c in df.columns if c.endswith("_Actual")]
        years = sorted(int(c.split("_")[0]) for c in actual_cols)
        all_years = [y for y in years if y <= fy]

        # Seasonal (months × years) pivot for Actuals up to <= forecast year
        seasonal_pivot_all = pd.DataFrame(index=df.index, dtype=float)
        seasonal_pivot_all.index.name = "month"

        for y in all_years:
            col = f"{y}_Actual"
            s = df[col].astype(float)
            # Optionally treat zeros in the forecast year as missing (NaN)
            if y == fy and self.cfg.treat_zero_as_missing_in_forecast_year:
                s = s.replace(0.0, np.nan)
            seasonal_pivot_all[y] = s

        # NEW: ensure the forecast_year column exists (all-NaN) to signal missing months
        # when there are no Actuals for that year in the source. This prevents KeyError
        # later in the pipeline when it indexes pivot[forecast_year].
        if (
            self.cfg.ensure_forecast_year_column
            and fy not in seasonal_pivot_all.columns
        ):
            seasonal_pivot_all[fy] = np.nan

        # Keep year columns sorted for stable downstream behavior
        if len(seasonal_pivot_all.columns) > 1:
            seasonal_pivot_all = seasonal_pivot_all.reindex(
                columns=sorted(seasonal_pivot_all.columns)
            )

        # Build tidy history across all years <= fy (excluding NaNs robustly)
        recs_all = [
            {"ds": pd.to_datetime(f"{y}-{int(m):02d}-01"), "y": float(v)}
            for y in seasonal_pivot_all.columns.astype(int).tolist()
            for m, v in seasonal_pivot_all[y].items()
            if pd.notna(v)  # robust NaN check across dtypes
        ]
        full_df_all = pd.DataFrame(recs_all).sort_values("ds").reset_index(drop=True)
        # Defensive: drop residual NaNs and enforce ordering
        full_df_all = (
            full_df_all.dropna(subset=["y"]).sort_values("ds").reset_index(drop=True)
        )

        # Training-only years are strictly < forecast year
        history_years = [
            y for y in seasonal_pivot_all.columns.astype(int).tolist() if y < fy
        ]
        seasonal_pivot_base = (
            seasonal_pivot_all[history_years]
            if history_years
            else seasonal_pivot_all.iloc[:, :0]
        )
        full_df_base = full_df_all[full_df_all["ds"].dt.year < fy].copy()

        # Last observed actual date across all <= fy actuals
        last_observed_date = (
            pd.to_datetime(full_df_all["ds"]).max()
            if not full_df_all.empty
            else pd.to_datetime("NaT")
        )

        return SeriesState(
            series_id=location,
            forecast_year=fy,
            full_df_all=full_df_all,
            seasonal_pivot_all=seasonal_pivot_all,
            full_df_base=full_df_base,
            seasonal_pivot_base=seasonal_pivot_base,
            history_years=history_years,
            last_observed_date=last_observed_date,
        )
