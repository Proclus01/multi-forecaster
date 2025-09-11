# app/adapters/location_adapter.py
"""
Adapter that converts a hierarchical location_data structure (data.py) into a canonical SeriesState.

Updates (2025-09-11)
--------------------
- Default forecast_year now uses the current UTC year to avoid aging defaults.
- Documentation clarified. Behavior remains backward-compatible; tests typically
  pass an explicit forecast_year via fixtures.

This isolates any business-specific naming and rules from the open-source core.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict

import numpy as np
import pandas as pd

from ..domain import SeriesState


LocationData = Dict[
    str, Dict[str, Dict[int, Dict[int, float]]]
]  # same as your data.py type alias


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
    """

    forecast_year: int = field(default_factory=lambda: datetime.utcnow().year)
    treat_zero_as_missing_in_forecast_year: bool = True


class LocationDataAdapter:
    """
    Transforms location_data[location] into a SeriesState with canonical shapes.
    """

    def __init__(self, cfg: LocationDataAdapterConfig):
        self.cfg = cfg

    def adapt(self, data_repo: LocationData, location: str) -> SeriesState:
        if location not in data_repo:
            raise KeyError(f"Unknown location: {location}")
        raw = data_repo[location]
        if isinstance(raw, dict) and ("Actual" not in raw or not raw["Actual"]):
            raise ValueError("NO_ACTUAL_DATA")

        months = range(1, 12 + 1)
        df = pd.DataFrame(index=months)
        df.index.name = "month"

        for cat in ("Actual", "Budget"):
            if cat not in raw:
                continue
            for yr, month_map in raw[cat].items():
                col = f"{yr}_{cat}"
                df[col] = [month_map.get(m, np.nan) for m in months]

        fy = self.cfg.forecast_year
        actual_cols = [c for c in df.columns if c.endswith("_Actual")]
        years = sorted(int(c.split("_")[0]) for c in actual_cols)
        all_years = [y for y in years if y <= fy]

        seasonal_pivot_all = pd.DataFrame(index=df.index, dtype=float)
        seasonal_pivot_all.index.name = "month"
        for y in all_years:
            col = f"{y}_Actual"
            s = df[col].astype(float)
            if y == fy and self.cfg.treat_zero_as_missing_in_forecast_year:
                s = s.replace(0, np.nan)
            seasonal_pivot_all[y] = s

        # Build tidy history excluding NaNs robustly
        recs_all = [
            {"ds": pd.to_datetime(f"{y}-{int(m):02d}-01"), "y": float(v)}
            for y in all_years
            for m, v in seasonal_pivot_all[y].items()
            if pd.notna(v)  # robust NaN check across dtypes
        ]
        full_df_all = pd.DataFrame(recs_all).sort_values("ds").reset_index(drop=True)
        # Defensive: drop any residual NaNs and ensure order
        full_df_all = (
            full_df_all.dropna(subset=["y"]).sort_values("ds").reset_index(drop=True)
        )

        history_years = [y for y in all_years if y < fy]
        seasonal_pivot_base = seasonal_pivot_all[history_years]
        full_df_base = full_df_all[full_df_all["ds"].dt.year < fy].copy()

        last_observed_date = pd.to_datetime(full_df_all["ds"]).max()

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
