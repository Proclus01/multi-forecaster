# app/domain.py
"""
Canonical data types and forecast operator contracts (open-source friendly).

Updates (2025-09-11)
--------------------
- ForecastResult gains optional fields to support full‑year roll‑ups without
  breaking existing callers:
    * full_year_df: optional DataFrame (12 months) combining actuals (where known)
      with forecasts for missing months. Columns should mirror df_fc minimal needs
      and include at least 'Ensemble'. Optional: per-month bounds in
      full_year_lo/full_year_hi if provided by the pipeline/operator.
    * annual_total/annual_low/annual_high: optional precomputed annual aggregates
      for the full year. If present, annual_summary() will prefer these values.
- The existing annual_summary() remains backward-compatible:
  * If annual_total is provided, returns those values.
  * Else sums the Ensemble, df_lo, df_hi over df_fc index (legacy behavior),
    which may be a partial-year sum (only forecasted months).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd


@dataclass
class SeriesState:
    """
    Canonical representation of a single time series for forecasting.

    Attributes
    ----------
    series_id : str
        Identifier for the series (e.g., location name).
    forecast_year : int
        Target forecast year (e.g., 2025).
    full_df_all : pd.DataFrame
        Tidy table with columns ['ds','y'] (ds = month-start timestamps).
    seasonal_pivot_all : pd.DataFrame
        Optional months × years pivot of actuals for models that need seasonality reference.
    full_df_base : pd.DataFrame
        Tidy actuals strictly before forecast_year.
    seasonal_pivot_base : pd.DataFrame
        Months × years pivot strictly before forecast_year.
    history_years : List[int]
        Years available strictly before forecast_year.
    last_observed_date : pd.Timestamp
        Latest actual timestamp in history.
    """

    series_id: str
    forecast_year: int
    full_df_all: pd.DataFrame
    seasonal_pivot_all: pd.DataFrame
    full_df_base: pd.DataFrame
    seasonal_pivot_base: pd.DataFrame
    history_years: List[int]
    last_observed_date: pd.Timestamp


@dataclass
class ForecastResult:
    """
    Output frame of the operator: per-month ensemble and per-model forecasts with CIs.

    Columns in df_fc include:
        - 'Ensemble'
        - per-model columns (matching model names)
        - 'High_Midpoint', 'Low_Midpoint'
    df_lo/df_hi contain at least the 'Ensemble' bound columns.

    All indices are DatetimeIndex with freq=MS (month starts).

    Optional fields (2025-09-11)
    ----------------------------
    - full_year_df: a 12-row frame for the forecast year that combines actuals
      (when available) with forecasts for missing months. Should include 'Ensemble'.
    - full_year_lo/full_year_hi: optional bound frames aligned to full_year_df.
    - annual_total/annual_low/annual_high: optional full-year aggregates to be
      preferred by annual_summary() when provided.
    """

    df_fc: pd.DataFrame
    df_lo: pd.DataFrame
    df_hi: pd.DataFrame

    # Optional full-year roll-up (populated by the pipeline/operator when enabled)
    full_year_df: Optional[pd.DataFrame] = None
    full_year_lo: Optional[pd.DataFrame] = None
    full_year_hi: Optional[pd.DataFrame] = None

    # Optional precomputed annual totals (preferred when present)
    annual_total: Optional[float] = None
    annual_low: Optional[float] = None
    annual_high: Optional[float] = None

    def annual_summary(self) -> Tuple[float, float, float]:
        """
        Annual totals for the Ensemble (mid), low, and high.

        Preference order:
        1) If precomputed annual_total/low/high are provided, return them.
        2) If full-year frames exist, sum over 12 months.
        3) Fallback to the legacy behavior: sum over df_fc/df_lo/df_hi indices
           (typically only the forecasted missing months).
        """
        # Preferred: precomputed values
        if (
            self.annual_total is not None
            and self.annual_low is not None
            and self.annual_high is not None
        ):
            return (
                float(self.annual_total),
                float(self.annual_low),
                float(self.annual_high),
            )

        # Next best: full-year DataFrames
        if self.full_year_df is not None:
            annual = float(np.nansum(self.full_year_df["Ensemble"].values))
            if (
                self.full_year_lo is not None
                and "Ensemble" in self.full_year_lo.columns
            ):
                annual_l = float(np.nansum(self.full_year_lo["Ensemble"].values))
            else:
                annual_l = float("nan")
            if (
                self.full_year_hi is not None
                and "Ensemble" in self.full_year_hi.columns
            ):
                annual_h = float(np.nansum(self.full_year_hi["Ensemble"].values))
            else:
                annual_h = float("nan")
            return annual, annual_l, annual_h

        # Legacy fallback (partial-year)
        annual = float(np.nansum(self.df_fc["Ensemble"].values))
        annual_l = (
            float(np.nansum(self.df_lo["Ensemble"].values))
            if "Ensemble" in self.df_lo.columns
            else float("nan")
        )
        annual_h = (
            float(np.nansum(self.df_hi["Ensemble"].values))
            if "Ensemble" in self.df_hi.columns
            else float("nan")
        )
        return annual, annual_l, annual_h


class ForecastOperator:
    """
    Abstract forecast operator mapping SeriesState -> ForecastResult.
    """

    def fit(self, B: SeriesState) -> "ForecastOperator":
        return self

    def forecast(self, B: SeriesState) -> ForecastResult:
        raise NotImplementedError("Implement in subclasses")
