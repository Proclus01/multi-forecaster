# app/domain.py
"""
Canonical data types and forecast operator contracts (open-source friendly).

- SeriesState (B): canonical, model-ready view of a single univariate series.
- ForecastResult (B'): forecasted frame with ensemble + per-model outputs + bounds.
- ForecastOperator (F): abstract operator mapping SeriesState -> ForecastResult.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    """

    df_fc: pd.DataFrame
    df_lo: pd.DataFrame
    df_hi: pd.DataFrame

    def annual_summary(self) -> Tuple[float, float, float]:
        annual = float(np.nansum(self.df_fc["Ensemble"].values))
        annual_l = float(np.nansum(self.df_lo["Ensemble"].values))
        annual_h = float(np.nansum(self.df_hi["Ensemble"].values))
        return annual, annual_l, annual_h


class ForecastOperator:
    """
    Abstract forecast operator mapping SeriesState -> ForecastResult.
    """

    def fit(self, B: SeriesState) -> "ForecastOperator":
        return self

    def forecast(self, B: SeriesState) -> ForecastResult:
        raise NotImplementedError("Implement in subclasses")
