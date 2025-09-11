# app/models/src/seasonal_naive.py
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import ForecastModel
from ..registry import register_model


@register_model(style=("--", "C5"))
class SeasonalNaiveModel(ForecastModel):
    """
    Seasonal Naive: y_{t+h} = y_{t+h-12}.
    """

    def fit(self, full_df, seasonal_pivot=None):
        self._sp = seasonal_pivot if seasonal_pivot is not None else pd.DataFrame()
        self._train_years = getattr(self.config, "train_years", [])
        self._last_date = pd.to_datetime(full_df["ds"]).max()

    def predict(self, periods):
        idx = pd.date_range(
            self._last_date + pd.offsets.MonthBegin(1), periods=periods, freq="MS"
        )
        if periods <= 0:
            return pd.DataFrame(
                {"forecast": [], "ci_lower": [], "ci_upper": []},
                index=pd.DatetimeIndex([], name="ds"),
            )

        fy = self.config.forecast_year
        past_years = [y for y in self._train_years if y < fy]
        ref_year = max(past_years) if len(past_years) else fy - 1

        if self._sp is None or self._sp.empty or ref_year not in self._sp.columns:
            return pd.DataFrame(
                {
                    "forecast": np.full(periods, np.nan),
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                },
                index=idx,
            ).rename_axis("ds")

        base = self._sp[ref_year].sort_index()
        fc = []
        for ds in idx:
            m = int(ds.month)
            v = base.get(m, np.nan)
            if np.isnan(v) and past_years:
                hist_vals = self._sp.loc[m, past_years].values
                v = np.nanmean(hist_vals) if len(hist_vals) else np.nan
            fc.append(float(v) if np.isfinite(v) else np.nan)

        return pd.DataFrame(
            {"forecast": fc, "ci_lower": fc, "ci_upper": fc}, index=idx
        ).rename_axis("ds")
