# app/models/src/seasonal_naive.py
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from ..base import ForecastModel
from ..registry import register_model


@register_model(style=("--", "C5"))
class SeasonalNaiveModel(ForecastModel):
    """
    Seasonal Naive: y_{t+h} = y_{t+h-12}, with resilient fallbacks:
      1) Same month from the most recent available training year
      2) Same month from earlier training years (most recent first)
      3) Month-of-year mean across training years
      4) 0.0 as a last resort (to avoid NaNs)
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
        past_years: List[int] = [y for y in self._train_years if y < fy]
        ref_year = max(past_years) if past_years else fy - 1

        # Precompute month means across past years
        month_means = None
        if self._sp is not None and not self._sp.empty and past_years:
            try:
                month_means = self._sp.loc[:, past_years].mean(axis=1).astype(float)
            except Exception:
                month_means = None

        def _value_for_month(m: int) -> float:
            # 1) same month in the reference year
            if (
                self._sp is not None
                and not self._sp.empty
                and ref_year in self._sp.columns
            ):
                try:
                    v = float(self._sp.loc[m, ref_year])
                    if np.isfinite(v):
                        return v
                except Exception:
                    pass
            # 2) walk earlier years (most recent first)
            for y in sorted(past_years, reverse=True):
                try:
                    v = float(self._sp.loc[m, y])
                    if np.isfinite(v):
                        return v
                except Exception:
                    continue
            # 3) month-of-year mean
            if (
                month_means is not None
                and m in month_means.index
                and np.isfinite(month_means.loc[m])
            ):
                return float(month_means.loc[m])
            # 4) hard fallback: zero (avoids NaNs)
            return 0.0

        fc = [_value_for_month(int(ds.month)) for ds in idx]
        return pd.DataFrame(
            {"forecast": fc, "ci_lower": fc, "ci_upper": fc}, index=idx
        ).rename_axis("ds")
