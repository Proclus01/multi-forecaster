# app/models/src/prophet_model.py
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

from ..base import ForecastModel
from ..registry import register_model

try:  # pragma: no cover - environment dependent
    from prophet import Prophet  # type: ignore
except Exception:  # pragma: no cover
    Prophet = None  # type: ignore


@register_model(style=(":", "C4"))
class ProphetModel(ForecastModel):
    def fit(self, full_df, seasonal_pivot=None):
        if Prophet is None:  # pragma: no cover
            warnings.warn("Prophet not available; model will output NaNs.")
            self._model = None
            self._last_date = pd.to_datetime(full_df["ds"]).max()
            return

        # Sanitize history: sort, deduplicate by ds (keep last), and coerce dates
        hist = full_df.copy()
        hist["ds"] = pd.to_datetime(hist["ds"], errors="coerce")
        hist = (
            hist.dropna(subset=["ds"])
            .sort_values("ds")
            .drop_duplicates(subset=["ds"], keep="last")
            .reset_index(drop=True)
        )
        if hist.empty:
            warnings.warn(
                "Prophet: no valid history after sanitation; model will output NaNs."
            )
            self._model = None
            self._last_date = pd.to_datetime(full_df["ds"]).max()
            return

        self._history = hist
        self._last_date = hist["ds"].max()
        m = Prophet(yearly_seasonality=True)
        m.fit(self._history)
        self._model = m

    def predict(self, periods):
        idx = pd.date_range(
            self._last_date + pd.offsets.MonthBegin(1), periods=periods, freq="MS"
        )
        if self._model is None or periods <= 0:
            return pd.DataFrame(
                {
                    "forecast": [np.nan] * periods,
                    "ci_lower": [np.nan] * periods,
                    "ci_upper": [np.nan] * periods,
                },
                index=idx,
            ).rename_axis("ds")
        future = self._model.make_future_dataframe(periods=periods, freq="MS")
        fc = self._model.predict(future)
        new = fc[fc["ds"] > self._last_date]
        return pd.DataFrame(
            {
                "forecast": new["yhat"].clip(lower=0).values,
                "ci_lower": new["yhat_lower"].clip(lower=0).values,
                "ci_upper": new["yhat_upper"].clip(lower=0).values,
            },
            index=new["ds"].values,
        ).rename_axis("ds")
