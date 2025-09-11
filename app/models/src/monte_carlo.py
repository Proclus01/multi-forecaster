# app/models/src/monte_carlo.py
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ..base import ForecastModel
from ..registry import register_model


@register_model(style=("dashed", "C1"))
class MonteCarloModel(ForecastModel):
    """
    Per-month-of-year Gaussian draws using μ/σ estimated from training years.
    """

    def fit(self, full_df, seasonal_pivot=None):
        self._sp = (
            seasonal_pivot.copy() if seasonal_pivot is not None else pd.DataFrame()
        )
        self._rng = np.random.RandomState(self.config.random_state)
        self._last_date = pd.to_datetime(full_df["ds"]).max()

    def predict(self, periods):
        idx = pd.date_range(
            self._last_date + pd.offsets.MonthBegin(1), periods=periods, freq="MS"
        )
        if periods <= 0 or self._sp is None or self._sp.empty:
            return pd.DataFrame(
                {"forecast": [], "ci_lower": [], "ci_upper": []},
                index=pd.DatetimeIndex([], name="ds"),
            )

        month_stats: Dict[int, Tuple[float, float]] = {}
        for m in self._sp.index.astype(int):
            vals = self._sp.loc[m].values.astype(float)
            mu = float(np.nanmean(vals)) if len(vals) else 0.0
            sigma = float(np.nanstd(vals)) if len(vals) else 1.0
            if not np.isfinite(sigma) or sigma == 0:
                sigma = abs(mu) * 0.1 if mu != 0 else 1.0
            month_stats[m] = (mu, sigma)

        sims = []
        sims_n = getattr(self.config, "mc_simulations", 5000)
        for ds in idx:
            m = int(ds.month)
            mu, sigma = month_stats.get(m, (0.0, 1.0))
            draw = self._rng.normal(mu, sigma, sims_n).clip(min=0)
            sims.append(draw)

        sim_mat = np.vstack(sims) if sims else np.empty((0, sims_n))
        fc = np.mean(sim_mat, axis=1)
        lo = np.quantile(sim_mat, 0.05, axis=1)
        hi = np.quantile(sim_mat, 0.95, axis=1)

        return pd.DataFrame(
            {"forecast": fc, "ci_lower": lo, "ci_upper": hi}, index=idx
        ).rename_axis("ds")
