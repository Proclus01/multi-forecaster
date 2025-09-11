# app/core/ci.py
"""
Confidence interval estimators for ensemble forecasts.

Adds:
- Optional minimum CI half-width when residual pools are tiny (to avoid unrealistically narrow bands).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class ResidualBootstrapCI:
    """
    Bootstrap confidence intervals using ensemble residuals.

    Parameters
    ----------
    simulations : int
        Number of bootstrap draws per timestamp.
    random_state : int
        RNG seed for reproducibility.
    condition_by_month : bool
        If True, resample residuals from the matching month-of-year pool when available.
    min_pool : int
        If the effective pool size is below this, enforce a conservative minimum half-width.
        Set to 0 to disable.
    min_band_pct : float
        Minimum CI half-width as a fraction of the point forecast, applied when pool < min_pool.
    """

    simulations: int = 5000
    random_state: int = 42
    condition_by_month: bool = True
    min_pool: int = 6
    min_band_pct: float = 0.05

    def compute(
        self,
        index: pd.DatetimeIndex,
        ensemble_point_forecast: pd.Series,
        residuals_all: np.ndarray,
        residuals_by_month: Optional[Dict[int, np.ndarray]] = None,
        lower_q: float = 0.05,
        upper_q: float = 0.95,
    ) -> pd.DataFrame:
        """
        Compute bootstrap CIs for the provided point forecast series.

        Returns a DataFrame with columns ["low", "high"] aligned to index.
        """
        rng = np.random.RandomState(self.random_state)
        draws = []

        for ds in index:
            if self.condition_by_month and residuals_by_month:
                pool = residuals_by_month.get(int(ds.month), None)
                if pool is None or len(pool) < 3:
                    pool = residuals_all
            else:
                pool = residuals_all

            if pool is None or len(pool) == 0:
                draws.append(np.full(self.simulations, np.nan))
                continue

            resampled = rng.choice(pool, size=self.simulations, replace=True)
            draws.append(resampled + float(ensemble_point_forecast.loc[ds]))

        sim_mat = np.vstack(draws) if len(draws) else np.empty((0, self.simulations))
        lo = np.nanpercentile(sim_mat, lower_q * 100.0, axis=1)
        hi = np.nanpercentile(sim_mat, upper_q * 100.0, axis=1)

        # Enforce a conservative minimum band when the effective pool is tiny
        if residuals_by_month is not None and self.min_pool > 0:
            adjusted_lo = lo.copy()
            adjusted_hi = hi.copy()
            for i, ds in enumerate(index):
                m = int(pd.to_datetime(ds).month)
                pool = residuals_by_month.get(m, residuals_all)
                eff_n = 0 if pool is None else int(np.count_nonzero(np.isfinite(pool)))
                if eff_n < self.min_pool and np.isfinite(
                    ensemble_point_forecast.iloc[i]
                ):
                    mid = float(ensemble_point_forecast.iloc[i])
                    half = max(
                        (adjusted_hi[i] - adjusted_lo[i]) / 2.0,
                        self.min_band_pct * abs(mid),
                    )
                    adjusted_lo[i] = max(0.0, mid - half)
                    adjusted_hi[i] = max(adjusted_lo[i], mid + half)
            lo, hi = adjusted_lo, adjusted_hi

        return pd.DataFrame({"low": lo, "high": hi}, index=index)
