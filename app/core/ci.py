# app/core/ci.py
"""
Confidence interval estimators for ensemble forecasts.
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
    """

    simulations: int = 5000
    random_state: int = 42
    condition_by_month: bool = True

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
        return pd.DataFrame({"low": lo, "high": hi}, index=index)
