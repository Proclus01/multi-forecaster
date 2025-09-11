# app/core/ci.py
"""
Confidence interval estimators for ensemble forecasts.

Enhancements
------------
- error_mode: additive (default) or multiplicative. When multiplicative,
  residual pools MUST be relative deviations (r = (y - yhat) / |y|) computed
  upstream during training; sampled shocks are applied as relative deviations
  around the point forecast:
      y_draw = point * (1 + r)
  No re-normalization by |point| is performed here in multiplicative mode.

- similar_month_pool: optionally pool residuals from "similar" months to increase
  effective sample size when conditioning by month (supports "none" or "quarter").

- Optional minimum CI half-width when residual pools are tiny (to avoid
  unrealistically narrow bands).

Fix (2025-09-11)
----------------
- Alignment consistency: we reindex the point forecast series to the requested
  CI index upfront and refer to that reindexed series consistently both in the
  simulation loop and the post-processing pass (min-band floor). This removes
  any potential mismatch between position- and label-based indexing.

Clarification (2025-09-11)
--------------------------
- In multiplicative mode and for point=0, bands collapse to 0.0 (non-negative
  domain). This is often desirable for common business series. The min-band
  floor uses a percentage of the point forecast; when point=0 the floor is 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Literal, Optional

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
    error_mode : Literal["additive","multiplicative"]
        How to apply sampled residuals to the point forecast:
          - "additive": y_draw = point + residual
          - "multiplicative": residuals must be relative shocks r; y_draw = point * (1 + r)
    similar_month_pool : Literal["none","quarter"]
        When condition_by_month=True and the per-month pool is small or sparse, pool
        residuals from similar months:
          - "none": use month-only (default)
          - "quarter": pool from months in the same calendar quarter
    """

    simulations: int = 5000
    random_state: int = 42
    condition_by_month: bool = True
    min_pool: int = 6
    min_band_pct: float = 0.05
    error_mode: Literal["additive", "multiplicative"] = "additive"
    similar_month_pool: Literal["none", "quarter"] = "none"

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

        Returns
        -------
        pd.DataFrame
            Frame with columns ["low", "high"] aligned to `index`.
        """
        rng = np.random.RandomState(self.random_state)
        draws: list[np.ndarray] = []
        eps = 1e-9

        # Ensure point forecast is aligned to requested index for consistent loc/iloc usage
        point_series = pd.Series(dtype=float)
        if isinstance(ensemble_point_forecast, pd.Series):
            point_series = ensemble_point_forecast.reindex(index).astype(float)
        else:
            point_series = pd.Series(index=index, dtype=float)

        def _finite(arr: Iterable[float]) -> np.ndarray:
            a = np.array(list(arr), dtype=float).ravel()
            return a[np.isfinite(a)]

        def _quarter_months(m: int) -> list[int]:
            q = (int(m) - 1) // 3  # 0..3
            return [q * 3 + 1, q * 3 + 2, q * 3 + 3]

        for ds in index:
            m = int(pd.to_datetime(ds).month)

            # Build the sampling pool
            if self.condition_by_month and residuals_by_month:
                base = _finite(residuals_by_month.get(m, np.array([])))
                pool = base
                if self.similar_month_pool == "quarter":
                    months = _quarter_months(m)
                    parts = [residuals_by_month.get(mm, np.array([])) for mm in months]
                    pooled = _finite(np.concatenate(parts)) if parts else np.array([])
                    if pooled.size > base.size:
                        pool = pooled
                if pool.size < 3:
                    pool = _finite(residuals_all)
            else:
                pool = _finite(residuals_all)

            if pool.size == 0:
                # No information → NaN row
                draws.append(np.full(self.simulations, np.nan))
                continue

            # Bootstrap draws
            resampled = rng.choice(pool, size=self.simulations, replace=True)
            point = float(point_series.loc[ds])

            if self.error_mode == "additive":
                y_draws = resampled + point
            else:
                # Multiplicative: residuals are already relative shocks r
                # Apply as y_draw = point * (1 + r)
                y_draws = point * (1.0 + resampled)

            # Keep non-negative domain for common business series
            y_draws = np.clip(y_draws, 0.0, None)
            draws.append(y_draws)

        sim_mat = np.vstack(draws) if len(draws) else np.empty((0, self.simulations))
        lo = np.nanpercentile(sim_mat, lower_q * 100.0, axis=1)
        hi = np.nanpercentile(sim_mat, upper_q * 100.0, axis=1)

        # Enforce a conservative minimum band when the effective pool is tiny
        if residuals_by_month is not None and self.min_pool > 0:
            adjusted_lo = lo.copy()
            adjusted_hi = hi.copy()
            for i, ds in enumerate(index):
                m = int(pd.to_datetime(ds).month)
                # Effective pool size based on the chosen pool rule
                if self.condition_by_month:
                    if self.similar_month_pool == "quarter":
                        months = _quarter_months(m)
                        parts = [
                            residuals_by_month.get(mm, np.array([])) for mm in months
                        ]
                        pool = np.concatenate(parts) if parts else np.array([])
                    else:
                        pool = residuals_by_month.get(m, residuals_all)
                else:
                    pool = residuals_all
                eff_n = 0 if pool is None else int(np.count_nonzero(np.isfinite(pool)))
                if eff_n < self.min_pool and np.isfinite(point_series.iloc[i]):
                    mid = float(point_series.iloc[i])
                    half = max(
                        (adjusted_hi[i] - adjusted_lo[i]) / 2.0,
                        self.min_band_pct * abs(mid),
                    )
                    adjusted_lo[i] = max(0.0, mid - half)
                    adjusted_hi[i] = max(adjusted_lo[i], mid + half)
            lo, hi = adjusted_lo, adjusted_hi

        return pd.DataFrame({"low": lo, "high": hi}, index=index)
