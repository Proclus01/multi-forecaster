# app/models/src/holt_winters.py
from __future__ import annotations

import hashlib
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from ..base import ForecastModel
from ..registry import register_model

try:  # optional – improves quantile accuracy
    from scipy.stats import norm  # type: ignore
except Exception:  # pragma: no cover
    norm = None  # type: ignore


def _z_for_quantile(q: float) -> float:
    """
    Return z such that P(Z <= z) = q for Z ~ N(0,1).
    Falls back to common values when SciPy is unavailable.
    """
    if norm is not None:
        try:
            return float(norm.ppf(q))
        except Exception:
            pass
    # Fallback table for common quantiles
    table = {
        0.90: 1.2815515655,
        0.95: 1.6448536269,
        0.975: 1.9599639845,
        0.99: 2.326347874,
    }
    # Snap to nearest known key if very close
    for k, v in table.items():
        if abs(q - k) < 1e-6:
            return v
    # Reasonable default
    return 1.6448536269  # ~0.95


def _series_fingerprint(ts: pd.Series) -> str:
    """
    Compute a stable fingerprint for a monthly series (index+values) to prevent
    cross-series cache leakage.
    """
    if ts is None or ts.empty:
        return "empty"
    idx_ns = ts.index.view("int64").astype(np.int64)
    vals = ts.astype(float).to_numpy(dtype=np.float64, copy=False)
    buf = np.column_stack([idx_ns, vals]).tobytes(order="C")
    return hashlib.sha256(buf).hexdigest()


@register_model(style=("solid", "C3"))
class HoltWintersModel(ForecastModel):
    """
    Holt-Winters with AIC selection across (trend, seasonal) combos; cached by training snapshot.

    Enhancements
    ------------
    - Parameter cache key now includes a series fingerprint alongside train_years,
      preventing reuse of parameters across distinct series that share the same
      calendar span.
    - Sequential search uses early stopping when AIC does not improve for a few steps.
    - Parallel branch unchanged.
    - CI bounds respect global quantiles (config.ci_lower_q / ci_upper_q) using
      residual std and normal approximation.
    """

    _param_cache: Dict[
        Tuple[
            str, Tuple[int, ...], Tuple[Optional[str], ...], Tuple[Optional[str], ...]
        ],
        Dict,
    ] = {}
    # key: (fingerprint, train_years, trend_options, seasonal_options) -> best_kws

    def fit(self, full_df, seasonal_pivot=None):
        ts = full_df.set_index("ds")["y"].asfreq("MS")
        self._last_date = ts.index.max()

        opt_trends = getattr(self.config, "hw_trend_options", ["add", "mul", None])
        opt_seasonals = getattr(
            self.config, "hw_seasonal_options", ["add", "mul", None]
        )
        combos: List[Tuple[str | None, str | None]] = [
            (t, s) for t in opt_trends for s in opt_seasonals if (t or s)
        ]

        def _build_kws(trend, seasonal):
            kws = {}
            if trend:
                kws["trend"] = trend
            if seasonal:
                kws["seasonal"] = seasonal
                kws["seasonal_periods"] = 12
            return kws

        # Cache key includes training snapshot
        tys = tuple(sorted(getattr(self.config, "train_years", []) or []))
        fp = _series_fingerprint(ts[ts.index.year.isin(tys)] if tys else ts)
        key = (fp, tys, tuple(opt_trends), tuple(opt_seasonals))

        if key in self.__class__._param_cache:
            best_kws = self.__class__._param_cache[key]
        else:

            def _aic_hw_score(trend, seasonal):
                kws = _build_kws(trend, seasonal)
                try:
                    res = ExponentialSmoothing(ts, **kws).fit(optimized=True)
                    return (float(res.aic), kws)
                except Exception:
                    return (float("inf"), kws)

            n_jobs = int(getattr(self.config, "parallel_jobs", 1) or 1)
            if n_jobs == 1:
                best = (float("inf"), {"trend": None})
                no_improve = 0
                patience = 6
                for t, s in combos:
                    aic, kws = _aic_hw_score(t, s)
                    if aic < best[0]:
                        best = (aic, kws)
                        no_improve = 0
                    else:
                        no_improve += 1
                    if no_improve >= patience:
                        break
                best_kws = best[1]
            else:
                with parallel_backend("loky", inner_max_num_threads=1):
                    results = Parallel(n_jobs=n_jobs)(
                        delayed(_aic_hw_score)(t, s) for t, s in combos
                    )
                valid = [r for r in results if np.isfinite(r[0])]
                best_kws = (
                    min(valid, key=lambda x: x[0])[1] if valid else {"trend": None}
                )
            self.__class__._param_cache[key] = best_kws

        self._res = ExponentialSmoothing(ts, **best_kws).fit(optimized=True)

    def predict(self, periods):
        idx = pd.date_range(
            self._last_date + pd.offsets.MonthBegin(1), periods=periods, freq="MS"
        )
        if periods <= 0:
            return pd.DataFrame(
                {"forecast": [], "ci_lower": [], "ci_upper": []},
                index=pd.DatetimeIndex([], name="ds"),
            )

        fc = self._res.forecast(steps=periods).clip(lower=0)
        resid_std = float(np.nanstd(self._res.resid))
        # Compute quantile-specific z-values (not necessarily symmetric)
        low_q = float(getattr(self.config, "ci_lower_q", 0.05))
        up_q = float(getattr(self.config, "ci_upper_q", 0.95))
        z_low = abs(_z_for_quantile(low_q))
        z_up = abs(_z_for_quantile(up_q))
        lo = np.clip(fc.values - z_low * resid_std, 0, None)
        hi = np.clip(fc.values + z_up * resid_std, 0, None)
        return pd.DataFrame(
            {"forecast": fc.values, "ci_lower": lo, "ci_upper": hi},
            index=idx,
        ).rename_axis("ds")
