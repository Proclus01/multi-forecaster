# app/models/src/arima.py
from __future__ import annotations

import hashlib
from collections import OrderedDict
from itertools import product
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..base import ForecastModel
from ..registry import register_model


def _series_fingerprint(ts: pd.Series) -> str:
    """
    Compute a stable fingerprint for a monthly time series indexed by DatetimeIndex.

    We hash the (index_ns, value) pairs to avoid collisions across series that share
    the same date range but differ in levels/seasonality.

    Parameters
    ----------
    ts : pd.Series
        Monthly time series with DatetimeIndex and numeric dtype.

    Returns
    -------
    str
        Hex-encoded SHA256 digest.
    """
    if ts is None or ts.empty:
        return "empty"
    idx_ns = ts.index.view("int64").astype(np.int64)
    vals = ts.astype(float).to_numpy(dtype=np.float64, copy=False)
    buf = np.column_stack([idx_ns, vals]).tobytes(order="C")
    return hashlib.sha256(buf).hexdigest()


@register_model(style=("dashdot", "C2"))
class ARIMAModel(ForecastModel):
    """
    SARIMAX with simple AIC grid search and parameter cache keyed by train snapshot.

    Enhancements
    ------------
    - Cache key includes a series fingerprint (index+values), not just train_years.
    - Adaptive grid for short histories.
    - Early stopping (patience) in sequential search.
    - Parallel branch supported with joblib.
    - CI quantiles respect global settings via conf_int(alpha) with
      alpha = 1 - (ci_upper_q - ci_lower_q).

    New (2025-09-11)
    ----------------
    - Bounded LRU parameter cache with configurable max size. Prevents unbounded
      growth when forecasting many distinct series. Exposes clear_cache() and
      set_cache_maxsize().
    """

    # LRU cache: key -> (order, seasonal_order)
    _param_cache: (
        "OrderedDict[Tuple, Tuple[Tuple[int, int, int], Tuple[int, int, int, int]]]"
    ) = OrderedDict()
    _cache_maxsize: int = 256  # default; can be overridden via config or setter

    @classmethod
    def clear_cache(cls) -> None:
        """Clear the parameter LRU cache."""
        cls._param_cache.clear()

    @classmethod
    def set_cache_maxsize(cls, maxsize: int) -> None:
        """Set the maximum size of the parameter LRU cache."""
        cls._cache_maxsize = max(1, int(maxsize))
        # Optionally trim immediately if needed
        while len(cls._param_cache) > cls._cache_maxsize:
            cls._param_cache.popitem(last=False)

    def fit(self, full_df, seasonal_pivot=None):
        # LRU cache size override from config (optional)
        maxsize = getattr(self.config, "arima_cache_maxsize", None)
        if (
            isinstance(maxsize, int)
            and maxsize > 0
            and maxsize != self.__class__._cache_maxsize
        ):
            self.__class__.set_cache_maxsize(maxsize)

        ts = full_df.set_index("ds")["y"].asfreq("MS")
        self._last_date = ts.index.max()
        n_obs = int(ts.shape[0])

        # Adaptive grid
        if n_obs < 36:
            p_range = [p for p in self.config.arima_p if p <= 1]
            d_range = [d for d in self.config.arima_d if d <= 1]
            q_range = [q for q in self.config.arima_q if q <= 1]
            seasonal_p_range = seasonal_d_range = seasonal_q_range = [0, 1]
        else:
            p_range = list(self.config.arima_p)
            d_range = list(self.config.arima_d)
            q_range = list(self.config.arima_q)
            seasonal_p_range = p_range
            seasonal_d_range = d_range
            seasonal_q_range = q_range

        pdq = list(product(p_range, d_range, q_range))
        seasonal_pdq = [
            (P, D, Q, 12)
            for P, D, Q in product(seasonal_p_range, seasonal_d_range, seasonal_q_range)
        ]

        def _is_feasible(order, seas, n):
            p, d, q = order
            P, D, Q, _ = seas
            return n >= 2 * (p + q + P + Q + 1)

        tasks: List[Tuple[Tuple[int, int, int], Tuple[int, int, int, int]]] = [
            (o, s) for o in pdq for s in seasonal_pdq if _is_feasible(o, s, n_obs)
        ]

        # Build cache key using a fingerprint of the training history
        tys = tuple(sorted(getattr(self.config, "train_years", []) or []))
        fp = _series_fingerprint(ts[ts.index.year.isin(tys)] if tys else ts)
        key = (
            fp,
            tys,
            tuple(p_range),
            tuple(d_range),
            tuple(q_range),
        )

        cached = self.__class__._param_cache.get(key, None)
        if cached is not None and cached in tasks:
            # Cache hit: touch the entry (LRU)
            self.__class__._param_cache.move_to_end(key, last=True)
            order, seas = cached
        else:

            def _aic_score(order, seas):
                try:
                    res = SARIMAX(
                        ts,
                        order=order,
                        seasonal_order=seas,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit(disp=False)
                    return (order, seas, float(res.aic))
                except Exception:
                    return (order, seas, float("inf"))

            n_jobs = int(getattr(self.config, "parallel_jobs", 1) or 1)
            if n_jobs == 1:
                # Sequential search with early stopping when AIC stalls
                best_aic = float("inf")
                best_pair = ((0, 1, 0), (0, 1, 0, 12))
                no_improve = 0
                patience = 8  # configurable if needed
                for o, s in tasks:
                    _, _, aic = _aic_score(o, s)
                    if aic < best_aic:
                        best_aic = aic
                        best_pair = (o, s)
                        no_improve = 0
                    else:
                        no_improve += 1
                    if no_improve >= patience:
                        break
                order, seas = best_pair
            else:
                with parallel_backend("loky", inner_max_num_threads=1):
                    results = Parallel(n_jobs=n_jobs)(
                        delayed(_aic_score)(o, s) for o, s in tasks
                    )
                valid = [r for r in results if np.isfinite(r[2])]
                if not valid:
                    order, seas = (0, 1, 0), (0, 1, 0, 12)
                else:
                    order, seas = min(valid, key=lambda x: x[2])[:2]

            # Update LRU cache
            self.__class__._param_cache[key] = (order, seas)
            if len(self.__class__._param_cache) > self.__class__._cache_maxsize:
                self.__class__._param_cache.popitem(last=False)

        self._res = SARIMAX(
            ts,
            order=order,
            seasonal_order=seas,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)

    def predict(self, periods):
        idx = pd.date_range(
            self._last_date + pd.offsets.MonthBegin(1), periods=periods, freq="MS"
        )
        if periods <= 0:
            return pd.DataFrame(
                {"forecast": [], "ci_lower": [], "ci_upper": []},
                index=pd.DatetimeIndex([], name="ds"),
            )

        fc_obj = self._res.get_forecast(steps=periods)
        # Alpha derived from desired central interval mass
        low_q = float(getattr(self.config, "ci_lower_q", 0.05))
        up_q = float(getattr(self.config, "ci_upper_q", 0.95))
        alpha = max(0.0, 1.0 - (up_q - low_q))
        ci = fc_obj.conf_int(alpha=alpha).clip(lower=0)
        pm = np.clip(fc_obj.predicted_mean.values, 0, None)
        return pd.DataFrame(
            {
                "forecast": pm,
                "ci_lower": ci.iloc[:, 0].values,
                "ci_upper": ci.iloc[:, 1].values,
            },
            index=idx,
        ).rename_axis("ds")
