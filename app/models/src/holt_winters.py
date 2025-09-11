# app/models/src/holt_winters.py
from __future__ import annotations

from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_backend
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from ..base import ForecastModel
from ..registry import register_model


@register_model(style=("solid", "C3"))
class HoltWintersModel(ForecastModel):
    """
    Holt-Winters with AIC selection across (trend, seasonal) combos; cached by train_years tuple.

    Enhancements
    ------------
    - Sequential search now uses early stopping when AIC does not improve for a few steps.
    - Parallel branch unchanged.

    Parallelization controlled by config.parallel_jobs (default 1 = sequential).
    """

    _param_cache: Dict[Tuple[int, ...], Dict] = {}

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

        cache_key = tuple(sorted(getattr(self.config, "train_years", []) or []))
        if cache_key in self.__class__._param_cache:
            best_kws = self.__class__._param_cache[cache_key]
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
            self.__class__._param_cache[cache_key] = best_kws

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
        z = 1.645  # ~90% CI
        return pd.DataFrame(
            {
                "forecast": fc.values,
                "ci_lower": np.clip(fc.values - z * resid_std, 0, None),
                "ci_upper": np.clip(fc.values + z * resid_std, 0, None),
            },
            index=idx,
        ).rename_axis("ds")
