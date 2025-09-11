# app/models/src/neuralprophet_model.py
from __future__ import annotations

import os
import warnings
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from typing import List, Optional, Tuple, Dict

import numpy as np
import pandas as pd

from ..base import ForecastModel
from ..registry import register_model

try:  # pragma: no cover - environment dependent
    from neuralprophet import NeuralProphet  # type: ignore
    import torch  # type: ignore
except Exception:  # pragma: no cover
    NeuralProphet = None  # type: ignore
    torch = None  # type: ignore


@contextmanager
def _temp_workdir(prefix: str = "np_lrfind_"):
    """
    Sandbox LR-finder/checkpoint artifacts into a temporary directory.
    """
    old_cwd = os.getcwd()
    with TemporaryDirectory(prefix=prefix) as tmpdir:
        try:
            os.chdir(tmpdir)
            yield tmpdir
        finally:
            os.chdir(old_cwd)


def _pick_column(fc: pd.DataFrame, candidates: List[str]) -> Optional[np.ndarray]:
    for c in candidates:
        if c in fc.columns:
            return fc[c].to_numpy()
    return None


def _scan_for_forecast_columns(
    fc: pd.DataFrame,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    cols = list(fc.columns)
    yhat = _pick_column(fc, ["yhat1", "yhat"])
    lo = _pick_column(fc, ["yhat1 5.0%", "yhat 5.0%", "yhat1 2.5%", "yhat 2.5%"])
    hi = _pick_column(fc, ["yhat1 95.0%", "yhat 95.0%", "yhat1 97.5%", "yhat 97.5%"])
    if yhat is None:
        yhat = _pick_column(fc, ["yhat1 50.0%", "yhat 50.0%", "yhat1 0.5", "yhat 0.5"])
    if yhat is None:
        # fall back to any column starting with yhat
        candidates = [c for c in cols if c.lower().startswith("yhat")]
        if candidates:
            yhat = fc[candidates[0]].to_numpy()
    return yhat, lo, hi


@register_model(style=("dotted", "C0"))
class NeuralProphetModel(ForecastModel):
    """
    Hardened NeuralProphet wrapper with:
      - LR finder enabled but sandboxed (no project clutter)
      - Robust column extraction across NP versions
      - Fallback CI band controlled by config.np_fallback_ci_pct (±p%) or MAD-based band when quantiles missing
      - Model caching keyed by training snapshot to avoid repeated refits in CV/final fit
    """

    # cache: key=(train_years tuple, start_ns, end_ns, n_rows) → (model, last_date_ns)
    _model_cache: Dict[Tuple, Tuple[object, int]] = {}

    def __init__(self, name: str, config):
        super().__init__(name, config)
        self._model = None
        self._sp_ref: Optional[pd.DataFrame] = None  # seasonal pivot reference

    def fit(self, full_df: pd.DataFrame, seasonal_pivot: Optional[pd.DataFrame] = None):
        if NeuralProphet is None or torch is None:  # pragma: no cover
            warnings.warn("NeuralProphet/torch not available; model will output NaNs.")
            self._model = None
            self._last_date = pd.to_datetime(full_df["ds"]).max()
            self._sp_ref = seasonal_pivot.copy() if seasonal_pivot is not None else None
            return

        self._sp_ref = seasonal_pivot.copy() if seasonal_pivot is not None else None

        # Prepare history (monotonic, no gaps; allow interpolation)
        hist = full_df.copy()
        hist["ds"] = pd.to_datetime(hist["ds"], errors="coerce")
        hist = hist.sort_values("ds").reset_index(drop=True)
        if hist.empty or hist["ds"].isna().all():
            warnings.warn("NeuralProphet: no valid dates in training data.")
            self._model = None
            self._last_date = pd.to_datetime(full_df["ds"]).max()
            return

        start_date = hist["ds"].iloc[0]
        end_date = hist["ds"].iloc[-1]
        continuous_index = pd.date_range(start=start_date, end=end_date, freq="MS")
        hist = (
            hist.set_index("ds")
            .reindex(continuous_index)
            .reset_index()
            .rename(columns={"index": "ds"})
        )
        hist["y"] = hist["y"].interpolate(limit_direction="both")

        self._last_date = hist["ds"].iloc[-1]
        if len(hist) < 3:
            self._model = None
            return

        # cache key
        tys = tuple(getattr(self.config, "train_years", []) or [])
        key = (
            "NP",
            tys,
            int(hist["ds"].iloc[0].value),
            int(hist["ds"].iloc[-1].value),
            int(len(hist)),
        )

        cached = self.__class__._model_cache.get(key, None)
        if cached is not None:
            self._model = cached[0]
            self._last_date = pd.to_datetime(cached[1])
            return

        m = NeuralProphet(
            quantiles=getattr(self.config, "np_quantiles", [0.05, 0.5, 0.95]),
            yearly_seasonality=True,
        )

        try:  # train with LR finder but sandboxed
            with _temp_workdir():
                m.fit(hist, freq="MS")
        except Exception as e:
            warnings.warn(f"NeuralProphet training failed: {e}")
            self._model = None
            return

        self._model = m
        # store in cache
        self.__class__._model_cache[key] = (m, int(self._last_date.value))

    def _fallback_month_means(self, idx: pd.DatetimeIndex) -> np.ndarray:
        if self._sp_ref is None or self._sp_ref.empty:
            return np.full(len(idx), np.nan, dtype=float)
        out = np.full(len(idx), np.nan, dtype=float)
        try:
            month_means = self._sp_ref.mean(axis=1).astype(float)
        except Exception:
            return out
        for i, ds in enumerate(idx):
            m = int(pd.to_datetime(ds).month)
            if m in month_means.index and np.isfinite(month_means.loc[m]):
                out[i] = float(month_means.loc[m])
        return out

    def predict(self, periods: int) -> pd.DataFrame:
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

        try:
            future = pd.DataFrame({"ds": idx})
            fc = self._model.predict(future)
        except Exception as e:
            warnings.warn(f"NeuralProphet prediction failed: {e}")
            return pd.DataFrame(
                {
                    "forecast": [np.nan] * periods,
                    "ci_lower": [np.nan] * periods,
                    "ci_upper": [np.nan] * periods,
                },
                index=idx,
            ).rename_axis("ds")

        yhat, lo, hi = _scan_for_forecast_columns(fc)

        yhat_arr = np.array(
            yhat if yhat is not None else np.full(len(fc), np.nan), dtype=float
        )
        lo_arr = np.array(
            lo if lo is not None else np.full(len(fc), np.nan), dtype=float
        )
        hi_arr = np.array(
            hi if hi is not None else np.full(len(fc), np.nan), dtype=float
        )

        # Patch non-finite point forecasts with month-of-year fallback
        if not np.all(np.isfinite(yhat_arr)):
            fb = self._fallback_month_means(idx)
            bad = ~np.isfinite(yhat_arr)
            yhat_arr[bad] = fb[bad]

        # Robust CI fallback:
        # - Prefer MAD-based symmetric band if quantiles missing (more robust than mean spread)
        # - Otherwise fall back to ±pct of point forecast.
        pct = float(
            getattr(
                self.config,
                "np_fallback_ci_pct",
                getattr(self.config, "fallback_ci_pct", 0.20),
            )
        )
        if not np.all(np.isfinite(lo_arr)) or not np.all(np.isfinite(hi_arr)):
            finite_y = yhat_arr[np.isfinite(yhat_arr)]
            if finite_y.size >= 3:
                med = float(np.median(finite_y))
                mad = float(np.median(np.abs(finite_y - med)))
                mad_std = 1.4826 * mad
                z = 1.645  # ~90% interval
                lo_fb = np.clip(yhat_arr - z * mad_std, 0, None)
                hi_fb = np.clip(yhat_arr + z * mad_std, 0, None)
            else:
                lo_fb = (1.0 - pct) * yhat_arr
                hi_fb = (1.0 + pct) * yhat_arr

            if not np.any(np.isfinite(lo_arr)) and not np.any(np.isfinite(hi_arr)):
                lo_arr, hi_arr = lo_fb, hi_fb
            else:
                lo_arr = np.where(np.isfinite(lo_arr), lo_arr, lo_fb)
                hi_arr = np.where(np.isfinite(hi_arr), hi_arr, hi_fb)

        yhat_arr = np.clip(yhat_arr, 0, None)
        lo_arr = np.clip(lo_arr, 0, None)
        hi_arr = np.clip(hi_arr, 0, None)

        if not np.all(np.isfinite(yhat_arr)):
            warnings.warn(
                "NeuralProphet produced non-finite forecasts after fallback; returning NaNs."
            )
            return pd.DataFrame(
                {
                    "forecast": [np.nan] * periods,
                    "ci_lower": [np.nan] * periods,
                    "ci_upper": [np.nan] * periods,
                },
                index=idx,
            ).rename_axis("ds")

        return pd.DataFrame(
            {"forecast": yhat_arr, "ci_lower": lo_arr, "ci_upper": hi_arr}, index=idx
        ).rename_axis("ds")
