from __future__ import annotations

import hashlib
import os
import warnings
from collections import OrderedDict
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


def _format_quantile_label(q: float) -> str:
    """
    NeuralProphet prediction columns are often labelled like:
      'yhat1 5.0%', 'yhat 95.0%', etc.
    """
    return f"{q * 100:.1f}%"


def _scan_for_forecast_columns(
    fc: pd.DataFrame,
    prefer_lower_q: float = 0.05,
    prefer_upper_q: float = 0.95,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Robustly extract yhat, lower, and upper arrays from a NeuralProphet forecast frame
    across versions and quantile label variants.

    We prioritize columns that match the configured quantiles, then fall back to common defaults.
    """
    cols = list(fc.columns)

    # Candidates for point forecast
    yhat = _pick_column(fc, ["yhat1", "yhat"])
    if yhat is None:
        yhat = _pick_column(fc, ["yhat1 50.0%", "yhat 50.0%"])

    # Preferred quantile labels
    lo_label = _format_quantile_label(prefer_lower_q)
    hi_label = _format_quantile_label(prefer_upper_q)

    lo_candidates = [
        f"yhat1 {lo_label}",
        f"yhat {lo_label}",
        "yhat1 5.0%",
        "yhat 5.0%",
        "yhat1 2.5%",
        "yhat 2.5%",
    ]
    hi_candidates = [
        f"yhat1 {hi_label}",
        f"yhat {hi_label}",
        "yhat1 95.0%",
        "yhat 95.0%",
        "yhat1 97.5%",
        "yhat 97.5%",
    ]

    lo = _pick_column(fc, lo_candidates)
    hi = _pick_column(fc, hi_candidates)

    # Ultimate fallbacks if point not found: pick any column starting with yhat
    if yhat is None:
        candidates = [c for c in cols if c.lower().startswith("yhat")]
        if candidates:
            yhat = fc[candidates[0]].to_numpy()

    return yhat, lo, hi


def _series_fingerprint(df: pd.DataFrame) -> str:
    """
    Compute a stable fingerprint for training history (index+values) to prevent
    model cache leakage across different series that share the same time span.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain at least columns ['ds','y'] with ds monthly start.

    Returns
    -------
    str
        Hex-encoded SHA256 digest; "empty" for degenerate inputs.
    """
    if df is None or df.empty:
        return "empty"
    df2 = df.copy()
    df2["ds"] = pd.to_datetime(df2["ds"]).astype("datetime64[ns]")
    idx_ns = df2["ds"].view("int64").to_numpy(dtype=np.int64, copy=False)
    vals = df2["y"].astype(float).to_numpy(dtype=np.float64, copy=False)
    buf = np.column_stack([idx_ns, vals]).tobytes(order="C")
    return hashlib.sha256(buf).hexdigest()


@register_model(style=("dotted", "C0"))
class NeuralProphetModel(ForecastModel):
    """
    Hardened NeuralProphet wrapper with:
      - LR finder enabled but sandboxed (no project clutter)
      - Robust column extraction across NP versions
      - Fallback CI band controlled by config.np_fallback_ci_pct (±p%) or MAD-based band when quantiles missing
      - Model caching keyed by training snapshot to avoid repeated refits in CV/final fit
      - Global CI quantiles respected when quantile columns are available or when
        creating the model (we ensure lower/upper quantiles are requested).

    Cache Safety Update (2025-09-11)
    --------------------------------
    _model_cache is now a bounded LRU keyed by a series fingerprint in addition to the
    prior tuple, preventing unbounded growth across many series.

    Class API
    ---------
    - set_cache_maxsize(maxsize: int) -> None
    - clear_cache() -> None
    """

    # LRU cache: key=(fingerprint, ("NP",), train_years tuple, start_ns, end_ns, n_rows) → (model, last_date_ns)
    _model_cache: "OrderedDict[Tuple, Tuple[object, int]]" = OrderedDict()
    _cache_maxsize: int = 64

    @classmethod
    def set_cache_maxsize(cls, maxsize: int) -> None:
        cls._cache_maxsize = max(1, int(maxsize))
        while len(cls._model_cache) > cls._cache_maxsize:
            cls._model_cache.popitem(last=False)

    @classmethod
    def clear_cache(cls) -> None:
        cls._model_cache.clear()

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

        # Optional LRU override
        maxsize = getattr(self.config, "np_cache_maxsize", None)
        if (
            isinstance(maxsize, int)
            and maxsize > 0
            and maxsize != self.__class__._cache_maxsize
        ):
            self.__class__.set_cache_maxsize(maxsize)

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
        fp = _series_fingerprint(hist[["ds", "y"]])
        key = (
            fp,
            "NP",
            tys,
            int(hist["ds"].iloc[0].value),
            int(hist["ds"].iloc[-1].value),
            int(len(hist)),
        )

        cached = self.__class__._model_cache.get(key, None)
        if cached is not None:
            self.__class__._model_cache.move_to_end(key, last=True)
            self._model = cached[0]
            self._last_date = pd.to_datetime(cached[1])
            return

        # Ensure requested quantiles include global lower/upper
        cfg_qs = list(getattr(self.config, "np_quantiles", [])) or [0.05, 0.5, 0.95]
        low_q = float(getattr(self.config, "ci_lower_q", 0.05))
        up_q = float(getattr(self.config, "ci_upper_q", 0.95))
        for q in [low_q, 0.5, up_q]:
            if q not in cfg_qs:
                cfg_qs.append(q)
        cfg_qs = sorted(set(float(q) for q in cfg_qs))

        m = NeuralProphet(
            quantiles=cfg_qs,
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
        # store in LRU cache
        self.__class__._model_cache[key] = (m, int(self._last_date.value))
        if len(self.__class__._model_cache) > self.__class__._cache_maxsize:
            self.__class__._model_cache.popitem(last=False)

    def _fallback_month_means(self, idx: pd.DatetimeIndex) -> np.ndarray:
        if self._sp_ref is None or self._sp_ref.empty:
            return np.full(len(idx), np.nan, dtype=float)
        out = np.full(len(idx), np.nan, dtype=float)
        try:
            stat = str(getattr(self.config, "month_fallback_stat", "mean")).lower()
            if stat == "median":
                month_stats = self._sp_ref.median(axis=1).astype(float)
            else:
                month_stats = self._sp_ref.mean(axis=1).astype(float)
        except Exception:
            return out
        for i, ds in enumerate(idx):
            m = int(pd.to_datetime(ds).month)
            if m in month_stats.index and np.isfinite(month_stats.loc[m]):
                out[i] = float(month_stats.loc[m])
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

        # Extract preferred quantiles
        low_q = float(getattr(self.config, "ci_lower_q", 0.05))
        up_q = float(getattr(self.config, "ci_upper_q", 0.95))
        yhat, lo, hi = _scan_for_forecast_columns(
            fc, prefer_lower_q=low_q, prefer_upper_q=up_q
        )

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
                z_low = z_up = 1.645  # ~90%
                if abs(low_q - 0.05) < 1e-6 and abs(up_q - 0.95) < 1e-6:
                    z_low = z_up = 1.645
                lo_fb = np.clip(yhat_arr - z_low * mad_std, 0, None)
                hi_fb = np.clip(yhat_arr + z_up * mad_std, 0, None)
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
