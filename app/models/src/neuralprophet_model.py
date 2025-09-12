from __future__ import annotations

import hashlib
import logging
import os
import warnings
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Sequence, Tuple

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


def _series_fingerprint(df: pd.DataFrame) -> str:
    """
    Stable fingerprint for training history (index+values), used for the LRU cache key.
    """
    if df is None or df.empty:
        return "empty"
    df2 = df.copy()
    df2["ds"] = pd.to_datetime(df2["ds"]).astype("datetime64[ns]")
    idx_ns = df2["ds"].view("int64").to_numpy(dtype=np.int64, copy=False)
    vals = df2["y"].astype(float).to_numpy(dtype=np.float64, copy=False)
    buf = np.column_stack([idx_ns, vals]).tobytes(order="C")
    return hashlib.sha256(buf).hexdigest()


def _percent_variants(q: float) -> List[str]:
    """
    Plausible textual variants for a quantile label.
    Examples for q=0.05: ["5.0%", "5%", "0.05", "0.050", "0.0500"]
    """
    pct = q * 100.0
    return [f"{pct:.1f}%", f"{pct:.0f}%", f"{q:.2f}", f"{q:.3f}", f"{q:.4f}"]


def _first_present(fc: pd.DataFrame, candidates: Sequence[str]) -> Optional[pd.Series]:
    """
    Return the first present column as a Series (aligned to fc rows), else None.
    """
    for c in candidates:
        if c in fc.columns:
            return pd.Series(fc[c].to_numpy(dtype=float), index=fc.index)
    return None


def _columns_starting_with(fc: pd.DataFrame, prefix: str) -> List[str]:
    p = prefix.lower()
    return [c for c in fc.columns if c.lower().startswith(p)]


@dataclass
class _ScanResult:
    """
    Container for extracted NP outputs.
    """

    yhat: Optional[pd.Series]
    lo: Optional[pd.Series]
    hi: Optional[pd.Series]
    found_reason: str  # human-readable reason for diagnostic purposes


def _scan_for_forecast_columns(
    fc: pd.DataFrame,
    prefer_lower_q: float,
    prefer_upper_q: float,
) -> _ScanResult:
    """
    Robustly extract point and bound series across NeuralProphet variants.

    Priority for yhat:
      1) "yhat1" then "yhat"
      2) explicit 50%: "yhat1 50.0%", "yhat 50.0%", and numeric variants
      3) any column starting with "yhat" (stable fallback)

    Bounds:
      - Percent style: "yhat1 5.0%", "yhat 95%"
      - Fraction style: "yhat1 0.05", "yhat 0.95"
      - Prophet-like: "yhat_lower", "yhat_upper" (last resort)
    """
    cols = list(fc.columns)
    lower_variants = _percent_variants(prefer_lower_q)
    upper_variants = _percent_variants(prefer_upper_q)

    # Point forecast
    yhat = _first_present(fc, ["yhat1", "yhat"])
    found_reason = "yhat1/yhat"

    if yhat is None:
        med_variants = ["50.0%", "50%", "0.5", "0.50", "0.500"]
        candidates = [f"yhat1 {v}" for v in med_variants] + [
            f"yhat {v}" for v in med_variants
        ]
        yhat = _first_present(fc, candidates)
        if yhat is not None:
            found_reason = "yhat median (50%)"

    if yhat is None:
        any_yhat = _columns_starting_with(fc, "yhat")
        if any_yhat:
            yhat = pd.Series(fc[any_yhat[0]].to_numpy(dtype=float), index=fc.index)
            found_reason = f"first yhat-like ({any_yhat[0]})"
        else:
            found_reason = "no yhat columns"

    # Bounds
    lo = _first_present(
        fc,
        [f"yhat1 {v}" for v in lower_variants] + [f"yhat {v}" for v in lower_variants],
    )
    if lo is None and "yhat_lower" in cols:
        lo = pd.Series(fc["yhat_lower"].to_numpy(dtype=float), index=fc.index)

    hi = _first_present(
        fc,
        [f"yhat1 {v}" for v in upper_variants] + [f"yhat {v}" for v in upper_variants],
    )
    if hi is None and "yhat_upper" in cols:
        hi = pd.Series(fc["yhat_upper"].to_numpy(dtype=float), index=fc.index)

    return _ScanResult(yhat=yhat, lo=lo, hi=hi, found_reason=found_reason)


@register_model(style=("dotted", "C0"))
class NeuralProphetModel(ForecastModel):
    """
    NeuralProphet wrapper with:
      - LR finder disabled by default (fixed learning_rate) to avoid Torch 2.6 checkpoint issues
      - Version-resilient column extraction
      - Future construction via history+future concat (preferred) with graceful fallbacks
      - Clear diagnostics (fallback ratio, columns, raw head sample)
      - Robust CI fallback when quantiles are missing

    Optional config keys
    --------------------
    - np_quantiles: List[float] → quantiles to request (0.05, 0.5, 0.95 by default)
    - ci_lower_q, ci_upper_q: float → bounds for CI mass (defaults 0.05, 0.95)
    - np_fallback_ci_pct: float → symmetric ±p% band when quantiles are missing
    - month_fallback_stat: "mean" | "median" for MoY fallback
    - neuralprophet_fail_on_fallback: bool → raise if fallback_ratio ≥ threshold
    - neuralprophet_fail_threshold: float ∈ [0,1], default 0.8
    - np_learning_rate: float → fixed LR to disable LR finder (default 0.01)
    - np_cache_maxsize: int → override class LRU size
    """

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
        self._model: Optional[object] = None
        self._sp_ref: Optional[pd.DataFrame] = None
        self._hist_fit: Optional[pd.DataFrame] = None
        self._last_raw_fc: Optional[pd.DataFrame] = None
        self._diag: Dict[str, object] = {}

    # ---------- Training ----------

    def fit(
        self, full_df: pd.DataFrame, seasonal_pivot: Optional[pd.DataFrame] = None
    ) -> None:
        logger = logging.getLogger(__name__)

        if NeuralProphet is None or torch is None:  # pragma: no cover
            warnings.warn("NeuralProphet/torch not available; model will output NaNs.")
            logger.warning("NeuralProphet/torch unavailable; disabling model.")
            self._model = None
            self._last_date = pd.to_datetime(full_df["ds"]).max()
            self._sp_ref = seasonal_pivot.copy() if seasonal_pivot is not None else None
            self._hist_fit = None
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

        # Sanitize history to a continuous monthly grid
        hist = full_df.copy()
        hist["ds"] = pd.to_datetime(hist["ds"], errors="coerce")
        hist = hist.dropna(subset=["ds"]).sort_values("ds").reset_index(drop=True)
        if hist.empty:
            warnings.warn("NeuralProphet: no valid dates in training data.")
            logger.warning("NeuralProphet.fit: history empty after sanitization.")
            self._model = None
            self._last_date = pd.to_datetime(full_df["ds"]).max()
            self._hist_fit = None
            return

        start_date = hist["ds"].iloc[0]
        end_date = hist["ds"].iloc[-1]
        grid = pd.date_range(start=start_date, end=end_date, freq="MS")
        hist = (
            hist.set_index("ds")
            .reindex(grid)
            .reset_index()
            .rename(columns={"index": "ds"})
        )
        hist["y"] = hist["y"].astype(float)
        hist["y"] = hist["y"].interpolate(limit_direction="both")

        self._last_date = hist["ds"].iloc[-1]
        self._hist_fit = hist[["ds", "y"]].copy()
        if len(hist) < 3:
            self._model = None
            return

        # Build LRU key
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
            self._diag["fit"] = {
                "cache_hit": True,
                "n_hist_rows": int(len(hist)),
                "ds_first": str(pd.to_datetime(hist["ds"].iloc[0]).date()),
                "ds_last": str(pd.to_datetime(hist["ds"].iloc[-1]).date()),
            }
            return

        # Ensure quantiles include CI bounds and 0.5 median
        cfg_qs = list(getattr(self.config, "np_quantiles", [])) or [0.05, 0.5, 0.95]
        low_q = float(getattr(self.config, "ci_lower_q", 0.05))
        up_q = float(getattr(self.config, "ci_upper_q", 0.95))
        for q in [low_q, 0.5, up_q]:
            if q not in cfg_qs:
                cfg_qs.append(q)
        cfg_qs = sorted(set(float(q) for q in cfg_qs))

        # Disable LR finder by setting a fixed LR (avoids Torch 2.6 checkpoint issues)
        fixed_lr = float(getattr(self.config, "np_learning_rate", 0.01))
        m = NeuralProphet(
            quantiles=cfg_qs,
            yearly_seasonality=True,
            learning_rate=fixed_lr,
        )

        try:
            with _temp_workdir():
                m.fit(hist, freq="MS")
        except Exception as e:
            warnings.warn(f"NeuralProphet training failed: {e}")
            logger.warning("NeuralProphet.fit: training failed: %s", e)
            self._model = None
            self._diag["fit"] = {
                "cache_hit": False,
                "n_hist_rows": int(len(hist)),
                "ds_first": str(pd.to_datetime(hist["ds"].iloc[0]).date()),
                "ds_last": str(pd.to_datetime(hist["ds"].iloc[-1]).date()),
                "quantiles": cfg_qs,
                "learning_rate": fixed_lr,
                "failed": True,
                "exception": f"{type(e).__name__}: {e}",
            }
            return

        self._model = m
        self.__class__._model_cache[key] = (m, int(self._last_date.value))
        if len(self.__class__._model_cache) > self.__class__._cache_maxsize:
            self.__class__._model_cache.popitem(last=False)

        self._diag["fit"] = {
            "cache_hit": False,
            "n_hist_rows": int(len(hist)),
            "ds_first": str(pd.to_datetime(hist["ds"].iloc[0]).date()),
            "ds_last": str(pd.to_datetime(hist["ds"].iloc[-1]).date()),
            "quantiles": cfg_qs,
            "learning_rate": fixed_lr,
        }

    # ---------- Helpers ----------

    def _fallback_month_means(self, idx: pd.DatetimeIndex) -> np.ndarray:
        """
        Month-of-year fallback vector aligned to idx using the seasonal pivot.
        """
        if self._sp_ref is None or self._sp_ref.empty:
            return np.full(len(idx), np.nan, dtype=float)
        try:
            stat = str(getattr(self.config, "month_fallback_stat", "mean")).lower()
            month_stats = (
                self._sp_ref.median(axis=1).astype(float)
                if stat == "median"
                else self._sp_ref.mean(axis=1).astype(float)
            )
        except Exception:
            return np.full(len(idx), np.nan, dtype=float)

        out = np.full(len(idx), np.nan, dtype=float)
        for i, ds in enumerate(idx):
            m = int(pd.to_datetime(ds).month)
            if m in month_stats.index and np.isfinite(month_stats.loc[m]):
                out[i] = float(month_stats.loc[m])
        return out

    def _build_future_and_predict(
        self, idx: pd.DatetimeIndex
    ) -> Tuple[pd.DataFrame, str]:
        """
        Obtain NP forecast frame for the future index.

        Preferred (robust across 0.8.x): concatenate sanitized history with a future
        block (y=NaN) and call predict() once. This avoids frequency inference edge
        cases ("Invalid frequency: NaT") and 'y' missing errors.

        Returns (forecast_frame, mode) with mode ∈ {"hist_plus_future","make_future",
        "make_future_df","future_only_y"}.
        """
        logger = logging.getLogger(__name__)

        # 1) Preferred: history + future (y=NaN)
        if self._hist_fit is not None:
            try:
                fut = pd.DataFrame({"ds": idx, "y": [np.nan] * len(idx)})
                df_full = (
                    pd.concat([self._hist_fit[["ds", "y"]], fut], ignore_index=True)
                    .sort_values("ds")
                    .reset_index(drop=True)
                )
                fc = self._model.predict(df_full)  # type: ignore[operator]
                return fc, "hist_plus_future"
            except Exception as e:
                logger.debug("NeuralProphet: hist_plus_future path failed: %s", e)

        # 2) NP internal future (no df)
        if hasattr(self._model, "make_future_dataframe"):
            try:
                fut = self._model.make_future_dataframe(  # type: ignore[attr-defined]
                    periods=len(idx),
                    n_historic_predictions=False,
                )
                fc = self._model.predict(fut)
                return fc, "make_future"
            except Exception as e:
                logger.debug(
                    "NeuralProphet: make_future_dataframe (internal) failed: %s", e
                )

        # 3) NP internal with history (no explicit freq)
        if hasattr(self._model, "make_future_dataframe") and self._hist_fit is not None:
            try:
                fut = self._model.make_future_dataframe(  # type: ignore[attr-defined]
                    df=self._hist_fit.copy(),
                    periods=len(idx),
                    n_historic_predictions=False,
                )
                fc = self._model.predict(fut)
                return fc, "make_future_df"
            except Exception as e:
                logger.debug(
                    "NeuralProphet: make_future_dataframe(df=hist) failed: %s", e
                )

        # 4) Last resort: future-only with dummy 'y'
        future = pd.DataFrame({"ds": idx, "y": [np.nan] * len(idx)})
        fc = self._model.predict(future)
        return fc, "future_only_y"

    # ---------- Prediction ----------

    def predict(self, periods: int) -> pd.DataFrame:
        """
        Produce a monthly forecast DataFrame with columns ['forecast','ci_lower','ci_upper']
        aligned to the next `periods` month-starts after the last training date.
        """
        logger = logging.getLogger(__name__)

        idx = pd.date_range(
            self._last_date + pd.offsets.MonthBegin(1), periods=periods, freq="MS"
        )
        if periods <= 0:
            return pd.DataFrame(
                {"forecast": [], "ci_lower": [], "ci_upper": []},
                index=pd.DatetimeIndex([], name="ds"),
            )

        # If the model is unavailable (e.g., training failed), return NaNs with correct shape
        if self._model is None:
            self._diag["predict"] = {
                "model_unavailable": True,
                "nonfinite_yhat": int(periods),
                "total_months": int(periods),
                "fallback_ratio": 1.0,
            }
            return pd.DataFrame(
                {
                    "forecast": [np.nan] * periods,
                    "ci_lower": [np.nan] * periods,
                    "ci_upper": [np.nan] * periods,
                },
                index=idx,
            ).rename_axis("ds")

        # Obtain raw NP forecast frame and record diagnostics
        try:
            fc, mode = self._build_future_and_predict(idx)
            self._last_raw_fc = fc.copy()
            self._diag["predict"] = {"mode": mode, "fc_columns": list(fc.columns)}
            logger.debug(
                "NeuralProphet.predict: mode=%s, rows=%d, columns=%s",
                mode,
                len(fc),
                list(fc.columns),
            )
        except Exception as e:
            warnings.warn(f"NeuralProphet prediction failed: {e}")
            logger.warning(
                "NeuralProphet.predict: predict() raised %r; returning NaNs.", e
            )
            self._diag["predict"] = {
                "mode": "error",
                "exception": f"{type(e).__name__}: {e}",
            }
            return pd.DataFrame(
                {
                    "forecast": [np.nan] * periods,
                    "ci_lower": [np.nan] * periods,
                    "ci_upper": [np.nan] * periods,
                },
                index=idx,
            ).rename_axis("ds")

        # Ensure DatetimeIndex for alignment
        if "ds" in fc.columns:
            fc_aligned = fc.copy()
            fc_aligned["ds"] = pd.to_datetime(fc_aligned["ds"], errors="coerce")
            fc_aligned = fc_aligned.dropna(subset=["ds"]).set_index("ds")
        else:
            fc_aligned = fc.copy()
            if len(fc_aligned) == len(idx):
                fc_aligned.index = idx
            else:
                fc_aligned.index = pd.date_range(
                    idx[0], periods=len(fc_aligned), freq="MS"
                )

        # Extract yhat/quantiles and align to idx
        low_q = float(getattr(self.config, "ci_lower_q", 0.05))
        up_q = float(getattr(self.config, "ci_upper_q", 0.95))
        scan = _scan_for_forecast_columns(
            fc_aligned, prefer_lower_q=low_q, prefer_upper_q=up_q
        )

        if scan.yhat is None:
            logger.info(
                "NeuralProphet.predict: yhat column not found (reason=%s); applying month-of-year fallback for all %d months.",
                scan.found_reason,
                len(idx),
            )

        yhat_s = (
            scan.yhat.reindex(idx)
            if scan.yhat is not None
            else pd.Series([np.nan] * len(idx), index=idx)
        )
        lo_s = (
            scan.lo.reindex(idx)
            if scan.lo is not None
            else pd.Series([np.nan] * len(idx), index=idx)
        )
        hi_s = (
            scan.hi.reindex(idx)
            if scan.hi is not None
            else pd.Series([np.nan] * len(idx), index=idx)
        )

        yhat_arr = yhat_s.to_numpy(dtype=float)
        lo_arr = lo_s.to_numpy(dtype=float)
        hi_arr = hi_s.to_numpy(dtype=float)

        # Patch non-finite point forecasts with MoY fallback
        bad_mask = ~np.isfinite(yhat_arr)
        nonfinite = int(np.count_nonzero(bad_mask))
        total = int(len(yhat_arr))

        if nonfinite > 0:
            fb = self._fallback_month_means(idx)
            yhat_arr[bad_mask] = fb[bad_mask]
            logger.info(
                "NeuralProphet.predict: MoY fallback applied for %.1f%% of months (%d/%d).",
                100.0 * nonfinite / max(1, total),
                nonfinite,
                total,
            )

        # CI fallback if needed
        pct = float(
            getattr(
                self.config,
                "np_fallback_ci_pct",
                getattr(self.config, "fallback_ci_pct", 0.20),
            )
        )
        bad_lo = ~np.isfinite(lo_arr)
        bad_hi = ~np.isfinite(hi_arr)
        if np.any(bad_lo) or np.any(bad_hi):
            finite_y = yhat_arr[np.isfinite(yhat_arr)]
            if finite_y.size >= 3:
                med = float(np.median(finite_y))
                mad = float(np.median(np.abs(finite_y - med)))
                mad_std = 1.4826 * mad
                z_low = z_up = (
                    1.645
                    if (abs(low_q - 0.05) < 1e-6 and abs(up_q - 0.95) < 1e-6)
                    else 1.645
                )
                lo_fb = np.clip(yhat_arr - z_low * mad_std, 0, None)
                hi_fb = np.clip(yhat_arr + z_up * mad_std, 0, None)
            else:
                lo_fb = (1.0 - pct) * yhat_arr
                hi_fb = (1.0 + pct) * yhat_arr

            lo_arr = np.where(np.isfinite(lo_arr), lo_arr, lo_fb)
            hi_arr = np.where(np.isfinite(hi_arr), hi_arr, hi_fb)

        # Final clipping and integrity check
        yhat_arr = np.clip(yhat_arr, 0, None)
        lo_arr = np.clip(lo_arr, 0, None)
        hi_arr = np.clip(hi_arr, 0, None)

        if not np.all(np.isfinite(yhat_arr)):
            logger.warning(
                "NeuralProphet.predict: non-finite values remain after fallback; returning NaNs."
            )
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

        # Optional strict guard for dev
        strict = bool(getattr(self.config, "neuralprophet_fail_on_fallback", False))
        thresh = float(getattr(self.config, "neuralprophet_fail_threshold", 0.8))
        fallback_ratio = (nonfinite / total) if total > 0 else 0.0
        if strict and fallback_ratio >= thresh:
            raise RuntimeError(
                f"NeuralProphet fallback ratio {fallback_ratio:.2f} exceeds threshold {thresh:.2f}."
            )

        # Record diagnostics (and a quick MoY equality check)
        fb_vec = self._fallback_month_means(idx)
        try:
            moy_allclose = bool(np.allclose(yhat_arr, fb_vec, rtol=1e-9, atol=1e-6))
        except Exception:
            moy_allclose = False

        self._diag["predict"] = {
            **(self._diag.get("predict", {}) or {}),
            "found_yhat_reason": scan.found_reason,
            "nonfinite_yhat": nonfinite,
            "total_months": total,
            "fallback_ratio": float(fallback_ratio),
            "moy_allclose": bool(moy_allclose),
        }

        return pd.DataFrame(
            {"forecast": yhat_arr, "ci_lower": lo_arr, "ci_upper": hi_arr}, index=idx
        ).rename_axis("ds")

    def get_diagnostics(self) -> Dict[str, object]:
        """
        JSON-serializable diagnostics:
          - fit: cache hit, history span, quantiles (and failure info if any)
          - predict: mode, raw columns, fallback ratio, 'moy_allclose'
          - raw_fc_head: 5-row sample of NP's raw predict dataframe (if available)
        """
        out: Dict[str, object] = {}
        try:
            out.update(self._diag)
            if self._last_raw_fc is not None:
                out.setdefault("predict", {})
                out["predict"] = {
                    **out["predict"],  # type: ignore[index]
                    "raw_fc_head": self._last_raw_fc.head(5).to_dict(orient="list"),
                }
        except Exception:
            pass
        return out
