"""
ModelController orchestrates model instantiation, OOF building, and aligned predictions.

Enhancements
------------
- Robust MAPE everywhere: standardized on app.core.metrics.mape to avoid infinities
  when actuals are zero or near-zero. This replaces sklearn's mean_absolute_percentage_error
  in OOF fold metrics and in incremental diagnostics.
- Configurable month-of-year fallback statistic ("mean" or "median") via
  ForecastConfig.month_fallback_stat. This improves robustness for skewed series.
- Retains robust NaN patching for per-model predictions and oof_df generation.
- Optional text progress bar during OOF building and final per-model forecast.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import logging
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np
import pandas as pd

from .registry import MODEL_REGISTRY
from .base import ForecastModel
from ..domain import SeriesState
from ..core.metrics import smape, mase, mape  # standardized robust metrics
from ..utils.progress import ProgressBar

logger = logging.getLogger(__name__)


@dataclass
class OOFBundle:
    """
    Container for out-of-fold (OOF) data used by aggregation selection and diagnostics.

    Attributes
    ----------
    X : np.ndarray
        Stacked per-model OOF predictions, shape (n_samples, n_models).
    y : np.ndarray
        Corresponding actual values, shape (n_samples,).
    months : np.ndarray
        Month-of-year for each row in X/y (1..12), aligned with chronological order.
    avg_mape : Dict[str, float]
        Average robust MAPE per model across CV folds.
    avg_smape : Dict[str, float]
        Average SMAPE per model across CV folds.
    avg_mase : Dict[str, float]
        Average MASE per model across CV folds.
    oof_df : pd.DataFrame
        Index: ds (DatetimeIndex); Columns: per-model predictions + 'actual'.
        Chronological and NaN-free by construction.
    """

    X: np.ndarray
    y: np.ndarray
    months: np.ndarray
    avg_mape: Dict[str, float]
    avg_smape: Dict[str, float]
    avg_mase: Dict[str, float]
    oof_df: pd.DataFrame  # index=ds, columns=model_names + ['actual']


class ModelController:
    """
    Materializes requested models, builds OOF predictions and per-model forecasts, and
    provides helper utilities for one-step predictions and training context overrides.
    """

    def __init__(self, config):
        self.config = config
        available = sorted(MODEL_REGISTRY.keys())
        self.models: List[ForecastModel] = []
        for n in config.models:
            if n not in MODEL_REGISTRY:
                logger.warning(
                    "Model '%s' not registered – skipping. Available: %s",
                    n,
                    ", ".join(available) if available else "<none>",
                )
                continue
            cls = MODEL_REGISTRY[n]["class"]
            self.models.append(cls(n, config))

        if not self.models:
            logger.error(
                "No valid models instantiated. Requested=%s, Available=%s.",
                (
                    ", ".join(config.models)
                    if getattr(config, "models", None)
                    else "<none>"
                ),
                ", ".join(available) if available else "<none>",
            )

    @property
    def model_names(self) -> List[str]:
        return [m.name for m in self.models]

    @contextmanager
    def training_context(
        self, train_years: Optional[List[int]], backtest_year: Optional[int] = None
    ):
        """
        Temporarily override the controller's config to set training and backtest years.
        Ensures restoration after use.
        """
        old_train_years = getattr(self.config, "train_years", None)
        old_backtest_year = getattr(self.config, "backtest_year", None)
        safe_train_years: List[int] = list(train_years) if train_years is not None else []
        self.config.train_years = safe_train_years
        self.config.backtest_year = backtest_year
        try:
            yield
        finally:
            self.config.train_years = old_train_years
            self.config.backtest_year = old_backtest_year

    # --------- helpers ---------
    def _get_stat_func(self) -> Callable[[pd.Series], float]:
        """
        Returns the aggregator function for month-of-year fallback across training years,
        based on config.month_fallback_stat ("mean" | "median").
        """
        stat = str(getattr(self.config, "month_fallback_stat", "mean")).lower()
        if stat == "median":
            return lambda s: float(np.nanmedian(s.values.astype(float)))
        # default mean
        return lambda s: float(np.nanmean(s.values.astype(float)))

    def _fallback_month_means(
        self, seasonal_pivot: pd.DataFrame, tyears: List[int], m: int
    ) -> float:
        """
        Aggregated value over training years for month m; fallback to last train year; fallback to 0.0.

        The aggregation function (mean/median) is controlled by config.month_fallback_stat.
        """
        val = np.nan
        try:
            if seasonal_pivot is not None and not seasonal_pivot.empty and tyears:
                if m in seasonal_pivot.index:
                    series = seasonal_pivot.loc[m, tyears]
                    agg = self._get_stat_func()
                    val = agg(series)
                if not np.isfinite(val):
                    val = float(seasonal_pivot.loc[m, tyears[-1]])
        except Exception:
            val = np.nan
        if not np.isfinite(val):
            val = 0.0
        return val

    def _patch_preds_with_moy_fallback(
        self, preds: np.ndarray, seasonal_pivot: pd.DataFrame, tyears: List[int]
    ) -> np.ndarray:
        """
        Replace any non-finite predictions with a conservative month-of-year fallback.
        Assumes preds correspond to a contiguous set of future months, starting at +1.

        Note
        ----
        This function intentionally leaves NaNs in place for exact month mapping downstream.
        The per-ds patch (_patch_series_with_moy_fallback) performs the final fill based on ds.month.
        """
        out = preds.astype(float).copy()
        for i in range(len(out)):
            if not np.isfinite(out[i]):
                out[i] = np.nan  # per-ds month mapping will fill later
        return out

    def _patch_series_with_moy_fallback(
        self, s: pd.Series, seasonal_pivot: pd.DataFrame, tyears: List[int]
    ) -> pd.Series:
        """
        Patch a pd.Series indexed by ds with month-of-year aggregated values (mean/median) for non-finite entries.
        """
        if s.empty:
            return s
        s2 = s.astype(float).copy()
        month_stats = None
        if seasonal_pivot is not None and not seasonal_pivot.empty and tyears:
            try:
                agg_func = (
                    np.nanmedian
                    if str(getattr(self.config, "month_fallback_stat", "mean")).lower()
                    == "median"
                    else np.nanmean
                )
                month_stats = seasonal_pivot.loc[:, tyears].agg(agg_func, axis=1)  # index: 1..12
                month_stats = month_stats.astype(float)
            except Exception:
                month_stats = None
        for ds, val in s2.items():
            if not np.isfinite(val):
                m = int(pd.to_datetime(ds).month)
                fill = np.nan
                if (
                    month_stats is not None
                    and m in month_stats.index
                    and np.isfinite(month_stats.loc[m])
                ):
                    fill = float(month_stats.loc[m])
                if not np.isfinite(fill) and tyears:
                    try:
                        fill = float(seasonal_pivot.loc[m, tyears[-1]])
                    except Exception:
                        fill = np.nan
                s2.loc[ds] = 0.0 if not np.isfinite(fill) else fill
        return s2

    def build_oof(self, B: SeriesState) -> OOFBundle:
        """
        Build out-of-fold predictions for each model across historical years.

        Returns
        -------
        OOFBundle
            Aggregated OOF arrays/dataframe and average per-model error metrics
            using robust definitions (SMAPE, MASE, MAPE).
        """
        years = B.history_years
        k_models = len(self.models)
        if len(years) < 2 or k_models == 0:
            empty_df = pd.DataFrame(columns=self.model_names + ["actual"]).set_index(
                pd.DatetimeIndex([], name="ds")
            )
            return OOFBundle(
                X=np.empty((0, k_models), dtype=float),
                y=np.array([], dtype=float),
                months=np.array([], dtype=int),
                avg_mape={m.name: 1.0 for m in self.models},
                avg_smape={m.name: 1.0 for m in self.models},
                avg_mase={m.name: 1.0 for m in self.models},
                oof_df=empty_df,
            )

        total_steps = (len(years) - 1) * k_models
        pb = ProgressBar(
            total=total_steps,
            width=getattr(self.config, "progress_width", 40),
            desc="OOF CV",
            enable=getattr(self.config, "show_progress", True),
        )

        oof_preds = {m.name: [] for m in self.models}
        oof_actuals: List[np.ndarray] = []
        fold_MAPEs = {m.name: [] for m in self.models}
        fold_sMAPEs = {m.name: [] for m in self.models}
        fold_MASEs = {m.name: [] for m in self.models}
        oof_months: List[int] = []
        oof_rows: List[Dict] = []

        for byear in years[1:]:
            tyears = [y for y in years if y < byear]
            train_df = B.full_df_all[B.full_df_all["ds"].dt.year.isin(tyears)]
            actuals = B.seasonal_pivot_all[byear].sort_index().values
            months = list(range(1, len(actuals) + 1))
            oof_actuals.append(actuals)
            oof_months.extend(months)

            if (byear - 1) in B.seasonal_pivot_all.columns:
                naive = B.seasonal_pivot_all[byear - 1].sort_index().values
            else:
                naive = (
                    B.seasonal_pivot_all[tyears[-1]].sort_index().values
                    if tyears
                    else np.array([np.nan] * len(actuals))
                )

            with self.training_context(train_years=tyears, backtest_year=byear):
                this_fold_preds: Dict[str, np.ndarray] = {}
                for mdl in self.models:
                    try:
                        mdl.fit(train_df, B.seasonal_pivot_all)
                        preds_df = mdl.predict(len(actuals))
                        preds = preds_df["forecast"].values
                    except Exception:
                        preds = np.array([np.nan] * len(actuals), dtype=float)

                    # Patch at array level (placeholder), then per-ds when building oof_df
                    preds = self._patch_preds_with_moy_fallback(
                        preds, B.seasonal_pivot_all, tyears
                    )

                    this_fold_preds[mdl.name] = preds
                    oof_preds[mdl.name].append(preds)

                    # Build metrics on month-of-year patched (per-ds patch handled below)
                    safe_preds = preds.copy()
                    for i in range(len(safe_preds)):
                        if not np.isfinite(safe_preds[i]):
                            m_i = i + 1
                            safe_preds[i] = self._fallback_month_means(
                                B.seasonal_pivot_all, tyears, m_i
                            )

                    try:
                        fold_MAPEs[mdl.name].append(mape(actuals, safe_preds))
                    except Exception:
                        fold_MAPEs[mdl.name].append(np.nan)
                    try:
                        fold_sMAPEs[mdl.name].append(smape(actuals, safe_preds))
                    except Exception:
                        fold_sMAPEs[mdl.name].append(np.nan)
                    try:
                        fold_MASEs[mdl.name].append(mase(actuals, safe_preds, naive))
                    except Exception:
                        fold_MASEs[mdl.name].append(np.nan)

                    pb.update(1)

                # Per-month OOF rows with per-ds patching (so oof_df has no NaNs)
                for i, m in enumerate(months):
                    ds = pd.to_datetime(f"{byear}-{int(m):02d}-01")
                    row = {}
                    for name in self.model_names:
                        v = float(this_fold_preds[name][i])
                        if not np.isfinite(v):
                            v = self._fallback_month_means(
                                B.seasonal_pivot_all, tyears, m
                            )
                        row[name] = v
                    row["actual"] = float(actuals[i])
                    row["ds"] = ds
                    oof_rows.append(row)

        pb.close()

        # Flatten X, y
        X_rows: List[List[float]] = []
        y_vals: List[float] = []
        for fi in range(len(oof_actuals)):
            a = oof_actuals[fi]
            for mi in range(len(a)):
                row = [oof_preds[m.name][fi][mi] for m in self.models]
                # Make sure X has finite values
                for j, v in enumerate(row):
                    if not np.isfinite(v):
                        month = mi + 1
                        row[j] = self._fallback_month_means(
                            B.seasonal_pivot_all, years[: fi + 1], month
                        )
                X_rows.append(row)
                y_vals.append(a[mi])

        X = (
            np.array(X_rows, dtype=float)
            if len(X_rows)
            else np.empty((0, k_models), dtype=float)
        )
        y = np.array(y_vals, dtype=float) if len(y_vals) else np.array([], dtype=float)
        avg_mape = {m.name: float(np.nanmean(fold_MAPEs[m.name])) for m in self.models}
        avg_smape = {
            m.name: float(np.nanmean(fold_sMAPEs[m.name])) for m in self.models
        }
        avg_mase = {m.name: float(np.nanmean(fold_MASEs[m.name])) for m in self.models}

        oof_df = pd.DataFrame(oof_rows)
        if not oof_df.empty:
            oof_df = (
                oof_df.set_index(pd.to_datetime(oof_df["ds"]))
                .drop(columns=["ds"])
                .sort_index()
            )
            for n in self.model_names:
                if n not in oof_df.columns:
                    oof_df[n] = np.nan
            oof_df = oof_df[self.model_names + ["actual"]]

        return OOFBundle(
            X=X,
            y=y,
            months=np.array(oof_months, dtype=int),
            avg_mape=avg_mape,
            avg_smape=avg_smape,
            avg_mase=avg_mase,
            oof_df=oof_df,
        )

    def forecast_needed(
        self, B: SeriesState, periods_full: int, needed_dates: pd.DatetimeIndex, seasonal_pivot_for_models: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Fit each model on the chosen training years and produce aligned point/CI series
        for the required future timestamps.

        Returns
        -------
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
            (df_fc, df_lo, df_hi) frames with per-model columns, indexed by needed_dates.
        """
        preds: Dict[str, pd.Series] = {}
        los: Dict[str, pd.Series] = {}
        his: Dict[str, pd.Series] = {}

        current_train_years = getattr(self.config, "train_years", B.history_years)
        safe_train_years: List[int] = current_train_years if current_train_years else B.history_years

        pb = ProgressBar(
            total=len(self.models),
            width=getattr(self.config, "progress_width", 40),
            desc="Forecast(models)",
            enable=getattr(self.config, "show_progress", True),
        )

        # CI fallback pct (±p%) when model lacks quantiles
        ci_pct = float(
            getattr(
                self.config,
                "np_fallback_ci_pct",
                getattr(self.config, "fallback_ci_pct", 0.20),
            )
        )

        with self.training_context(train_years=safe_train_years, backtest_year=None):
            for mdl in self.models:
                try:
                    mdl.fit(B.full_df_all, seasonal_pivot_for_models)
                    dfp = (
                        mdl.predict(periods_full)
                        if periods_full > 0
                        else pd.DataFrame(
                            columns=["forecast", "ci_lower", "ci_upper"],
                            index=pd.DatetimeIndex([], name="ds"),
                        )
                    )
                    s_fc = dfp["forecast"].reindex(needed_dates)
                    s_lo = dfp["ci_lower"].reindex(needed_dates)
                    s_hi = dfp["ci_upper"].reindex(needed_dates)

                    # Patch non-finite forecasts with month-of-year fallback
                    if s_fc.isna().any() or (~np.isfinite(s_fc.values)).any():
                        s_fc = self._patch_series_with_moy_fallback(
                            s_fc, seasonal_pivot_for_models, safe_train_years
                        )

                    # Patch missing bounds with symmetric ±pct band around point forecasts
                    if s_lo.isna().all() and s_hi.isna().all():
                        s_lo = (1.0 - ci_pct) * s_fc
                        s_hi = (1.0 + ci_pct) * s_fc
                    else:
                        # Where one side is missing, synthesize from other side or from pct band
                        s_lo = s_lo.fillna((1.0 - ci_pct) * s_fc)
                        s_hi = s_hi.fillna((1.0 + ci_pct) * s_fc)

                    preds[mdl.name] = s_fc.clip(lower=0)
                    los[mdl.name] = s_lo.clip(lower=0)
                    his[mdl.name] = s_hi.clip(lower=0)
                except Exception:
                    # Total failure: synthesize from month stats to avoid NaN columns
                    filler = self._patch_series_with_moy_fallback(
                        pd.Series(index=needed_dates, dtype=float),
                        seasonal_pivot_for_models,
                        safe_train_years,
                    )
                    preds[mdl.name] = filler
                    los[mdl.name] = (1.0 - ci_pct) * filler
                    his[mdl.name] = (1.0 + ci_pct) * filler
                pb.update(1)

        pb.close()

        df_fc = pd.DataFrame(preds, index=needed_dates)
        df_lo = pd.DataFrame(los, index=needed_dates)
        df_hi = pd.DataFrame(his, index=needed_dates)
        return df_fc, df_lo, df_hi

    def one_step_predict(
        self, df_train: pd.DataFrame, seasonal_pivot_for_mc: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Produce one-step-ahead predictions for each registered model given a training
        frame up to (and excluding) the prediction timestamp.

        Returns
        -------
        Dict[str, float]
            Mapping model name -> next-period forecast (float, possibly NaN if model fails).
        """
        row: Dict[str, float] = {}
        current_train_years = getattr(self.config, "train_years", []) or []
        with self.training_context(train_years=current_train_years, backtest_year=None):
            for mdl in self.models:
                try:
                    mdl.fit(df_train, seasonal_pivot_for_mc)
                    one = mdl.predict(1)
                    p = float(one["forecast"].iloc[-1]) if not one.empty else float("nan")
                except Exception:
                    p = float("nan")
                row[mdl.name] = p
        return row
