# app/pipeline.py
"""
Forecasting pipeline with Champion–Challenger selection, storage, evaluation,
configurable fallback CI band for NP, model caching, reduced logging noise, text progress bars,
and full‑year roll‑ups.

New in this version
-------------------
- Excel writer respects the pipeline's save_dir via ExcelResultsWriter(base_dir=save_dir).
- Global CI quantiles on ForecastConfig (ci_lower_q/ci_upper_q), used by bootstrap CI.
- ResidualBootstrapCI options: error_mode and similar_month_pool wired from config.
- Optional non-negative Ridge stacking via ForecastConfig.ridge_non_negative.
- Champion–Challenger stability penalty weight (tie_breaker_weight) configurable and
  passed to OverfitGuard.

Updates (2025-09-11)
--------------------
- Full-year roll-up:
  * EnsembleForecastOperator.forecast constructs 12-month full-year frames that
    combine actuals (where known) with forecasts for missing months. It computes
    annual_total/low/high on ForecastResult.
  * ForecastPipeline can output full-year CSV/plot/Excel when
    ForecastConfig.write_full_year_output=True (default False for backward compatibility).
- Notes in Excel:
  * Pipeline passes a human-readable notes block (aggregation mode, selected functional,
    champion, and leaderboard top-K) to ExcelResultsWriter.write(..., notes=...).
- Defaults aging:
  * ForecastConfig.forecast_year defaults to the current UTC year via default_factory.

Enhancements (2025-09-11, this refactor)
----------------------------------------
- Multiplicative CI residuals:
  * When residual_ci_error_mode == "multiplicative", residuals are computed and stored
    as relative deviations r = (y - ŷ) / max(|y|, eps) during operator.fit; the CI
    estimator then applies y_draw = point * (1 + r).
- Full-year per-model fills:
  * New config flag write_model_actuals_in_full_year controls whether per-model columns
    in full_year_df are filled with the actual for months with known actuals (True,
    backward-compatible) or left as NaN (False) to preserve model identities.

Additional improvements in this update
--------------------------------------
- Early-FY fallback visibility:
  * Emit an INFO log when any needed forecast dates precede last_observed_date (these
    early-FY missing months will be filled via month-of-year fallback, not backcast).
- Persist stacker imputation diagnostics:
  * Persist the last imputation diagnostics (if produced by a stacker) into state.pkl and
    include a small summary in meta.json for auditability.
- Interpretability breadcrumbs:
  * For RidgeStackingFunctional, persist both raw coefficients and normalized_weights to
    facilitate downstream dashboards and audits (also added to meta.json).
- Champion–Challenger summary:
  * Save a compact selection summary (champion, tail_smape, penalized_score) into meta.json.
- Prefixed logger:
  * Use a series/year–prefixed logger (from app.utils.logging) to make multi-series logs clearer.
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Literal, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core.aggregation import (
    AggregationFunctional,
    BlendFunctional,
    InverseErrorWeightsFunctional,
    RandomTreesStackingFunctional,
    RidgeStackingFunctional,
    SimpleMeanFunctional,
)
from .core.ci import ResidualBootstrapCI
from .core.online_weights import OnlineInverseErrorWeightsFunctional
from .domain import ForecastOperator, ForecastResult, SeriesState
from .evaluation.evaluator import Evaluator
from .models import MODEL_REGISTRY, ModelController
from .selection.aggregator_select import (
    AggregatorFactory,
    AggregatorSpec,
    ChampionChallengerSelector,
    OverfitGuard,
)
from .storage.store import ForecastStore

# Optional prefixed-logger helper
try:
    # Expected to be provided by app/utils/logging.py as per recommendation.
    # The helper should return a LoggerAdapter or similar that prefixes logs with series/year.
    from .utils.logging import get_series_logger  # type: ignore
except Exception:  # pragma: no cover

    def get_series_logger(
        base_logger: logging.Logger, series_id: str, year: int
    ) -> logging.Logger:
        """
        Fallback: return the base logger unchanged if the helper is not available.
        """
        return base_logger


@dataclass
class ForecastConfig:
    """
    Configuration for the forecasting pipeline.

    The defaults reflect a reasonable ensemble for seasonal monthly business series.
    """

    # Runtime
    forecast_year: int = field(default_factory=lambda: datetime.utcnow().year)
    random_state: int = 42
    log_level: str = "INFO"
    external_log_level: str = "WARNING"  # quiet 3rd-party libs
    configure_logging: bool = True

    # Models
    models: List[str] = field(
        default_factory=lambda: [
            "SeasonalNaive",
            "NeuralProphet",
            "MonteCarlo",
            "ARIMA",
            "Prophet",
            "HoltWinters",
        ]
    )

    # Ensemble selection
    weighting_metric: Literal["SMAPE", "MAPE", "COMPOSITE"] = "SMAPE"
    weighting_eps: float = 1e-9

    aggregator_mode: Literal["FIXED", "AUTO_CC"] = "FIXED"
    aggregator: Literal[
        "SIMPLE_MEAN",
        "INVERSE_ERROR",
        "BLEND",
        "RIDGE_STACKING",
        "RANDOM_TREES_STACKING",
        "ONLINE_INVERSE_ERROR",
    ] = "BLEND"
    blend_ratio: float = 0.5
    ridge_alphas: List[float] = field(default_factory=lambda: [0.1, 1.0, 10.0])
    ridge_non_negative: bool = False  # Opt-in non-negative linear stacking
    rf_n_estimators: int = 200
    rf_max_depth: Optional[int] = None
    rf_min_samples_leaf: int = 2

    # AUTO_CC candidates and validation
    aggregator_candidates: List[Dict] = field(
        default_factory=lambda: [
            {"name": "BLEND", "params": {"alpha": 0.5}},
            {"name": "INVERSE_ERROR", "params": {}},
            {"name": "SIMPLE_MEAN", "params": {}},
            {"name": "RIDGE_STACKING", "params": {"alphas": [0.1, 1.0, 10.0]}},
            {"name": "RANDOM_TREES_STACKING", "params": {"n_estimators": 200}},
            {"name": "ONLINE_INVERSE_ERROR", "params": {"decay": 0.8}},
        ]
    )
    validation_tail_months: int = 4
    overfit_ratio_tol: float = 0.35
    overfit_abs_tol: float = 0.05
    overfit_min_tail_months: int = 3
    complexity_penalty: float = 0.02
    stability_tie_breaker_weight: float = 0.001
    top_k_challengers: int = 2

    # CI and bootstrap
    prefer_bootstrap_ci: bool = True
    residual_ci_conditioning: bool = True
    residual_ci_error_mode: Literal["additive", "multiplicative"] = "additive"
    residual_ci_similar_month_pool: Literal["none", "quarter"] = "none"
    ci_lower_q: float = 0.05
    ci_upper_q: float = 0.95
    mc_simulations: int = 5000

    # ARIMA/HW
    arima_p: range = field(default_factory=lambda: range(0, 3))
    arima_d: range = field(default_factory=lambda: range(0, 3))
    arima_q: range = field(default_factory=lambda: range(0, 3))
    hw_trend_options: List[Optional[str]] = field(
        default_factory=lambda: ["add", "mul", None]
    )
    hw_seasonal_options: List[Optional[str]] = field(
        default_factory=lambda: ["add", "mul", None]
    )

    # NeuralProphet
    np_quantiles: List[float] = field(default_factory=lambda: [0.05, 0.5, 0.95, 0.99])
    np_fallback_ci_pct: float = 0.20  # ±p% band when NP quantiles missing

    # Month-of-year fallback behavior for NaN patches
    month_fallback_stat: Literal["mean", "median"] = "mean"

    # Parallelism (joblib)
    parallel_jobs: int = 1

    # Progress/UI
    show_progress: bool = True
    progress_width: int = 40

    # Output
    write_excel_results: bool = True
    # Write full-year (12 months) rows into artifacts (CSV/plot/Excel)
    write_full_year_output: bool = False
    # Control per-model columns in full-year for months with actuals
    write_model_actuals_in_full_year: bool = True


def _build_fixed_aggregator(cfg: ForecastConfig) -> AggregationFunctional:
    """
    Construct a fixed aggregation functional from config.
    """
    name = cfg.aggregator
    if name == "SIMPLE_MEAN":
        return SimpleMeanFunctional()
    if name == "INVERSE_ERROR":
        return InverseErrorWeightsFunctional(eps=cfg.weighting_eps)
    if name == "RIDGE_STACKING":
        return RidgeStackingFunctional(
            alphas=cfg.ridge_alphas,
            non_negative=cfg.ridge_non_negative,
        )
    if name == "RANDOM_TREES_STACKING":
        return RandomTreesStackingFunctional(
            n_estimators=cfg.rf_n_estimators,
            max_depth=cfg.rf_max_depth,
            random_state=cfg.random_state,
            min_samples_leaf=cfg.rf_min_samples_leaf,
        )
    if name == "ONLINE_INVERSE_ERROR":
        return OnlineInverseErrorWeightsFunctional(eps=cfg.weighting_eps, decay=0.8)

    # Default BLEND: InverseError + SimpleMean
    A = InverseErrorWeightsFunctional(eps=cfg.weighting_eps)
    B = SimpleMeanFunctional()
    return BlendFunctional(A=A, B=B, alpha=cfg.blend_ratio)


class EnsembleForecastOperator(ForecastOperator):
    """
    Implements F: SeriesState -> ForecastResult using an ensemble of models and
    a selected aggregation functional (fixed or CC-selected).
    """

    def __init__(self, cfg: ForecastConfig):
        self.cfg = cfg
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.models = ModelController(cfg)
        self.functional: AggregationFunctional = _build_fixed_aggregator(cfg)
        self.per_model_error: Dict[str, float] = {}
        self.residuals_all: np.ndarray = np.array([])
        self.residuals_by_month: Dict[int, np.ndarray] = {
            m: np.array([]) for m in range(1, 13)
        }
        self.oof_summary: Dict[str, Dict[str, float]] = {}
        self.champion_spec: Optional[Dict] = None
        self.leaderboard: Optional[List[Dict]] = None

    # -------------------- Training --------------------

    def fit(self, B: SeriesState) -> "EnsembleForecastOperator":
        """
        Fit constituent models, compute OOF residuals, and select/fit the aggregation functional.

        Multiplicative CI mode:
            If cfg.residual_ci_error_mode == "multiplicative", we compute and store
            relative residuals r = (y - ŷ) / max(|y|, eps); otherwise we store
            additive residuals e = y - ŷ.
        """
        from .models.controller import OOFBundle  # local import for type hints

        bundle: OOFBundle = self.models.build_oof(B)

        # Choose the per-model error used by inverse-error style aggregators
        wm = self.cfg.weighting_metric.upper()
        if wm == "MAPE":
            self.per_model_error = bundle.avg_mape
        elif wm == "COMPOSITE":
            self.per_model_error = {
                k: 0.5 * bundle.avg_smape[k] + 0.5 * bundle.avg_mase[k]
                for k in bundle.avg_smape
            }
        else:
            self.per_model_error = bundle.avg_smape

        # Champion–Challenger selection (optional)
        if self.cfg.aggregator_mode == "AUTO_CC":
            specs = [
                AggregatorSpec(name=str(s["name"]), params=dict(s.get("params", {})))
                for s in self.cfg.aggregator_candidates
            ]
            L = max(1, int(self.cfg.validation_tail_months))
            oof_df = bundle.oof_df.copy()
            tail_df = oof_df.iloc[-L:] if not oof_df.empty else oof_df

            guard = OverfitGuard(
                ratio_tol=self.cfg.overfit_ratio_tol,
                abs_tol=self.cfg.overfit_abs_tol,
                min_tail_months=self.cfg.overfit_min_tail_months,
                complexity_penalty=self.cfg.complexity_penalty,
                min_models_covered=0.0,  # preserved default
                tie_breaker_weight=self.cfg.stability_tie_breaker_weight,
            )
            selector = ChampionChallengerSelector(guard)
            sel = selector.select(
                specs=specs,
                X=bundle.X,
                y=bundle.y,
                model_names=self.models.model_names,
                per_model_error=self.per_model_error,
                oof_df=oof_df,
                tail_df=tail_df,
            )
            self.champion_spec = {
                "name": sel.champion.name,
                "params": sel.champion.params,
            }
            self.leaderboard = [
                {
                    "name": s.spec.name,
                    "params": s.spec.params,
                    "oof_smape": s.oof_smape,
                    "tail_smape": s.tail_smape,
                    "generalization_gap": s.generalization_gap,
                    "complexity": s.complexity,
                    "penalized_score": s.penalized_score,
                    "flagged_overfit": s.flagged_overfit,
                    "tail_resid_var": s.tail_resid_var,
                    "avg_model_coverage": s.avg_model_coverage,
                    "disqualified_reason": s.disqualified_reason,
                }
                for s in sel.leaderboard
            ]
            self.functional = AggregatorFactory.create(sel.champion)

        # Fit the chosen functional
        self.functional.fit(
            bundle.X, bundle.y, self.models.model_names, self.per_model_error
        )

        # Collect residuals for bootstrap CI
        if bundle.X.shape[0] > 0:
            M_df = pd.DataFrame(bundle.X, columns=self.models.model_names)
            ens_oof = self.functional.aggregate(M_df).values
            if self.cfg.residual_ci_error_mode == "multiplicative":
                # Relative residuals r = (y - ŷ) / |y|
                denom = np.maximum(np.abs(bundle.y), 1e-9)
                residuals = (bundle.y - ens_oof) / denom
            else:
                # Additive residuals e = y - ŷ
                residuals = bundle.y - ens_oof
        else:
            residuals = np.array([], dtype=float)

        self.residuals_all = residuals
        months_arr = bundle.months
        self.residuals_by_month = {m: np.array([]) for m in range(1, 13)}
        if len(months_arr) == len(residuals) and len(residuals) > 0:
            for m in range(1, 13):
                mask = months_arr == m
                self.residuals_by_month[m] = (
                    residuals[mask] if np.any(mask) else np.array([])
                )

        self.oof_summary = {
            "avg_mape": {k: float(v) for k, v in bundle.avg_mape.items()},
            "avg_smape": {k: float(v) for k, v in bundle.avg_smape.items()},
            "avg_mase": {k: float(v) for k, v in bundle.avg_mase.items()},
        }

        # Compact, useful logs
        self.logger.info("Model,AvgMAPE,AvgSMAPE,AvgMASE")
        for name in self.models.model_names:
            self.logger.info(
                f"{name},{self.oof_summary['avg_mape'][name]:.4f},"
                f"{self.oof_summary['avg_smape'][name]:.4f},"
                f"{self.oof_summary['avg_mase'][name]:.4f}"
            )
        agg_name = self.functional.get_name()
        self.logger.info(
            "Aggregation: %s | Mode: %s | Weighting: %s",
            agg_name,
            self.cfg.aggregator_mode,
            self.cfg.weighting_metric,
        )
        if self.leaderboard:
            self.logger.info("Champion–Challenger leaderboard (penalized_score asc):")
            for r in self.leaderboard[: self.cfg.top_k_challengers + 1]:
                mark = ""
                if r.get("disqualified_reason"):
                    mark = f"DISQ({r['disqualified_reason']})"
                elif r.get("flagged_overfit"):
                    mark = "OVERFIT!"
                self.logger.info(
                    " - %s gap=%.4f tail=%.4f oof=%.4f penalized=%.4f %s",
                    r["name"],
                    r["generalization_gap"],
                    r["tail_smape"],
                    r["oof_smape"],
                    r["penalized_score"],
                    mark,
                )

        return self

    # -------------------- Forecasting --------------------

    def forecast(self, B: SeriesState) -> ForecastResult:
        """
        Produce per-month forecasts for the missing months of the forecast year,
        and construct full-year (12-month) frames with actuals + forecasts.
        """
        fy = B.forecast_year
        missing_months = [
            int(m)
            for m, v in B.seasonal_pivot_all[fy].items()
            if pd.isna(v)  # robust NaN check
        ]
        needed_dates = pd.DatetimeIndex(
            [pd.to_datetime(f"{fy}-{m:02d}-01") for m in missing_months], name="ds"
        ).sort_values()

        # If nothing missing, echo actuals
        if len(needed_dates) == 0:
            df_act = B.seasonal_pivot_all[fy].copy()
            idx = pd.DatetimeIndex(
                [pd.to_datetime(f"{fy}-{m:02d}-01") for m in df_act.index], name="ds"
            )
            df_fc = pd.DataFrame({"Ensemble": df_act.values}, index=idx)
            df_lo = df_fc.copy()
            df_hi = df_fc.copy()
            df_fc["High_Midpoint"] = df_fc["Ensemble"]
            df_fc["Low_Midpoint"] = df_fc["Ensemble"]
            # Build full-year frames (all actuals)
            full_year_df = df_fc.copy()
            full_year_lo = df_lo.copy()
            full_year_hi = df_hi.copy()
            annual = float(np.nansum(full_year_df["Ensemble"].values))
            return ForecastResult(
                df_fc=df_fc,
                df_lo=df_lo,
                df_hi=df_hi,
                full_year_df=full_year_df,
                full_year_lo=full_year_lo,
                full_year_hi=full_year_hi,
                annual_total=annual,
                annual_low=annual,
                annual_high=annual,
            )

        # Determine forecast horizon relative to last observed date
        last = B.last_observed_date
        end = pd.to_datetime(f"{fy}-12-01")
        periods_full = max(0, (end.year - last.year) * 12 + (end.month - last.month))

        # Include partial current-year actuals in model training pivots if present
        train_years_for_models = B.history_years.copy()
        if B.seasonal_pivot_all[fy].notna().any():
            train_years_for_models.append(fy)
        seasonal_pivot_for_models = B.seasonal_pivot_all[train_years_for_models]

        # Per-model point and bound predictions
        df_fc_models, df_lo_models, df_hi_models = self.models.forecast_needed(
            B, periods_full, needed_dates, seasonal_pivot_for_models
        )

        # Aggregate point forecasts
        ensemble_series = self.functional.aggregate(df_fc_models)
        df_fc = df_fc_models.copy()
        df_fc["Ensemble"] = np.clip(ensemble_series.values, 0, None)

        # Aggregate bounds (bootstrap CI preferred)
        df_lo = df_lo_models.copy()
        df_hi = df_hi_models.copy()
        if self.cfg.prefer_bootstrap_ci and len(self.residuals_all) > 10:
            ci = ResidualBootstrapCI(
                simulations=self.cfg.mc_simulations,
                random_state=self.cfg.random_state,
                condition_by_month=self.cfg.residual_ci_conditioning,
                error_mode=self.cfg.residual_ci_error_mode,
                similar_month_pool=self.cfg.residual_ci_similar_month_pool,
            ).compute(
                index=needed_dates,
                ensemble_point_forecast=df_fc["Ensemble"],
                residuals_all=self.residuals_all,
                residuals_by_month=self.residuals_by_month,
                lower_q=self.cfg.ci_lower_q,
                upper_q=self.cfg.ci_upper_q,
            )
            df_lo["Ensemble"] = np.clip(ci["low"].values, 0, None)
            df_hi["Ensemble"] = np.clip(ci["high"].values, 0, None)
        else:
            lo_series = self.functional.aggregate(df_lo_models)
            hi_series = self.functional.aggregate(df_hi_models)
            df_lo["Ensemble"] = np.clip(lo_series.values, 0, None)
            df_hi["Ensemble"] = np.clip(hi_series.values, 0, None)

        # Defensive: if an actual became available between "missing-months" detection
        # and this write, overwrite all columns for that row (including per-model)
        # with the actual value in df_fc/df_lo/df_hi to reflect ground truth.
        for ds in df_fc.index:
            m = int(ds.month)
            actual = B.seasonal_pivot_all.at[m, fy]
            if pd.notna(actual):  # robust NaN check
                df_fc.loc[ds, :] = float(actual)
                df_lo.loc[ds, :] = float(actual)
                df_hi.loc[ds, :] = float(actual)

        # Midpoint helpers (for consumer UIs)
        df_fc["High_Midpoint"] = (df_fc["Ensemble"] + df_hi["Ensemble"]) / 2.0
        df_fc["Low_Midpoint"] = (df_fc["Ensemble"] + df_lo["Ensemble"]) / 2.0

        # -------- Full-year roll-up (12 months) --------
        fy_index = pd.DatetimeIndex(
            [pd.to_datetime(f"{fy}-{m:02d}-01") for m in range(1, 13)], name="ds"
        )
        full_year_df = pd.DataFrame(index=fy_index)
        # Start with Ensemble column
        ens = []
        hi_mid = []
        lo_mid = []
        # Per-model columns (mirror df_fc)
        model_cols = [
            c
            for c in df_fc.columns
            if c not in ["Ensemble", "High_Midpoint", "Low_Midpoint"]
        ]
        for ds in fy_index:
            m = int(ds.month)
            actual = B.seasonal_pivot_all.at[m, fy]
            if pd.notna(actual):
                # Known actual
                ens_val = float(actual)
                hi_mid_val = ens_val
                lo_mid_val = ens_val
                if self.cfg.write_model_actuals_in_full_year:
                    model_vals = {c: ens_val for c in model_cols}
                else:
                    # Preserve model identities: leave NaN for actual months
                    model_vals = {c: float("nan") for c in model_cols}
            else:
                # Missing month, use forecast
                if ds in df_fc.index:
                    row = df_fc.loc[ds]
                    ens_val = float(row["Ensemble"])
                    hi_mid_val = float(row["High_Midpoint"])
                    lo_mid_val = float(row["Low_Midpoint"])
                    model_vals = {c: float(row[c]) for c in model_cols}
                else:
                    # Should not happen, but be defensive
                    ens_val = float("nan")
                    hi_mid_val = float("nan")
                    lo_mid_val = float("nan")
                    model_vals = {c: float("nan") for c in model_cols}
            ens.append(ens_val)
            hi_mid.append(hi_mid_val)
            lo_mid.append(lo_mid_val)
            for c, v in model_vals.items():
                full_year_df.loc[ds, c] = v
        full_year_df["Ensemble"] = ens
        full_year_df["High_Midpoint"] = hi_mid
        full_year_df["Low_Midpoint"] = lo_mid

        # Full-year bounds (Ensemble only)
        full_year_lo = pd.DataFrame(index=fy_index, columns=["Ensemble"], dtype=float)
        full_year_hi = pd.DataFrame(index=fy_index, columns=["Ensemble"], dtype=float)
        for ds in fy_index:
            m = int(ds.month)
            actual = B.seasonal_pivot_all.at[m, fy]
            if pd.notna(actual):
                full_year_lo.loc[ds, "Ensemble"] = float(actual)
                full_year_hi.loc[ds, "Ensemble"] = float(actual)
            else:
                if ds in df_lo.index:
                    full_year_lo.loc[ds, "Ensemble"] = float(df_lo.loc[ds, "Ensemble"])
                else:
                    full_year_lo.loc[ds, "Ensemble"] = float("nan")
                if ds in df_hi.index:
                    full_year_hi.loc[ds, "Ensemble"] = float(df_hi.loc[ds, "Ensemble"])
                else:
                    full_year_hi.loc[ds, "Ensemble"] = float("nan")

        # Annual totals (full-year)
        annual = float(np.nansum(full_year_df["Ensemble"].values))
        annual_l = float(np.nansum(full_year_lo["Ensemble"].values))
        annual_h = float(np.nansum(full_year_hi["Ensemble"].values))

        return ForecastResult(
            df_fc=df_fc,
            df_lo=df_lo,
            df_hi=df_hi,
            full_year_df=full_year_df,
            full_year_lo=full_year_lo,
            full_year_hi=full_year_hi,
            annual_total=annual,
            annual_low=annual_l,
            annual_high=annual_h,
        )


class ForecastPipeline:
    """
    High-level, reproducible forecast pipeline:
      - Seeds RNGs
      - Fits operator
      - Runs incremental backtests for quick diagnostics
      - Writes artifacts (CSV/PNG/Excel)
      - Persists meta, state, predictions, OOF summary, retro metrics
    """

    def __init__(self, config: ForecastConfig):
        if config.configure_logging:
            logging.basicConfig(
                level=getattr(config, "log_level", "INFO"),
                format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            )
            # Quiet down noisy external libs
            ext_level = getattr(
                logging, str(config.external_log_level).upper(), logging.WARNING
            )
            for name in [
                "NP",
                "prophet",
                "cmdstanpy",
                "matplotlib",
                "statsmodels",
                "filelock",
            ]:
                logging.getLogger(name).setLevel(ext_level)
                # NeuralProphet sub-loggers
                logging.getLogger("NP.forecaster").setLevel(ext_level)
                logging.getLogger("NP.df_utils").setLevel(ext_level)
                logging.getLogger("NP.config").setLevel(ext_level)
                logging.getLogger("NP.utils").setLevel(ext_level)

        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        # Reproducible randomness
        np.random.seed(config.random_state)
        random.seed(config.random_state)
        try:
            import torch  # type: ignore

            torch.manual_seed(config.random_state)
        except Exception:
            pass

        self.config = config
        self.operator = EnsembleForecastOperator(config)
        self.evaluator = Evaluator()

    # -------------------- Diagnostics --------------------

    def incremental_backtests(
        self, B: SeriesState, functional: AggregationFunctional
    ) -> None:
        """
        Fast, incremental tail diagnostics for each historical year using the chosen functional.
        """
        years = list(B.seasonal_pivot_all.columns)
        if not years:
            return
        min_year = min(years)

        for y in years:
            if y == min_year:
                continue
            ser = B.seasonal_pivot_all[y].dropna()
            if ser.empty:
                continue

            # Progress bar replaces per-month info logs
            total = len(ser.index)
            from .utils.progress import ProgressBar

            pb = ProgressBar(
                total=total,
                width=getattr(self.config, "progress_width", 40),
                desc=f"IncBT {y}",
                enable=getattr(self.config, "show_progress", True),
            )

            months_known = sorted(ser.index.tolist())
            preds: List[float] = []
            acts: List[float] = []

            train_years = [h for h in B.history_years if h < y]
            sp_for_mc = (
                B.seasonal_pivot_all[train_years]
                if len(train_years)
                else pd.DataFrame()
            )

            for m in months_known:
                df_train = B.full_df_all[B.full_df_all["ds"].dt.year < y].copy()
                for pm in months_known:
                    if pm < m:
                        df_train = pd.concat(
                            [
                                df_train,
                                pd.DataFrame(
                                    [
                                        {
                                            "ds": pd.to_datetime(
                                                f"{y}-{int(pm):02d}-01"
                                            ),
                                            "y": float(B.seasonal_pivot_all.at[pm, y]),
                                        }
                                    ]
                                ),
                            ],
                            ignore_index=True,
                        )
                df_train = df_train.sort_values("ds").reset_index(drop=True)

                model_point = self.operator.models.one_step_predict(df_train, sp_for_mc)
                row_df = pd.DataFrame(
                    [model_point], index=[pd.to_datetime(f"{y}-{m:02d}-01")]
                )
                # Note: we keep the functional as-is; this is a quick diagnostic
                ens = float(functional.aggregate(row_df).iloc[0])

                actual = float(ser.at[m])
                preds.append(ens)
                acts.append(actual)
                pb.update(1)

            pb.close()

            # Compute quick metrics (not persisted)
            try:
                from app.core.metrics import mape as _mape, rmse as _rmse

                if len(preds) > 0 and np.all(np.isfinite(preds)):
                    cm = _mape(acts, preds) * 100.0
                    cr = _rmse(acts, preds)
                    self.logger.info(
                        "Incremental %s: MAPE%%=%.2f, RMSE=%.2f", y, cm, cr
                    )
                else:
                    self.logger.info("Incremental %s: insufficient predictions.", y)
            except Exception:
                self.logger.info("Incremental %s: metrics unavailable.", y)

    # -------------------- Artifacts --------------------

    def _plot_and_csv(
        self, series_id: str, fy: int, F: ForecastResult, out_dir: str
    ) -> str:
        """
        Write plot (PNG) and CSV artifacts for a run.

        - If config.write_full_year_output is True and full-year frames are present,
          the outputs contain 12 months; otherwise they contain only forecasted months.

        Returns
        -------
        str
            Absolute path to the saved PNG file (for embedding in Excel).
        """
        os.makedirs(out_dir, exist_ok=True)

        use_full_year = bool(
            self.config.write_full_year_output and F.full_year_df is not None
        )
        df_fc_plot = F.full_year_df if use_full_year else F.df_fc
        df_lo_plot = (
            F.full_year_lo
            if (use_full_year and F.full_year_lo is not None)
            else F.df_lo
        )
        df_hi_plot = (
            F.full_year_hi
            if (use_full_year and F.full_year_hi is not None)
            else F.df_hi
        )

        plt.figure(figsize=(12, 6))
        plt.fill_between(
            [int(pd.to_datetime(d).month) for d in df_lo_plot.index],
            df_lo_plot["Ensemble"].values,
            df_hi_plot["Ensemble"].values,
            color="gray",
            alpha=0.3,
            label="Ensemble CI",
        )
        plt.plot(
            [int(pd.to_datetime(d).month) for d in df_fc_plot.index],
            df_fc_plot["Ensemble"].values,
            marker="o",
            color="black",
            label="Ensemble",
        )

        styles = {name: meta["style"] for name, meta in MODEL_REGISTRY.items()}
        styles["High_Midpoint"] = ("dashdot", "purple")
        styles["Low_Midpoint"] = ("dashdot", "brown")

        for name in df_fc_plot.columns:
            if name == "Ensemble":
                continue
            ls, col = styles.get(name, ("solid", "gray"))
            plt.plot(
                [int(pd.to_datetime(d).month) for d in df_fc_plot.index],
                df_fc_plot[name].values,
                marker="o",
                linestyle=ls,
                color=col,
                label=name,
            )

        plt.title(f"{fy} Ensemble Forecast for {series_id}")
        plt.xlabel("Month")
        plt.ylabel("Amount ($)")
        plt.xticks(range(1, 13))
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plot_file = os.path.join(out_dir, "forecast_plot.png")
        plt.savefig(plot_file, dpi=300, bbox_inches="tight")
        plt.close()

        # CSV table
        hdr = ["Month", "Ensemble", "HighMidpoint", "LowMidpoint", "Low", "High"]
        model_cols = [
            c
            for c in df_fc_plot.columns
            if c not in ["Ensemble", "High_Midpoint", "Low_Midpoint"]
        ]
        csv_file = os.path.join(out_dir, "forecast.csv")
        lines = [",".join(hdr + model_cols)]
        for ds in df_fc_plot.index:
            month_num = int(pd.to_datetime(ds).month)
            values = [
                month_num,
                f"{df_fc_plot.loc[ds, 'Ensemble']:.2f}",
                f"{df_fc_plot.loc[ds, 'High_Midpoint']:.2f}",
                f"{df_fc_plot.loc[ds, 'Low_Midpoint']:.2f}",
                f"{df_lo_plot.loc[ds, 'Ensemble']:.2f}",
                f"{df_hi_plot.loc[ds, 'Ensemble']:.2f}",
            ] + [f"{df_fc_plot.loc[ds, c]:.2f}" for c in model_cols]
            lines.append(",".join(map(str, values)))
        annual, annual_l, annual_h = F.annual_summary()
        lines.extend(
            ["", f"Annual: ${annual:.2f} (CI: ${annual_l:.2f} - ${annual_h:.2f})"]
        )
        with open(csv_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        return plot_file

    # -------------------- Orchestration --------------------

    def run(
        self, state: SeriesState, save_dir: Optional[str] = "forecasts"
    ) -> ForecastResult:
        """
        Execute a full forecast run for a given SeriesState.

        Improvements in this implementation:
        - Emits an INFO log when early-FY missing months will be filled via fallback.
        - Persists stacker imputation diagnostics (if produced) into the saved state and meta.
        - Persists interpretability breadcrumbs (coefficients and normalized weights when available).
        - Adds a compact champion summary to meta.json.
        """
        # Reduce noise from optional libs during runs
        import warnings

        warnings.filterwarnings("ignore")

        # Prefixed logger for this series/year context
        run_logger = get_series_logger(
            self.logger, state.series_id, state.forecast_year
        )

        store = ForecastStore(base_dir=save_dir or "forecasts")
        prev = (
            store.load_state(state.series_id, state.forecast_year) if save_dir else None
        )

        # Detect early-FY missing months relative to last_observed_date and emit INFO
        try:
            fy = state.forecast_year
            last = pd.to_datetime(state.last_observed_date).normalize()
            last_month_start = pd.to_datetime(f"{last.year}-{int(last.month):02d}-01")
            missing = [
                int(m) for m, v in state.seasonal_pivot_all[fy].items() if pd.isna(v)
            ]
            needed_dates = pd.DatetimeIndex(
                [pd.to_datetime(f"{fy}-{m:02d}-01") for m in missing], name="ds"
            ).sort_values()
            early_needed = [d for d in needed_dates if d < last_month_start]
            if early_needed:
                run_logger.info(
                    "Backcast disabled: early-FY missing months detected (%s) precede last observed %s; "
                    "these months will be filled via month-of-year fallback, not backcast modeling.",
                    ", ".join(
                        sorted(
                            {str(int(pd.to_datetime(d).month)) for d in early_needed}
                        )
                    ),
                    last_month_start.strftime("%Y-%m-%d"),
                )
        except Exception:
            # Best-effort informational log; continue regardless
            pass

        # Train operator and optionally merge past residual pools to stabilize CIs
        self.operator.fit(state)
        # Only merge previous residuals if CI modes match to avoid mixing residual definitions
        if prev and isinstance(prev.get("residuals_all"), np.ndarray):
            prev_mode = prev.get("ci_error_mode", None)
            cur_mode = self.config.residual_ci_error_mode
            if prev_mode == cur_mode:
                if (
                    len(self.operator.residuals_all) < 10
                    and len(prev["residuals_all"]) > 0
                ):
                    self.operator.residuals_all = np.concatenate(
                        [prev["residuals_all"], self.operator.residuals_all]
                    )[-500:]
                if prev.get("residuals_by_month"):
                    for m in range(1, 13):
                        old = np.array(prev["residuals_by_month"].get(m, []))
                        cur = np.array(self.operator.residuals_by_month.get(m, []))
                        if len(cur) < 3 and len(old) > 0:
                            self.operator.residuals_by_month[m] = old

        # Warm-start OnlineInverseError weights if previous state used it
        if prev:
            prev_func_state = prev.get("functional_state")
            prev_func_name = prev.get("functional_name")
            if (
                prev_func_name == "OnlineInverseErrorWeightsFunctional"
                and isinstance(
                    self.operator.functional, OnlineInverseErrorWeightsFunctional
                )
                and isinstance(prev_func_state, dict)
            ):
                try:
                    self.operator.functional = (
                        OnlineInverseErrorWeightsFunctional.from_state(prev_func_state)
                    )
                    run_logger.info(
                        "Warm-started ONLINE_INVERSE_ERROR weights from previous run."
                    )
                except Exception:
                    run_logger.warning(
                        "Failed to warm-start ONLINE_INVERSE_ERROR; continuing with freshly fitted weights."
                    )

        # Quick incremental backtests
        self.incremental_backtests(state, self.operator.functional)

        # Optional streaming update before forecasting if FY actuals exist
        try:
            if isinstance(
                self.operator.functional, OnlineInverseErrorWeightsFunctional
            ):
                fy = state.forecast_year
                fy_actuals = state.seasonal_pivot_all[fy].dropna()
                if not fy_actuals.empty:
                    idx = pd.to_datetime(
                        [f"{fy}-{int(m):02d}-01" for m in fy_actuals.index]
                    )
                    preds_rows = []
                    for m in fy_actuals.index:
                        df_train = state.full_df_all[
                            state.full_df_all["ds"].dt.year < fy
                        ].copy()
                        prior = [pm for pm in fy_actuals.index if pm < m]
                        for pm in prior:
                            df_train = pd.concat(
                                [
                                    df_train,
                                    pd.DataFrame(
                                        [
                                            {
                                                "ds": pd.to_datetime(
                                                    f"{fy}-{int(pm):02d}-01"
                                                ),
                                                "y": float(
                                                    state.seasonal_pivot_all.at[pm, fy]
                                                ),
                                            }
                                        ]
                                    ),
                                ],
                                ignore_index=True,
                            )
                        df_train = df_train.sort_values("ds").reset_index(drop=True)
                        # Seasonal pivot for one-step predict limited to history years
                        sp_for_mc = (
                            state.seasonal_pivot_all[state.history_years]
                            if state.history_years
                            else pd.DataFrame()
                        )
                        row = self.operator.models.one_step_predict(df_train, sp_for_mc)
                        row["ds"] = pd.to_datetime(f"{fy}-{int(m):02d}-01")
                        preds_rows.append(row)
                    if preds_rows:
                        preds_df = pd.DataFrame(preds_rows).set_index("ds").reindex(idx)
                        actuals_series = pd.Series(
                            fy_actuals.values, index=idx, dtype=float
                        )
                        self.operator.functional.update(
                            actuals=actuals_series, preds=preds_df
                        )
                        run_logger.info(
                            "ONLINE_INVERSE_ERROR: weights updated using %d FY actual months.",
                            len(fy_actuals),
                        )
        except Exception:
            # Streaming update is best-effort; proceed regardless
            pass

        # Forecast
        result = self.operator.forecast(state)

        # Persist artifacts & metadata
        run_id = ForecastStore.new_run_id()
        if save_dir:
            out_dir = store.run_dir(state.series_id, state.forecast_year, run_id)
            os.makedirs(out_dir, exist_ok=True)

            plot_file = self._plot_and_csv(
                state.series_id, state.forecast_year, result, str(out_dir)
            )

            # Compose optional notes for Excel
            notes_lines: List[str] = []
            agg_name = self.operator.functional.get_name()
            notes_lines.append(f"Aggregation: {agg_name}")
            notes_lines.append(f"Mode: {self.config.aggregator_mode}")
            notes_lines.append(f"Weighting: {self.config.weighting_metric}")
            if self.operator.champion_spec:
                notes_lines.append(
                    f"Champion: {self.operator.champion_spec.get('name')} "
                    f"params={self.operator.champion_spec.get('params')}"
                )
            if self.operator.leaderboard:
                notes_lines.append("Leaderboard (penalized_score asc):")
                for r in self.operator.leaderboard[: self.config.top_k_challengers + 1]:
                    mark = ""
                    if r.get("disqualified_reason"):
                        mark = f"DISQ({r['disqualified_reason']})"
                    elif r.get("flagged_overfit"):
                        mark = "OVERFIT!"
                    notes_lines.append(
                        f" - {r['name']} penalized={r['penalized_score']:.4f} "
                        f"tail={r['tail_smape']:.4f} oof={r['oof_smape']:.4f} "
                        f"gap={r['generalization_gap']:.4f} {mark}"
                    )
            notes = "\n".join(notes_lines) if notes_lines else None

            # Write/update the multi-sheet Excel workbook (config gated)
            if self.config.write_excel_results:
                from .io.exporters import ExcelResultsWriter

                hdr = [
                    "Month",
                    "Ensemble",
                    "HighMidpoint",
                    "LowMidpoint",
                    "Low",
                    "High",
                ]

                # Select which frames to send to Excel (full-year optional)
                use_full_year = bool(
                    self.config.write_full_year_output
                    and result.full_year_df is not None
                )
                df_fc_for_excel = result.full_year_df if use_full_year else result.df_fc
                df_lo_for_excel = (
                    result.full_year_lo
                    if use_full_year and result.full_year_lo is not None
                    else result.df_lo
                )
                df_hi_for_excel = (
                    result.full_year_hi
                    if use_full_year and result.full_year_hi is not None
                    else result.df_hi
                )

                model_cols = [
                    c
                    for c in df_fc_for_excel.columns
                    if c not in ["Ensemble", "High_Midpoint", "Low_Midpoint"]
                ]
                annual, annual_l, annual_h = result.annual_summary()
                ExcelResultsWriter(
                    forecast_year=self.config.forecast_year,
                    base_dir=save_dir or "forecasts",
                ).write(
                    sheet_name=state.series_id,
                    header=hdr,
                    df_fc=df_fc_for_excel,
                    df_lo=df_lo_for_excel,
                    df_hi=df_hi_for_excel,
                    model_cols=model_cols,
                    annual=annual,
                    annual_l=annual_l,
                    annual_h=annual_h,
                    plot_file=plot_file,
                    notes=notes,
                )

            # Build base meta
            meta = store.build_meta(
                series_id=state.series_id,
                year=state.forecast_year,
                as_of=datetime.utcnow().isoformat() + "Z",
                config={
                    "aggregator_mode": self.config.aggregator_mode,
                    "aggregator": self.config.aggregator,
                    "aggregator_candidates": self.config.aggregator_candidates,
                    "validation_tail_months": self.config.validation_tail_months,
                    "overfit_ratio_tol": self.config.overfit_ratio_tol,
                    "models": self.config.models,
                    "np_fallback_ci_pct": self.config.np_fallback_ci_pct,
                    "ci_lower_q": self.config.ci_lower_q,
                    "ci_upper_q": self.config.ci_upper_q,
                    "residual_ci_error_mode": self.config.residual_ci_error_mode,
                    "residual_ci_similar_month_pool": self.config.residual_ci_similar_month_pool,
                    "ridge_non_negative": self.config.ridge_non_negative,
                    "write_full_year_output": self.config.write_full_year_output,
                    "write_model_actuals_in_full_year": self.config.write_model_actuals_in_full_year,
                    # Document current CLI option for future compatibility/audit
                    "full_year_model_fill_mode": getattr(
                        self.config, "full_year_model_fill_mode", None
                    ),
                },
                dataset_fingerprint=store.dataset_fingerprint_from_tidy(
                    state.full_df_all
                ),
                training_years=state.history_years,
                model_names=self.operator.models.model_names,
                git_commit=os.getenv("GIT_COMMIT", None),
            )

            # --------- Interpretability breadcrumbs and diagnostics ---------
            # Stacker imputation diagnostics (if produced)
            imputation_stats = getattr(
                self.operator.functional, "_last_imputation_stats", None
            )
            if imputation_stats and isinstance(imputation_stats, dict):
                meta["imputation_stats"] = {
                    k: float(v) for k, v in imputation_stats.items()
                }

            # Functional coefficients and normalized weights (Ridge exposes normalized_weights)
            coefficients = None
            normalized_weights = None
            try:
                coefficients = self.operator.functional.coefficients()
            except Exception:
                coefficients = None
            try:
                if hasattr(self.operator.functional, "normalized_weights"):
                    normalized_weights = self.operator.functional.normalized_weights("abs")  # type: ignore[attr-defined]
            except Exception:
                normalized_weights = None

            if coefficients:
                meta.setdefault("functional_interpretability", {})
                meta["functional_interpretability"]["coefficients"] = coefficients
            if normalized_weights:
                meta.setdefault("functional_interpretability", {})
                meta["functional_interpretability"][
                    "normalized_weights_abs"
                ] = normalized_weights

            # Compact champion summary (tail_smape + penalized_score)
            if self.operator.champion_spec:
                champ_name = self.operator.champion_spec.get("name")
                champ_params = self.operator.champion_spec.get("params")
                tail_smape = None
                penalized = None
                if self.operator.leaderboard:
                    for row in self.operator.leaderboard:
                        if row.get("name") == champ_name:
                            tail_smape = row.get("tail_smape")
                            penalized = row.get("penalized_score")
                            break
                meta["selection_summary"] = {
                    "champion": champ_name,
                    "params": champ_params,
                    "tail_smape": tail_smape,
                    "penalized_score": penalized,
                }

            # Build predictions table for store
            preds_for_store = result.df_fc.copy()
            preds_for_store["Low"] = result.df_lo["Ensemble"]
            preds_for_store["High"] = result.df_hi["Ensemble"]
            preds_for_store = (
                preds_for_store.reset_index()
                .rename(columns={"ds": "ds"})
                .set_index("ds")
            )

            # State object persisted (pickle – trusted environment only)
            state_obj: Dict[str, object] = {
                "functional_name": self.operator.functional.get_name(),
                "residuals_all": self.operator.residuals_all,
                "residuals_by_month": self.operator.residuals_by_month,
                "functional_state": getattr(
                    self.operator.functional, "get_state", lambda: None
                )(),
                "champion_spec": self.operator.champion_spec,
                "leaderboard": self.operator.leaderboard,
                # Track CI residual mode to guard cross-mode merges later
                "ci_error_mode": self.config.residual_ci_error_mode,
            }
            # Add diagnostics and interpretability to state
            if imputation_stats and isinstance(imputation_stats, dict):
                state_obj["imputation_stats"] = {
                    k: float(v) for k, v in imputation_stats.items()
                }
            if coefficients:
                state_obj["functional_coefficients"] = coefficients
            if normalized_weights:
                state_obj["functional_normalized_weights_abs"] = normalized_weights

            store.save_run(
                series_id=state.series_id,
                year=state.forecast_year,
                run_id=run_id,
                meta=meta,
                predictions=preds_for_store,
                state_obj=state_obj,
                oof_summary=self.operator.oof_summary,
            )

            # Retro evaluation for previous run (if present)
            retro = self.evaluator.retro_evaluate_previous(store, state, run_id)
            if retro:
                run_logger.info(
                    "Retro metrics for previous run %s: months=%d, MAPE=%.4f, SMAPE=%.4f, RMSE=%.4f",
                    retro["run_id_evaluated"],
                    retro["months_evaluated"],
                    retro["mape"],
                    retro["smape"],
                    retro["rmse"],
                )

        # Summary line for logs
        annual, annual_l, annual_h = result.annual_summary()
        agg_name = self.operator.functional.get_name()
        run_logger.info(
            "[%s %d] %s | Annual: $%.2f (CI: $%.2f – $%.2f) | Run: %s",
            state.series_id,
            state.forecast_year,
            agg_name,
            annual,
            annual_l,
            annual_h,
            run_id,
        )

        return result
