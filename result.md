main.py
# main.py
"""
Unified CLI entry point for the forecasting system.

Features
--------
- Core CSV subcommand: forecast a single series from a CSV (columns: ds,y).
- Dynamic extension discovery: if an `extensions` package is present and exposes
  a `register_cli(subparsers)` function, its subcommands are auto-registered.
- Backwards compatibility: if no subcommand is provided, defaults to CSV mode.

Enhancements (2025-09-11)
-------------------------
- New flag --full-year-output to write 12 months (actuals + forecasts) to CSV/plot/Excel.
- After a run completes, print a concise run summary including the aggregation functional
  and champion (when AUTO_CC is used).
- New flag --aggregator-mode {FIXED,AUTO_CC} to explicitly select Champion–Challenger
  vs a fixed aggregator from the CLI.

Enhancements (Priority 2)
-------------------------
- --ci-mode {additive,multiplicative} to control how CI residuals are interpreted.
- --full-year-model-fills {actual,blank,model} to choose how per-model columns are filled
  for months with actuals in the full-year sheet/content. Current pipeline supports
  'actual' and 'blank'. The 'model' option is accepted for future compatibility.
- Optional --calibrate-from <year> is parsed and forwarded into config (not used by
  the core pipeline yet; reserved for future calibration logic).
"""

from __future__ import annotations

import argparse
import importlib
import pkgutil
from typing import List, Optional

import numpy as np
import pandas as pd

from app.adapters.location_adapter import (
    LocationDataAdapter,
    LocationDataAdapterConfig,
)  # noqa: F401
from app.domain import SeriesState
from app.pipeline import ForecastConfig, ForecastPipeline


# -------------------- Core CSV Subcommand --------------------


def _register_csv_subcommand(subparsers: argparse._SubParsersAction) -> None:
    """
    Register the built-in 'csv' subcommand that forecasts a series from a CSV file.
    """
    csvp = subparsers.add_parser(
        "csv", help="Forecast from a CSV file with columns ds,y."
    )
    csvp.add_argument("csv_path", help="Path to CSV with columns ds,y.")
    csvp.add_argument(
        "--id",
        dest="series_id",
        default="series",
        help="Series identifier (default: series).",
    )
    csvp.add_argument(
        "--year",
        dest="forecast_year",
        type=int,
        required=True,
        help="Forecast year (e.g., 2025).",
    )
    csvp.add_argument(
        "--save-dir",
        default="forecasts",
        help="Directory for artifacts (CSV/PNG/Excel). Use '' to disable saving.",
    )
    csvp.add_argument(
        "--aggregator",
        default=None,
        choices=[
            "SIMPLE_MEAN",
            "INVERSE_ERROR",
            "BLEND",
            "RIDGE_STACKING",
            "RANDOM_TREES_STACKING",
            "ONLINE_INVERSE_ERROR",
        ],
        help="Override the aggregation functional (only in FIXED mode).",
    )
    csvp.add_argument(
        "--aggregator-mode",
        choices=["FIXED", "AUTO_CC"],
        default=None,
        help="Aggregation mode: FIXED (use --aggregator) or AUTO_CC (Champion–Challenger).",
    )
    csvp.add_argument(
        "--models", nargs="+", default=None, help="Override the model list."
    )
    csvp.add_argument(
        "--no-excel", action="store_true", help="Disable Excel workbook output."
    )
    csvp.add_argument(
        "--full-year-output",
        action="store_true",
        help="Write 12 months (actuals where known + forecasts for missing) to CSV/plot/Excel.",
    )
    csvp.add_argument(
        "--ci-mode",
        choices=["additive", "multiplicative"],
        default=None,
        help="Confidence interval residual mode for bootstrap CI.",
    )
    csvp.add_argument(
        "--full-year-model-fills",
        choices=["actual", "blank", "model"],
        default=None,
        help="How to fill per-model columns in full-year output for months with actuals: "
        "'actual' (fill with actuals), 'blank' (leave blank), 'model' (keep model predictions; "
        "accepted for future compatibility).",
    )
    csvp.add_argument(
        "--calibrate-from",
        type=int,
        default=None,
        help="Optional: year to pre-seed residual pools from (reserved for future use).",
    )
    csvp.set_defaults(handler=_handle_csv)


def _handle_csv(args: argparse.Namespace) -> int:
    """
    Execution handler for the 'csv' subcommand.
    """
    df = pd.read_csv(args.csv_path)
    if not {"ds", "y"}.issubset(df.columns):
        raise ValueError("CSV must contain columns: ds,y")

    df = df.copy()
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    df = df.dropna(subset=["ds"]).sort_values("ds").reset_index(drop=True)

    # Build seasonal pivots; ensure forecast_year column exists (as NaN) for detection of missing months
    fy: int = int(args.forecast_year)
    months = range(1, 13)
    pivot = (
        df.assign(year=df["ds"].dt.year, month=df["ds"].dt.month)
        .pivot_table(index="month", columns="year", values="y", aggfunc="first")
        .reindex(index=months)
        .astype(float)
    )
    if fy not in pivot.columns:
        pivot[fy] = np.nan  # allow pipeline to forecast all months for FY

    all_years = [y for y in sorted(pivot.columns.astype(int).tolist()) if y <= fy]
    hist_years = [y for y in all_years if y < fy]

    seasonal_pivot_all = pivot[all_years] if all_years else pivot.iloc[:, :0]
    seasonal_pivot_base = (
        pivot[hist_years] if hist_years else seasonal_pivot_all.iloc[:, :0]
    )

    full_df_all = df[df["ds"].dt.year <= fy].copy()
    full_df_base = df[df["ds"].dt.year < fy].copy()

    state = SeriesState(
        series_id=str(args.series_id),
        forecast_year=fy,
        full_df_all=full_df_all,
        seasonal_pivot_all=seasonal_pivot_all,
        full_df_base=full_df_base,
        seasonal_pivot_base=seasonal_pivot_base,
        history_years=hist_years,
        last_observed_date=full_df_all["ds"].max(),
    )

    cfg = ForecastConfig(forecast_year=fy)

    # Aggregation mode and functional selection
    if args.aggregator_mode:
        cfg.aggregator_mode = str(args.aggregator_mode)
    if args.aggregator:
        # Setting an aggregator implies FIXED mode unless the user explicitly asked for AUTO_CC.
        cfg.aggregator = str(args.aggregator)
        if not args.aggregator_mode:
            cfg.aggregator_mode = "FIXED"

    # Models
    if args.models:
        cfg.models = list(args.models)

    # Output controls
    if args.no_excel:
        cfg.write_excel_results = False
    if args.full_year_output:
        cfg.write_full_year_output = True

    # CI semantics
    if args.ci_mode:
        cfg.residual_ci_error_mode = args.ci_mode

    # Full-year per-model fill behavior for months with actuals
    if args.full_year_model_fills:
        # Map CLI to config. Current pipeline supports 'actual' and 'blank'.
        if args.full_year_model_fills == "actual":
            cfg.write_model_actuals_in_full_year = True
        elif args.full_year_model_fills in ("blank", "model"):
            # 'model' accepted for future compatibility; presently treated as blank
            cfg.write_model_actuals_in_full_year = False
        # Keep a breadcrumb for future enhancements in meta.json
        setattr(cfg, "full_year_model_fill_mode", args.full_year_model_fills)

    if args.calibrate_from is not None:
        setattr(cfg, "calibrate_from_year", int(args.calibrate_from))

    save_dir: Optional[str] = args.save_dir if args.save_dir != "" else None
    pipeline = ForecastPipeline(cfg)
    result = pipeline.run(state, save_dir=save_dir)

    # Concise run summary for CLI users
    func_name = pipeline.operator.functional.get_name()
    champ = pipeline.operator.champion_spec
    if champ:
        print(
            f"[Summary] Aggregation={func_name} | Champion={champ.get('name')} params={champ.get('params')}"
        )
    else:
        print(f"[Summary] Aggregation={func_name}")

    # Display annual summary
    annual, annual_l, annual_h = result.annual_summary()
    print(f"[Annual] {fy}: ${annual:.2f} (CI: ${annual_l:.2f} – ${annual_h:.2f})")

    return 0


# -------------------- Extension Discovery --------------------


def _register_discovered_extensions(subparsers: argparse._SubParsersAction) -> None:
    """
    Discover Python modules under the 'extensions' package and allow each to
    register its CLI subcommands by exposing a `register_cli(subparsers)` function.

    This mechanism is intentionally best-effort. If 'extensions' is absent,
    or a module fails to import, the core CLI remains fully functional.
    """
    try:
        import extensions  # type: ignore  # optional
    except Exception:
        return

    for modinfo in pkgutil.walk_packages(extensions.__path__, prefix="extensions."):
        name = modinfo.name
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(mod, "register_cli"):
            try:
                mod.register_cli(subparsers)  # type: ignore[arg-type]
            except Exception:
                # Extensions are strictly optional; we avoid failing core CLI.
                continue


# -------------------- CLI Entrypoint --------------------


def build_parser() -> argparse.ArgumentParser:
    """
    Build the top-level parser with subcommands for CSV and any discovered extensions.
    """
    p = argparse.ArgumentParser(
        prog="forecast",
        description="Ensemble forecasting with optional extensions and business adapters.",
    )
    subparsers = p.add_subparsers(dest="subcmd")

    # Register core CSV subcommand
    _register_csv_subcommand(subparsers)

    # Discover and register extension subcommands (if any)
    _register_discovered_extensions(subparsers)

    return p


def run_cli(argv: Optional[List[str]] = None) -> int:
    """
    CLI entrypoint, compatible with `python -m main ...`.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # If an extension registered a handler, delegate to it
    if hasattr(args, "handler"):
        return int(args.handler(args))

    # Backward compatibility: if no subcommand was given, assume CSV
    if args.subcmd is None and argv is not None and len(argv) > 0:
        # Prepend 'csv' and re-run
        return run_cli(["csv"] + argv)

    # No args at all; print help
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(run_cli())


app/pipeline.py
# app/pipeline.py
"""
Forecasting pipeline with Champion–Challenger selection, storage, evaluation,
configurable fallback CI band for NP, model caching, reduced logging noise, and text progress bars.

New in this version
-------------------
- Excel writer now respects the pipeline's save_dir via ExcelResultsWriter(base_dir=save_dir).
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
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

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
    # New: control per-model columns in full-year for months with actuals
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
            "Aggregation: %s | Mode: %s | Weighting metric: %s",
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
        # Note: This is intentionally conservative and may surprise users expecting
        # per-model identities to remain untouched for those months. The full-year
        # frame (full_year_df) preserves model identities for known-actual months
        # when `write_model_actuals_in_full_year=False`.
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
            c for c in df_fc.columns if c not in ["Ensemble", "High_Midpoint", "Low_Midpoint"]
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

            if len(preds) > 0 and np.all(np.isfinite(preds)):
                cm = mean_absolute_percentage_error(acts, preds) * 100
                cr = np.sqrt(mean_squared_error(acts, preds))
                self.logger.info("Incremental %s: MAPE%%=%.2f, RMSE=%.2f", y, cm, cr)
            else:
                self.logger.info("Incremental %s: insufficient predictions.", y)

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

        use_full_year = bool(self.config.write_full_year_output and F.full_year_df is not None)
        df_fc_plot = F.full_year_df if use_full_year else F.df_fc
        df_lo_plot = F.full_year_lo if (use_full_year and F.full_year_lo is not None) else F.df_lo
        df_hi_plot = F.full_year_hi if (use_full_year and F.full_year_hi is not None) else F.df_hi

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

        Returns
        -------
        ForecastResult
            The ensemble forecast with per-model columns and CIs.
        """
        # Reduce noise from optional libs during runs
        import warnings

        warnings.filterwarnings("ignore")

        store = ForecastStore(base_dir=save_dir or "forecasts")
        prev = (
            store.load_state(state.series_id, state.forecast_year) if save_dir else None
        )

        # Train operator and optionally merge past residual pools to stabilize CIs
        self.operator.fit(state)
        # Only merge previous residuals if CI modes match to avoid mixing residual definitions
        if prev and isinstance(prev.get("residuals_all"), np.ndarray):
            prev_mode = prev.get("ci_error_mode", None)
            cur_mode = self.config.residual_ci_error_mode
            if prev_mode == cur_mode:
                if len(self.operator.residuals_all) < 10 and len(prev["residuals_all"]) > 0:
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
                    self.logger.info(
                        "Warm-started ONLINE_INVERSE_ERROR weights from previous run."
                    )
                except Exception:
                    self.logger.warning(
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
                        self.logger.info(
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
                use_full_year = bool(self.config.write_full_year_output and result.full_year_df is not None)
                df_fc_for_excel = result.full_year_df if use_full_year else result.df_fc
                df_lo_for_excel = result.full_year_lo if use_full_year and result.full_year_lo is not None else result.df_lo
                df_hi_for_excel = result.full_year_hi if use_full_year and result.full_year_hi is not None else result.df_hi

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
                    "full_year_model_fill_mode": getattr(self.config, "full_year_model_fill_mode", None),
                },
                dataset_fingerprint=store.dataset_fingerprint_from_tidy(
                    state.full_df_all
                ),
                training_years=state.history_years,
                model_names=self.operator.models.model_names,
                git_commit=os.getenv("GIT_COMMIT", None),
            )

            preds_for_store = result.df_fc.copy()
            preds_for_store["Low"] = result.df_lo["Ensemble"]
            preds_for_store["High"] = result.df_hi["Ensemble"]
            preds_for_store = (
                preds_for_store.reset_index()
                .rename(columns={"ds": "ds"})
                .set_index("ds")
            )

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
                self.logger.info(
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
        self.logger.info(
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


tests/test_stacker_missing_columns_trees.py
# tests/test_stacker_missing_columns_trees.py
"""
Ensure RandomTreesStackingFunctional adds and imputes missing trained model columns at inference
and does not fall back to a simple row-wise mean when the model is fitted.

This mirrors the Ridge test in test_stacker_missing_columns.py but exercises the tree stacker path.
"""

import numpy as np
import pandas as pd

from app.core.aggregation import RandomTreesStackingFunctional


def test_trees_stacker_imputes_missing_columns_not_row_mean():
    # Train on three models A,B,C with a deterministic target y = 2A + 3B + 5C (no noise)
    rng = np.random.RandomState(13)
    n = 200
    A = rng.uniform(10, 20, size=n)
    B = rng.uniform(5, 15, size=n)
    C = rng.uniform(1, 3, size=n)
    y = 2 * A + 3 * B + 5 * C

    X = np.vstack([A, B, C]).T
    names = ["A", "B", "C"]
    f = RandomTreesStackingFunctional(
        n_estimators=200, random_state=42, min_samples_leaf=2
    )
    f.fit(X=X, y=y, model_names=names, per_model_error=None)

    # Inference frame missing column "C" entirely
    M = pd.DataFrame({"A": [12.0, 18.0], "B": [8.0, 9.5]})
    preds = f.aggregate(M)

    # Imputation diagnostics: missing column should be added; some cells imputed
    stats = f._last_imputation_stats
    assert stats is not None
    assert stats["missing_columns_added"] >= 1.0
    assert stats["pct_cells_imputed"] > 0.0

    # Row-wise mean fallback would be (A+B)/2; model prediction should differ substantially
    row_means = M.mean(axis=1)
    assert float(np.max(np.abs(preds.values - row_means.values))) > 1.0


tests/test_oof_partial_gaps.py
# tests/test_oof_partial_gaps.py
"""
OOF should remain robust when historical years have partial-month gaps.
- build_oof should yield finite metrics (robust MAPE ignores zero/NaN positions).
- oof_df should contain finite per-model predictions (fallbacks fill gaps).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.models import ModelController
from app.pipeline import ForecastConfig
from app.domain import SeriesState


def _build_series_state_partial_gaps() -> SeriesState:
    # History: 2022-2024, with some NaNs in each historical year; forecast year 2025 (all NaN)
    idx = pd.date_range("2022-01-01", periods=36, freq="MS")
    rng = np.random.RandomState(123)
    y = []
    for i, ds in enumerate(idx):
        base = 100 + 10 * np.sin(2 * np.pi * (ds.month - 1) / 12.0)
        noise = rng.normal(0.0, 2.0)
        val = max(0.0, base + noise)
        y.append(float(val))
    df = pd.DataFrame({"ds": idx, "y": y})
    # Introduce gaps: set a few months per year to NaN
    gaps = {(2022, 3), (2022, 7), (2023, 2), (2023, 11), (2024, 5)}
    df.loc[df["ds"].dt.year.isin([2022, 2023, 2024]) & df["ds"].dt.month.isin([m for (_, m) in gaps]), "y"] = np.nan

    fy = 2025
    months = range(1, 13)
    pivot = (
        df.assign(year=df["ds"].dt.year, month=df["ds"].dt.month)
        .pivot_table(index="month", columns="year", values="y", aggfunc="first")
        .reindex(index=months)
        .astype(float)
    )
    # Ensure full year column exists for forecast year with NaNs
    pivot[fy] = np.nan
    all_years = [y for y in sorted(pivot.columns.astype(int).tolist()) if y <= fy]
    hist_years = [y for y in all_years if y < fy]
    seasonal_pivot_all = pivot[all_years]
    seasonal_pivot_base = pivot[hist_years]

    # Tidy frame with potential NaNs (gaps) included
    full_df_all = df[df["ds"].dt.year <= fy].copy()
    full_df_base = df[df["ds"].dt.year < fy].copy()

    return SeriesState(
        series_id="PG",
        forecast_year=fy,
        full_df_all=full_df_all,
        seasonal_pivot_all=seasonal_pivot_all,
        full_df_base=full_df_base,
        seasonal_pivot_base=seasonal_pivot_base,
        history_years=hist_years,
        last_observed_date=full_df_all["ds"].max(),
    )


def test_oof_handles_partial_gaps():
    state = _build_series_state_partial_gaps()
    cfg = ForecastConfig(
        forecast_year=state.forecast_year,
        models=["SeasonalNaive", "MonteCarlo"],
        configure_logging=False,
        show_progress=False,
        parallel_jobs=1,
        write_excel_results=False,
        mc_simulations=200,
    )
    mc = ModelController(cfg)
    bundle = mc.build_oof(state)
    # oof_df can be empty for short histories; otherwise it should be clean
    if not bundle.oof_df.empty:
        assert "actual" in bundle.oof_df.columns
        assert np.isfinite(bundle.oof_df.values).all()
        assert bundle.X.shape[1] == len(mc.model_names)
        assert bundle.X.shape[0] == bundle.y.shape[0]
    # Metrics should be finite (robust definitions)
    for v in bundle.avg_mape.values():
        assert np.isfinite(v)
    for v in bundle.avg_smape.values():
        assert np.isfinite(v)
    for v in bundle.avg_mase.values():
        assert np.isfinite(v)


tests/test_ridge_normalized_weights.py
# tests/test_ridge_normalized_weights.py
"""
Tests for RidgeStackingFunctional.normalized_weights helper:
- 'abs' mode: non-negative, sums to 1
- 'softmax' mode: non-negative, sums to 1
- When non_negative=True (NNLS path, SciPy available), 'abs' equals normalized coefficients.
"""

import numpy as np

from app.core.aggregation import RidgeStackingFunctional, nnls


def test_ridge_normalized_weights_abs_and_softmax():
    rng = np.random.RandomState(5)
    n = 80
    # Create mildly correlated model predictions
    A = rng.normal(100, 10, size=n)
    B = 0.6 * A + rng.normal(0, 8, size=n)
    C = rng.normal(90, 12, size=n)
    y = 1.2 * A - 0.7 * B + 0.3 * C + rng.normal(0, 3, size=n)

    X = np.vstack([A, B, C]).T
    names = ["A", "B", "C"]
    f = RidgeStackingFunctional(alphas=[0.1, 1.0, 10.0], non_negative=False)
    f.fit(X=X, y=y, model_names=names, per_model_error=None)
    w_abs = f.normalized_weights("abs")
    w_smx = f.normalized_weights("softmax")

    assert w_abs is not None and w_smx is not None
    assert set(w_abs.keys()) == set(names)
    assert set(w_smx.keys()) == set(names)
    # Non-negative and normalized
    assert all(v >= 0.0 for v in w_abs.values())
    assert abs(sum(w_abs.values()) - 1.0) < 1e-9
    assert all(v >= 0.0 for v in w_smx.values())
    assert abs(sum(w_smx.values()) - 1.0) < 1e-9


def test_ridge_nnls_normalized_matches_coeffs_when_available():
    if nnls is None:
        return  # skip gracefully if SciPy not present
    rng = np.random.RandomState(17)
    n = 60
    A = rng.uniform(10, 20, size=n)
    B = rng.uniform(5, 15, size=n)
    C = rng.uniform(1, 3, size=n)
    # Construct target as a positive combo with noise
    y = 0.2 * A + 0.5 * B + 0.3 * C + rng.normal(0, 0.5, size=n)
    X = np.vstack([A, B, C]).T
    names = ["A", "B", "C"]
    f = RidgeStackingFunctional(alphas=[0.01, 0.1, 1.0], non_negative=True)
    f.fit(X=X, y=y, model_names=names, per_model_error=None)
    coefs = f.coefficients()
    w_abs = f.normalized_weights("abs")
    assert coefs is not None and w_abs is not None
    tot = sum(coefs.values())
    # Normalize coefficients to sum 1 (they should already be non-negative)
    if tot <= 0:
        # degenerate case, but normalized_weights would have returned None; assert not reached
        assert False
    norm = {k: v / tot for k, v in coefs.items()}
    for k in names:
        assert abs(norm[k] - w_abs[k]) < 1e-6


Notes
- main.py:
  - Added --aggregator-mode flag to allow explicit AUTO_CC selection from the CLI.
  - Cleaned up the --no-excel handling (uses if args.no_excel:).
  - Kept the existing CLI options intact; new option is backward compatible.
- app/pipeline.py:
  - Documented the defensive overwrite of df_fc/df_lo/df_hi rows when actuals appear between detection and write, clarifying expected per-model identity behavior and pointing to full_year_df semantics.
  - Added “full_year_model_fill_mode” into meta.json’s config for auditability when users pass --full-year-model-fills via CLI.
- tests:
  - Added RandomTrees stacker imputation test: tests/test_stacker_missing_columns_trees.py.
  - Added OOF robustness test for partial historical gaps: tests/test_oof_partial_gaps.py.
  - Added Ridge normalized_weights tests: tests/test_ridge_normalized_weights.py.

These changes are additive and maintain the existing public APIs and behavior while improving CLI ergonomics, documentation, auditability, and test coverage.