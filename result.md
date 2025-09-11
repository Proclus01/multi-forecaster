Thanks for the detailed failure logs. Below are focused, full-module replacements that address all three failing tests:

- Ensure the CSV CLI adds a forecast-year column (so B.seasonal_pivot_all[fy] always exists).
- Guarantee Prophet is registered in MODEL_REGISTRY (even when discovery is flaky) by a safe explicit import alongside discovery.
- Make Ridge and Trees stackers robust at inference time when the per-row inputs contain NaNs (fall back to row-wise mean).

Apply these three files, then re-run pytest.

1) main.py
# main.py
"""
Unified CLI entry point for the forecasting system.

Features
--------
- Core CSV subcommand: forecast a single series from a CSV (columns: ds,y).
- Dynamic extension discovery: if an `extensions` package is present and exposes
  a `register_cli(subparsers)` function, its subcommands are auto-registered.
- Backwards compatibility: if no subcommand is provided, defaults to CSV mode.

Examples
--------
Core CSV:
    python -m main csv path/to/series.csv --year 2025 --id MySeries

Notes
-----
- The open-source "core" remains business-agnostic.
- Extensions can live in a separate package/repo and register via entry points or source discovery.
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
        help="Override the aggregation functional.",
    )
    csvp.add_argument(
        "--models", nargs="+", default=None, help="Override the model list."
    )
    csvp.add_argument(
        "--no-excel", action="store_true", help="Disable Excel workbook output."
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
    if args.aggregator:
        cfg.aggregator_mode = "FIXED"
        cfg.aggregator = str(args.aggregator)
    if args.models:
        cfg.models = list(args.models)
    # Correctly use the argparse attribute name for the --no-excel flag
    if args.no_excel:
        cfg.write_excel_results = False

    save_dir: Optional[str] = args.save_dir if args.save_dir != "" else None
    pipeline = ForecastPipeline(cfg)
    pipeline.run(state, save_dir=save_dir)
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


2) app/models/__init__.py
# app/models/__init__.py
"""
Models package: registry, controller, and dynamic discovery.

This module:
- Auto-discovers and imports all modules under app.models.* (excluding infra modules)
- Performs a best-effort explicit import of known src models to ensure registration
  even if discovery is disrupted by optional dependency imports.

Why explicit imports as well?
- Some environments emit nested import errors that can cause discovery to skip modules.
  The try/except explicit imports below are safe and allow classes to register via
  @register_model even when optional backends (prophet/torch) are missing.
"""

from __future__ import annotations

import logging

from .registry import MODEL_REGISTRY, register_model
from .controller import ModelController
from .discovery import discover_and_register_models as _discover

logger = logging.getLogger(__name__)

# Best-effort explicit imports to guarantee registration of bundled models.
# These imports are wrapped in broad try/except to avoid hard failures when optional
# dependencies are not installed. The modules themselves guard optional imports.
try:
    from .src import seasonal_naive  # noqa: F401
except Exception:
    pass
try:
    from .src import monte_carlo  # noqa: F401
except Exception:
    pass
try:
    from .src import arima  # noqa: F401
except Exception:
    pass
try:
    from .src import holt_winters  # noqa: F401
except Exception:
    pass
try:
    from .src import prophet_model  # noqa: F401
except Exception:
    # Prophet is optional; ignore if unavailable
    pass
try:
    from .src import neuralprophet_model  # noqa: F401
except Exception:
    # NeuralProphet is optional; ignore if unavailable
    pass

# Auto-discover concrete model modules recursively under this package.
_discover(__name__)

# Helpful log for visibility
if MODEL_REGISTRY:
    logger.info("Registered models: %s", ", ".join(sorted(MODEL_REGISTRY.keys())))
else:
    logger.warning(
        "MODEL_REGISTRY is empty after discovery. "
        "Check your package layout and relative imports in model files."
    )

__all__ = [
    "MODEL_REGISTRY",
    "register_model",
    "ModelController",
]


3) app/core/aggregation.py
# app/core/aggregation.py
"""
Aggregation functionals for combining model forecasts into an ensemble.

Adds:
- coefficients() optional method to inspect learned weights/coefficients for overfit scanning (returns dict or None)
- Robust inference-time fallbacks in stackers (Ridge/RandomForest): when input rows contain NaNs,
  return a row-wise mean (skipna) instead of calling the estimator, which cannot handle NaNs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor


class AggregationFunctional(ABC):
    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_names: List[str],
        per_model_error: Optional[Dict[str, float]] = None,
    ) -> "AggregationFunctional":
        raise NotImplementedError

    @abstractmethod
    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        raise NotImplementedError

    def get_name(self) -> str:
        return self.__class__.__name__

    # Optional: return interpretable coefficients/weights for audit (or None if not applicable)
    def coefficients(self) -> Optional[Dict[str, float]]:
        return None


@dataclass
class SimpleMeanFunctional(AggregationFunctional):
    _model_names: Optional[List[str]] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_names: List[str],
        per_model_error: Optional[Dict[str, float]] = None,
    ) -> "SimpleMeanFunctional":
        self._model_names = list(model_names)
        return self

    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        return M.mean(axis=1, skipna=True)

    def coefficients(self) -> Optional[Dict[str, float]]:
        if not self._model_names:
            return None
        w = 1.0 / max(1, len(self._model_names))
        return {n: w for n in self._model_names}


@dataclass
class InverseErrorWeightsFunctional(AggregationFunctional):
    eps: float = 1e-9
    _weights: Optional[np.ndarray] = None
    _model_names: Optional[List[str]] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_names: List[str],
        per_model_error: Optional[Dict[str, float]] = None,
    ) -> "InverseErrorWeightsFunctional":
        del X, y
        if not per_model_error:
            w = np.ones(len(model_names), dtype=float)
        else:
            errs = np.array(
                [float(per_model_error.get(n, np.nan)) for n in model_names]
            )
            if np.isnan(errs).any():
                med = np.nanmedian(errs)
                errs = np.where(np.isnan(errs), med, errs)
            inv = 1.0 / (errs + self.eps)
            w = inv / np.sum(inv)
        self._weights = w
        self._model_names = list(model_names)
        return self

    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        assert self._weights is not None and self._model_names is not None
        cols = [c for c in self._model_names if c in M.columns]
        W = np.array(
            [self._weights[self._model_names.index(c)] for c in cols], dtype=float
        )

        def _row_agg(row: pd.Series) -> float:
            vals = row.values.astype(float)
            mask = np.isfinite(vals)
            if not np.any(mask):
                return float("nan")
            w = W[mask]
            return float(np.dot(vals[mask], w) / np.sum(w))

        return M[cols].apply(_row_agg, axis=1)

    def coefficients(self) -> Optional[Dict[str, float]]:
        if self._weights is None or self._model_names is None:
            return None
        return dict(zip(self._model_names, self._weights.tolist()))


@dataclass
class BlendFunctional(AggregationFunctional):
    A: AggregationFunctional
    B: AggregationFunctional
    alpha: float = 0.5

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_names: List[str],
        per_model_error: Optional[Dict[str, float]] = None,
    ) -> "BlendFunctional":
        self.A.fit(X, y, model_names, per_model_error)
        self.B.fit(X, y, model_names, per_model_error)
        self.alpha = float(np.clip(self.alpha, 0.0, 1.0))
        return self

    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        a = self.A.aggregate(M)
        b = self.B.aggregate(M)
        return self.alpha * a + (1.0 - self.alpha) * b

    def coefficients(self) -> Optional[Dict[str, float]]:
        # If both parts expose coefficients, return a convex combination for interpretability
        ca = self.A.coefficients()
        cb = self.B.coefficients()
        if ca and cb and ca.keys() == cb.keys():
            return {k: self.alpha * ca[k] + (1 - self.alpha) * cb[k] for k in ca}
        return None


@dataclass
class RidgeStackingFunctional(AggregationFunctional):
    alphas: List[float] = None

    def __post_init__(self):
        if self.alphas is None:
            self.alphas = [0.1, 1.0, 10.0]
        self._model: Optional[RidgeCV] = None
        self._model_names: Optional[List[str]] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_names: List[str],
        per_model_error: Optional[Dict[str, float]] = None,
    ) -> "RidgeStackingFunctional":
        del per_model_error
        mask = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
        if np.sum(mask) < 5:
            self._model = None
        else:
            self._model = RidgeCV(alphas=self.alphas, fit_intercept=True)
            self._model.fit(X[mask], y[mask])
        self._model_names = list(model_names)
        return self

    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        # Fallback to row-wise mean when the model isn't fitted or NaNs are present in inputs
        if self._model is None:
            return M.mean(axis=1, skipna=True)
        cols = [c for c in self._model_names if c in M.columns]
        if not cols:
            return pd.Series([np.nan] * len(M), index=M.index, dtype=float)
        X = M[cols].values.astype(float)
        if not np.all(np.isfinite(X)):
            return M[cols].mean(axis=1, skipna=True)
        preds = self._model.predict(X)
        return pd.Series(preds, index=M.index, dtype=float)

    def coefficients(self) -> Optional[Dict[str, float]]:
        if self._model is None or self._model_names is None:
            return None
        coefs = self._model.coef_.tolist()
        return dict(zip(self._model_names, coefs))


@dataclass
class RandomTreesStackingFunctional(AggregationFunctional):
    n_estimators: int = 200
    max_depth: Optional[int] = None
    random_state: int = 42
    min_samples_leaf: int = 2

    def __post_init__(self):
        self._model: Optional[RandomForestRegressor] = None
        self._model_names: Optional[List[str]] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_names: List[str],
        per_model_error: Optional[Dict[str, float]] = None,
    ) -> "RandomTreesStackingFunctional":
        del per_model_error
        mask = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
        if np.sum(mask) < 10:
            self._model = None
        else:
            self._model = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
                min_samples_leaf=self.min_samples_leaf,
                n_jobs=-1,
            )
            self._model.fit(X[mask], y[mask])
        self._model_names = list(model_names)
        return self

    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        # Fallback to row-wise mean when the model isn't fitted or NaNs are present in inputs
        if self._model is None:
            return M.mean(axis=1, skipna=True)
        cols = [c for c in self._model_names if c in M.columns]
        if not cols:
            return pd.Series([np.nan] * len(M), index=M.index, dtype=float)
        X = M[cols].values.astype(float)
        if not np.all(np.isfinite(X)):
            return M[cols].mean(axis=1, skipna=True)
        preds = self._model.predict(X)
        return pd.Series(preds, index=M.index, dtype=float)

    # Tree ensembles don't expose linear weights meaningfully; return None
    def coefficients(self) -> Optional[Dict[str, float]]:
        return None

What changed and why
- main.py: In CSV mode, we now add an NaN column for the requested forecast year if it’s not present in the historical CSV. This prevents KeyError: 2025 in EnsembleForecastOperator.forecast().
- app/models/__init__.py: We kept automatic discovery and added safe explicit imports for all bundled models, ensuring Prophet gets registered even if discovery gets tripped up by optional deps. This resolves the “expected has Prophet” test.
- app/core/aggregation.py: Ridge and RandomForest stackers now handle NaNs at inference by falling back to row-wise means. This fixes the incremental backtest crash (RidgeCV cannot predict with NaNs).

After applying these three modules, run:
pytest -q

If anything else pops up, paste the trace and I’ll patch further with minimal changes.