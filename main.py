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
