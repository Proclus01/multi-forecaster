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
- CLI docs now explicitly call out:
  * Early‑FY “missing months” fallback (no backcast): when early months in the forecast
    year are missing but later months exist, those early months are filled via
    month‑of‑year fallback rather than backcast modeling. The pipeline logs an INFO
    line when this occurs.
  * CI semantics guidance: “additive” uses absolute residuals; “multiplicative” uses
    relative shocks that scale with the level and collapse to 0 when the point forecast
    is 0 (bands at 0,0).

Enhancements (Priority 2)
-------------------------
- --ci-mode {additive,multiplicative} to control how CI residuals are interpreted.
- --full-year-model-fills {actual,blank,model} to choose how per-model columns are filled
  for months with actuals in the full-year sheet/content. Current pipeline supports
  'actual' and 'blank'. The 'model' option is accepted for future compatibility and
  currently behaves like 'blank'; the CLI prints a one-time note when used.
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

    Notes for users
    ---------------
    - Early‑FY “missing months” fallback (no backcast):
      If the forecast year has some early months missing but later months present,
      those early months are filled via month‑of‑year fallback rather than backcast.
      The pipeline emits an INFO log noting the affected months.
    - CI mode guidance:
      * additive — uses absolute residuals (y − ŷ); good when residuals are roughly
        homoskedastic in level units.
      * multiplicative — uses relative shocks r = (y − ŷ)/|y| and applies
        y_draw = point × (1 + r). Bands scale with the level and collapse to 0 when
        the point forecast is 0. Prefer for non‑negative business series whose error
        scales with level.
    """
    csvp = subparsers.add_parser(
        "csv",
        help="Forecast from a CSV file with columns ds,y.",
        description=(
            "Forecast a single monthly series from a CSV. "
            "Behavioral notes: early‑FY missing months (before the last observed month) "
            "are filled via month‑of‑year fallback (no backcast). "
            "For confidence intervals, choose --ci-mode additive or multiplicative. "
            "Multiplicative scales bands with the level and collapses to 0 when the point is 0."
        ),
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
        help=(
            "Write 12 months (actuals where known + forecasts for missing) to CSV/plot/Excel. "
            "Note: early‑FY missing months are filled via month‑of‑year fallback (no backcast)."
        ),
    )
    csvp.add_argument(
        "--ci-mode",
        choices=["additive", "multiplicative"],
        default=None,
        help=(
            "Confidence interval residual mode for bootstrap CI. "
            "additive = y_draw = point + residual (absolute errors). "
            "multiplicative = y_draw = point × (1 + r), where r = (y − ŷ)/|y|; "
            "bands scale with the level and collapse to 0 when point=0 (recommended for non‑negative series)."
        ),
    )
    csvp.add_argument(
        "--full-year-model-fills",
        choices=["actual", "blank", "model"],
        default=None,
        help=(
            "How to fill per-model columns in full-year output for months with actuals: "
            "'actual' (fill with actuals), 'blank' (leave blank), 'model' (accepted for future compatibility; "
            "currently behaves like 'blank' and prints a one-time notice)."
        ),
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
    model_fills_notice_printed = False
    if args.full_year_model_fills:
        # Map CLI to config. Current pipeline supports 'actual' and 'blank'.
        if args.full_year_model_fills == "actual":
            cfg.write_model_actuals_in_full_year = True
        elif args.full_year_model_fills in ("blank", "model"):
            cfg.write_model_actuals_in_full_year = False
            # Print a one-time note when 'model' is specified (forward compatibility).
            if args.full_year_model_fills == "model" and not model_fills_notice_printed:
                print(
                    "[Notice] --full-year-model-fills=model is accepted for forward compatibility; "
                    "in this version it is treated as 'blank' (per-model columns for months with actuals are left blank)."
                )
                model_fills_notice_printed = True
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

    # Reminder of early-FY fallback behavior (printed only if helpful)
    try:
        # If some forecast-year months precede the last observed month, we already logged in the pipeline.
        # Here we can add a brief reminder for CLI-only users.
        last = pd.to_datetime(state.last_observed_date).normalize()
        last_month_start = pd.to_datetime(f"{last.year}-{int(last.month):02d}-01")
        missing = [
            int(m) for m, v in state.seasonal_pivot_all[fy].items() if pd.isna(v)
        ]
        needed_dates = pd.DatetimeIndex(
            [pd.to_datetime(f"{fy}-{m:02d}-01") for m in missing], name="ds"
        ).sort_values()
        if any(d < last_month_start for d in needed_dates):
            print(
                "[Info] Early‑FY missing months were filled via month‑of‑year fallback (no backcast). "
                "See pipeline logs for details."
            )
    except Exception:
        pass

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
        description=(
            "Ensemble forecasting with optional extensions and business adapters. "
            "Early‑FY missing months are filled via month‑of‑year fallback (no backcast). "
            "For CIs, choose additive vs multiplicative based on residual behavior."
        ),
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
