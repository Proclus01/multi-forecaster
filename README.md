# README

> Open-source, modular forecasting core centered on the nonlinear tensor mapping **B' = F(B)** — from a canonical time-series state to an ensemble forecast with confidence intervals, storage, and evaluation.

---

## Contents

* [Features](#features)
* [Requirements](#requirements)
* [Install](#install)
* [Repo layout](#repo-layout)
* [Data placement (three options)](#data-placement-three-options)
* [Quickstart (programmatic)](#quickstart-programmatic)
* [Batch example (multiple locations)](#batch-example-multiple-locations)
* [Configuration](#configuration)
* [Models included](#models-included)
* [Ensembling & Champion–Challenger](#ensembling--championchallenger)
* [Confidence intervals](#confidence-intervals)
* [Outputs & artifacts](#outputs--artifacts)
* [Evaluation & retro metrics](#evaluation--retro-metrics)
* [Troubleshooting](#troubleshooting)
* [Extending the system](#extending-the-system)
* [FAQ](#faq)

---

## Features

* **Canonical core**: `SeriesState` and `ForecastResult` types unify the pipeline.
* **Adapters**: convert business-specific data → canonical shapes (e.g., `LocationDataAdapter`).
* **Model zoo**: Seasonal Naive, Monte Carlo (seasonal draws), ARIMA (SARIMAX), Holt-Winters, Prophet\*, NeuralProphet\*.
* **Robust ensembling**: mean, inverse-error weights, ridge stacking, random trees stacking, online inverse-error.
* **Champion–Challenger**: automatic aggregator selection with overfit guard and complexity penalty.
* **CIs**: residual bootstrap (month-conditioned) or model-native bands with safe fallbacks.
* **Artifacts**: per-run CSVs/plots and optional workbook export; metrics and retro-evaluation.

\* Prophet and NeuralProphet are optional; if not installed, the pipeline degrades gracefully with warnings.

---

## Requirements

* **Python**: 3.9–3.12 recommended
* **System deps**:

  * `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `openpyxl`, `statsmodels`, `joblib`
  * Optional: `prophet` (or `prophet[torch]` on some platforms), `neuralprophet`, `torch`
* Platform notes:

  * macOS & Windows are supported. For Prophet/NeuralProphet, consult their install docs for compiler/stan/torch requirements.

---

## Install

```bash
# from repo root
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -U pip wheel

# core deps
pip install -r requirements.txt    # if provided
# or install directly:
pip install pandas numpy scikit-learn matplotlib openpyxl statsmodels joblib

# optional models (safe to skip)
pip install prophet
pip install neuralprophet torch --index-url https://download.pytorch.org/whl/cpu  # example CPU build
```

> If Prophet/NeuralProphet fail to install, you can still run — those models will be skipped with warnings.

---

## Repo layout

```
app/
  __init__.py
  adapters/
    location_adapter.py
  core/
    aggregation.py
    ci.py
    metrics.py
    online_weights.py
  evaluation/
    evaluator.py
  io/
    exporters.py
  models/
    __init__.py
    base.py
    controller.py
    discovery.py
    registry.py
    src/
      __init__.py
      arima.py
      holt_winters.py
      monte_carlo.py
      neuralprophet_model.py
      prophet_model.py
      seasonal_naive.py
  selection/
    aggregator_select.py
  pipeline.py
data.py               # Example dataset (Option C)
```

---

## Data placement (three options)

You can keep business data **outside** the core or co-locate it. The adapter expects a top-level variable named `location_data` with this shape:

```python
LocationData = Dict[str, Dict[str, Dict[int, Dict[int, float]]]]
# location -> {"Actual": {year: {month: value}}, "Budget": {year: {month: value}}}
```

**Option A (recommended)**: external module (clean separation)

```
your-repo/
  client_pkg/
    __init__.py
    my_data.py          # defines `location_data = {...}`
  app/
```

Load by importing `client_pkg.my_data`.

**Option B**: extension path (co-located but outside core)

```
your-repo/
  extensions/
    datasets/
      __init__.py
      location_data.py  # defines `location_data = {...}`
  app/
```

Import `extensions.datasets.location_data`.

**Option C (legacy / quickstart)**: `app/data.py`

Use the included `data.py` at the repo root or move it to `app/data.py` and import `app.data`.

> No matter which option you choose, ensure the parent folder is importable (has `__init__.py` or is on `PYTHONPATH`).

---

## Quickstart (programmatic)

Below is a minimal end-to-end script you can run from the repo root. It uses the **included** `data.py` (Option C). If your data lives elsewhere, change the import.

```python
# examples/run_one.py
"""
Minimal example: forecast a single location for a given year.
"""

from dataclasses import dataclass
import pandas as pd

from app.adapters.location_adapter import LocationDataAdapter, LocationDataAdapterConfig
from app.pipeline import ForecastPipeline, ForecastConfig
from app.domain import SeriesState
from data import location_data  # <- Option C; replace with your module path

def build_state(location: str, forecast_year: int) -> SeriesState:
    adapter = LocationDataAdapter(LocationDataAdapterConfig(
        forecast_year=forecast_year,
        treat_zero_as_missing_in_forecast_year=True,
    ))
    return adapter.adapt(location_data, location)

def main():
    location = "test_location_name"
    year = 2025

    # Configure the pipeline
    cfg = ForecastConfig(
        forecast_year=year,
        models=[
            "SeasonalNaive",
            "MonteCarlo",
            "ARIMA",
            # "Prophet",           # optional if installed
            # "NeuralProphet",     # optional if installed
            "HoltWinters",
        ],
        aggregator_mode="AUTO_CC",  # try Champion–Challenger
        validation_tail_months=4,
        show_progress=True,
        write_excel_results=True,   # write an Excel workbook per year
    )
    pipe = ForecastPipeline(cfg)

    # Build canonical state and run
    state = build_state(location, year)
    result = pipe.run(state, save_dir="forecasts")

    # Display consolidated annual numbers
    annual, lo, hi = result.annual_summary()
    print(f"{location} {year} — Annual forecast: ${annual:,.2f} (CI: ${lo:,.2f} – ${hi:,.2f})")

if __name__ == "__main__":
    main()
```

Run it:

```bash
python -m examples.run_one
```

---

## Batch example (multiple locations)

```python
# examples/run_batch.py
from typing import Iterable
from app.adapters.location_adapter import LocationDataAdapter, LocationDataAdapterConfig
from app.pipeline import ForecastPipeline, ForecastConfig
from data import location_data

def forecast_locations(locations: Iterable[str], year: int = 2025):
    pipe = ForecastPipeline(ForecastConfig(
        forecast_year=year,
        models=["SeasonalNaive","MonteCarlo","ARIMA","HoltWinters"],
        aggregator_mode="AUTO_CC",
        show_progress=True,
    ))
    adapter = LocationDataAdapter(LocationDataAdapterConfig(forecast_year=year))
    for loc in locations:
        state = adapter.adapt(location_data, loc)
        res = pipe.run(state, save_dir="forecasts")
        annual, lo, hi = res.annual_summary()
        print(f"[{loc}] {year}: ${annual:,.0f} (CI: ${lo:,.0f} – ${hi:,.0f})")

if __name__ == "__main__":
    forecast_locations(location_data.keys(), year=2025)
```

---

## Configuration

`ForecastConfig` controls runtime, models, ensembling, validation, and outputs.

```python
from app.pipeline import ForecastConfig

cfg = ForecastConfig(
    forecast_year=2025,
    random_state=42,
    models=[ "SeasonalNaive", "MonteCarlo", "ARIMA", "Prophet", "NeuralProphet", "HoltWinters" ],

    weighting_metric="SMAPE",        # or "MAPE", "COMPOSITE"
    weighting_eps=1e-9,

    aggregator_mode="AUTO_CC",       # or "FIXED"
    aggregator="BLEND",              # used when FIXED
    blend_ratio=0.5,                 # for BLEND
    ridge_alphas=[0.1, 1.0, 10.0],   # for RIDGE_STACKING
    rf_n_estimators=200,             # for RANDOM_TREES_STACKING

    aggregator_candidates=[
      {"name": "BLEND", "params": {"alpha": 0.5}},
      {"name": "INVERSE_ERROR", "params": {}},
      {"name": "SIMPLE_MEAN", "params": {}},
      {"name": "RIDGE_STACKING", "params": {"alphas": [0.1, 1.0, 10.0]}},
      {"name": "RANDOM_TREES_STACKING", "params": {"n_estimators": 200}},
      {"name": "ONLINE_INVERSE_ERROR", "params": {"decay": 0.8}},
    ],
    validation_tail_months=4,
    overfit_ratio_tol=0.35,
    overfit_abs_tol=0.05,
    overfit_min_tail_months=3,
    complexity_penalty=0.02,
    top_k_challengers=2,

    prefer_bootstrap_ci=True,        # CI from residual bootstrap when residuals available
    residual_ci_conditioning=True,   # month-of-year residual pools
    mc_simulations=5000,             # bootstrap & MC simulations

    # ARIMA/HW grids (adaptive downshift for small samples)
    arima_p=range(0,3),
    arima_d=range(0,3),
    arima_q=range(0,3),
    hw_trend_options=["add","mul",None],
    hw_seasonal_options=["add","mul",None],

    np_quantiles=[0.05,0.5,0.95,0.99],  # NeuralProphet; falls back to ±np_fallback_ci_pct when missing
    np_fallback_ci_pct=0.20,

    parallel_jobs=1,                  # joblib parallelization for model selection where supported
    show_progress=True,
    progress_width=40,

    write_excel_results=True,
)
```

---

## Models included

All models adhere to `ForecastModel` (fit/predict on monthly `ds` index):

* **SeasonalNaive** — y\_{t+h} = y\_{t+h-12}, with safe month mean fallback.
* **MonteCarlo** — Gaussian draws per month-of-year using historical μ/σ, quantile CIs.
* **ARIMA** — SARIMAX with simple AIC grid search; adaptive grid for short histories; cached by train years.
* **HoltWinters** — AIC across (trend, seasonal) combos; cached by train years; normal-approx CIs.
* **Prophet** *(optional)* — Prophet yearly seasonality; native CIs.
* **NeuralProphet** *(optional)* — sandboxed LR-finder; quantiles if available; otherwise ±p% CI fallback; caching to avoid repeated refits.

> Discovery is automatic: `app.models.__init__` walks `app.models.src` and registers any class decorated with `@register_model()`.

---

## Ensembling & Champion–Challenger

Aggregation functionals are in `app/core/aggregation.py`:

* `SimpleMeanFunctional`
* `InverseErrorWeightsFunctional` (uses per-model OOF error)
* `BlendFunctional` (convex blend of two functionals; default: inverse-error + mean)
* `RidgeStackingFunctional` (linear stacking via RidgeCV)
* `RandomTreesStackingFunctional` (nonlinear stacking via RandomForest)
* `OnlineInverseErrorWeightsFunctional` (streaming re-weighting as new actuals arrive)

**Modes**

* `FIXED`: use `cfg.aggregator`
* `AUTO_CC`: run **Champion–Challenger** selection (`selection/aggregator_select.py`)

  * Scores OOF SMAPE and **tail SMAPE** over last *L* known months
  * Applies **overfit guard** (ratio/absolute gap) and **complexity penalty**
  * Picks a **champion**; logs a leaderboard; fits the champion functional

---

## Confidence intervals

1. **Residual bootstrap** (preferred when residuals exist)

   * Bootstraps ensemble residuals; optionally **month-conditioned** pools
   * Controlled by `prefer_bootstrap_ci` and `residual_ci_conditioning`
2. **Model bands aggregation**

   * If insufficient residuals, aggregates per-model lower/upper bands using the same functional
   * Models that lack bands fall back to a **symmetric ±p%** around their point forecasts (configurable)

---

## Outputs & artifacts

When you call `ForecastPipeline.run(state, save_dir="forecasts")` the pipeline writes:

```
forecasts/
  <series_id>/
    <year>/
      <run_id>/
        forecast.csv         # per-month ensemble + models + CI
        forecast_plot.png    # ensemble band & per-model lines
        meta.json            # config, training years, dataset fingerprint, etc.
        state.pkl            # functional state (weights, residuals), champion spec, leaderboard
        oof_summary.json     # per-model CV metrics
        retro_metrics.json   # (written for the previous run if actuals advanced)
```

If `write_excel_results=True`, an Excel workbook is maintained:

```
forecasts/<year>_results.xlsx
```

* One **worksheet per series** (auto-deduped if names exceed Excel’s 31 character limit)
* Each sheet contains: month, Ensemble, High/Low midpoint columns, Low/High bands, and **per-model** outputs, plus a **plot** and **annual summary**.

---

## Evaluation & retro metrics

* **Current run overlap** (`Evaluator.compute_current_run_metrics`) — if some months in the forecast year already have actuals, computes MAPE/sMAPE/RMSE on the overlap.
* **Retro evaluation** (`Evaluator.retro_evaluate_previous`) — compares the **previous run’s** predictions against **newly available actuals** and writes `retro_metrics.json` into the previous run directory, appending to history.

Both help monitor **convergence** and detect regressions as the year progresses.

---

## Troubleshooting

* **`KeyError: Unknown location: X`**
  The location string you passed isn’t in your `location_data` dict. Check spelling/case.

* **`ValueError: NO_ACTUAL_DATA`**
  The location exists but has no `"Actual"` data. Provide at least one year of actuals.

* **Zeros in current forecast year**
  By default, zeros in `forecast_year` actuals are treated as **missing** (`treat_zero_as_missing_in_forecast_year=True`).
  This avoids contaminating training with “placeholder” zeros.

* **Prophet / NeuralProphet import warnings**
  They’re optional. If install is hard on your platform, keep them disabled; the pipeline will still run.

* **ARIMA noisy warnings or slow fit**
  Reduce the search grid in `ForecastConfig` (`arima_p/d/q`), or accept the adaptive downshift for short histories.

* **Excel image missing**
  If `openpyxl` cannot embed the PNG for any reason, the workbook still writes numeric content.

* **Progress bars in CI logs**
  Set `show_progress=False` in `ForecastConfig` for quieter logs.

---

## Extending the system

### Add a new model

Create `app/models/src/my_model.py`:

```python
from __future__ import annotations
import numpy as np
import pandas as pd
from app.models.base import ForecastModel
from app.models.registry import register_model

@register_model(style=("dashdot","C7"))
class MyCoolModel(ForecastModel):
    """
    Example model. Must implement fit() and predict().
    """

    def fit(self, full_df: pd.DataFrame, seasonal_pivot: pd.DataFrame | None = None):
        self._last_date = pd.to_datetime(full_df["ds"]).max()
        # ... train anything you like ...

    def predict(self, periods: int) -> pd.DataFrame:
        idx = pd.date_range(self._last_date + pd.offsets.MonthBegin(1), periods=periods, freq="MS")
        yhat = np.zeros(len(idx), dtype=float)  # <- replace
        return pd.DataFrame(
            {"forecast": yhat, "ci_lower": yhat, "ci_upper": yhat},
            index=idx,
        ).rename_axis("ds")
```

The discovery mechanism auto-registers it; then add `"MyCoolModel"` to `ForecastConfig.models`.

### Add a custom aggregator

Implement `AggregationFunctional` (see `app/core/aggregation.py`) and plug it into:

* `ForecastConfig.aggregator` (for `FIXED` mode), or
* `aggregator_candidates` (for `AUTO_CC` mode)

### Add another adapter

Mirror `LocationDataAdapter` to convert your source data into `SeriesState`. Keep **all business mapping** and **naming** inside `app/adapters/…` so the core remains open-source friendly.

---

## FAQ

**Q: Do I need budgets?**
A: No. Budgets are optional; the adapter uses actuals to build seasonality, and budgets can be treated as separate model inputs in the future if needed.

**Q: Can I forecast partial years?**
A: Yes. The pipeline forecasts only the **missing months** in `forecast_year` and preserves already-known actuals in outputs.

**Q: How reproducible are results?**
A: Set `random_state` in `ForecastConfig`. Some external libs (Prophet/NP) may still introduce slight nondeterminism.

**Q: How big should my history be?**
A: As a rule of thumb, at least 2–3 full years help seasonality-aware models. The pipeline contains safe fallbacks (month means) to avoid NaNs.

---

## License

MIT. 

This project is designed to keep the **core** open and clean. Place any proprietary data or adapters outside the core if required by your org’s policies.