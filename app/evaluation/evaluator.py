# app/evaluation/evaluator.py
"""
Evaluator: computes metrics for a given run and retroactively evaluates prior runs
once new actuals arrive. Keeps a metrics history to monitor convergence.

Updates
-------
- Added explicit alignment/length checks in compute_current_run_metrics and
  retro_evaluate_previous for clarity (no behavior change).
- Preserves NaN-safe behavior: returns NaNs when no evaluable overlap exists.

Notes (2025-09-11)
------------------
- The Evaluator operates on overlap months only. Full-year roll-ups are handled
  in the pipeline/operator and are not validated here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from ..core.metrics import mape, smape, rmse
from ..storage.store import ForecastStore


@dataclass
class Evaluator:
    def compute_current_run_metrics(self, state, result) -> Dict:
        """
        Evaluate the current run where actuals exist (for overlap months).
        Note: for a "missing months only" forecast, overlap is often empty;
        this is still useful for pipelines that forecast full horizons.

        Returns
        -------
        Dict
            {
              "run_overlap_months": int,
              "mape": float,
              "smape": float,
              "rmse": float,
            }
        """
        fy = state.forecast_year
        actual = state.seasonal_pivot_all[fy].dropna()
        if result.df_fc.empty or actual.empty:
            return {
                "run_overlap_months": 0,
                "mape": float("nan"),
                "smape": float("nan"),
                "rmse": float("nan"),
            }

        # Align predictions to the actual months
        idx = pd.to_datetime([f"{fy}-{int(m):02d}-01" for m in actual.index])
        pred = result.df_fc["Ensemble"].reindex(idx)

        # Explicit alignment/length check (clarity)
        if len(pred.index) != len(idx):
            pred = pred.reindex(idx)

        mask = pred.notna()
        if mask.sum() == 0:
            return {
                "run_overlap_months": 0,
                "mape": float("nan"),
                "smape": float("nan"),
                "rmse": float("nan"),
            }

        a = actual.values[mask.values].astype(float)
        f = pred.values[mask.values].astype(float)
        return {
            "run_overlap_months": int(mask.sum()),
            "mape": float(mape(a, f)),
            "smape": float(smape(a, f)),
            "rmse": float(rmse(a, f)),
        }

    def retro_evaluate_previous(
        self, store: ForecastStore, state, current_run_id: str
    ) -> Optional[Dict]:
        """
        Compare the previous run's predictions against actuals that are now available.
        Writes retro_metrics.json under the previous run dir and appends to metrics_history.

        Returns
        -------
        Optional[Dict]
            Retro metrics dict when previous-run evaluation is possible, else None.
        """
        fy = state.forecast_year
        runs = store.list_runs(state.series_id, fy)
        if len(runs) < 2:
            return None

        # Previous run is the one before current_run_id in sorted order.
        if current_run_id not in runs:
            prev_id = runs[-1]
        else:
            idx = runs.index(current_run_id)
            prev_id = runs[idx - 1] if idx > 0 else None
        if not prev_id:
            return None

        pred_df = store.load_predictions(state.series_id, fy, prev_id)
        if pred_df is None or pred_df.empty:
            return None

        actual_series = state.seasonal_pivot_all[fy].dropna()
        if actual_series.empty:
            return None

        # Ensure DatetimeIndex
        if not isinstance(pred_df.index, pd.DatetimeIndex):
            if "ds" in pred_df.columns:
                pred_df = pred_df.set_index(pd.to_datetime(pred_df["ds"]))
            else:
                return None

        # Evaluate only months that are now known
        idx = pd.to_datetime([f"{fy}-{int(m):02d}-01" for m in actual_series.index])
        preds = pred_df["Ensemble"].reindex(idx)

        # Explicit alignment/length check (clarity)
        if len(preds.index) != len(idx):
            preds = preds.reindex(idx)

        mask = preds.notna()
        if mask.sum() == 0:
            retro = {
                "run_id_evaluated": prev_id,
                "months_evaluated": 0,
                "mape": float("nan"),
                "smape": float("nan"),
                "rmse": float("nan"),
            }
            store.save_retro_metrics(state.series_id, fy, prev_id, retro)
            return retro

        a = actual_series.values[mask.values].astype(float)
        f = preds.values[mask.values].astype(float)
        retro = {
            "run_id_evaluated": prev_id,
            "months_evaluated": int(mask.sum()),
            "mape": float(mape(a, f)),
            "smape": float(smape(a, f)),
            "rmse": float(rmse(a, f)),
        }
        store.save_retro_metrics(state.series_id, fy, prev_id, retro)
        return retro
