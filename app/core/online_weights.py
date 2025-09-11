# app/core/online_weights.py
"""
Online update variant of inverse-error weighting.

This functional starts with (optional) prior weights and updates them
incrementally given recent actuals and per-model predictions, using an
exponential decay to emphasize more recent periods.

Intended use:
- As a drop-in AggregationFunctional ("ONLINE_INVERSE_ERROR") for month-to-month
  reweighting when new actuals arrive.
- Can be combined with the standard OOF-based functional by initializing with
  OOF-derived weights and then calling .update(...) after each run as actuals arrive.

Notes:
- We update model-wise errors via an EWMA over recent periods, then recompute
  normalized inverse-error weights.
- Missing values are skipped; if all predictions are NaN for a row, that row
  is ignored for the update step.

Fixes
-----
- Added `coefficients()` to expose current weights for inspection/tests.

Observability (2025-09-11)
--------------------------
- Added debug logging when:
  * a model column is missing in `preds` (skipped update for that model),
  * no valid samples in a batch for a model (skipped update),
  * after update, current weights are logged at DEBUG level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import logging

import numpy as np
import pandas as pd

from .aggregation import AggregationFunctional

logger = logging.getLogger(__name__)


@dataclass
class OnlineInverseErrorWeightsFunctional(AggregationFunctional):
    """
    Online inverse-error weighting with exponential decay.

    Parameters
    ----------
    eps : float
        Small constant for numerical stability.
    decay : float
        EWMA decay for recent error emphasis in [0, 1]. Higher → more weight on recency.
    """

    eps: float = 1e-9
    decay: float = 0.8  # 0..1; higher = more recent
    _weights: Optional[np.ndarray] = None
    _errors: Optional[np.ndarray] = None
    _model_names: Optional[List[str]] = None

    # ---------- AggregationFunctional API ----------

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_names: List[str],
        per_model_error: Optional[Dict[str, float]] = None,
    ) -> "OnlineInverseErrorWeightsFunctional":
        """
        Initialize the per-model error estimates and weights.

        If `per_model_error` is provided (e.g., from OOF), we seed the EWMA with it.
        Otherwise we start uniformly.

        Notes
        -----
        - This method does not consume X or y beyond sizing; it is compatible with the
          aggregation selection flow used elsewhere in the system.
        """
        del X, y
        self._model_names = list(model_names)
        k = len(self._model_names)

        if per_model_error:
            errs = np.array(
                [float(per_model_error.get(n, 1.0)) for n in self._model_names],
                dtype=float,
            )
            # Replace non-finites with the median to remain robust
            if not np.all(np.isfinite(errs)):
                med = float(np.nanmedian(errs))
                errs = np.where(np.isfinite(errs), errs, med)
        else:
            errs = np.ones(k, dtype=float)

        self._errors = errs
        inv = 1.0 / (errs + self.eps)
        self._weights = inv / inv.sum()
        return self

    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        """
        Compute the weighted ensemble prediction for each timestamp in `M`.
        """
        assert (
            self._weights is not None and self._model_names is not None
        ), "Functional not initialized. Call .fit(...) first."
        cols = [c for c in self._model_names if c in M.columns]
        if not cols:
            # No models available → return NaNs
            return pd.Series([np.nan] * len(M), index=M.index, dtype=float)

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
        """
        Return current normalized weights keyed by model name.
        """
        if self._weights is None or self._model_names is None:
            return None
        return dict(zip(self._model_names, self._weights.tolist()))

    # ---------- Online update API ----------

    def update(self, actuals: pd.Series, preds: pd.DataFrame) -> None:
        """
        Update in-place using recent actuals and per-model predictions.

        Parameters
        ----------
        actuals : pd.Series
            Actual values indexed by timestamp (ms-start).
        preds : pd.DataFrame
            Per-model predictions with the same index; columns match model_names.

        Notes
        -----
        - Uses APE = |y - ŷ| / |y| with |y| in the denominator for zero-protection.
        - Applies an EWMA update: e_t := decay * e_{t-1} + (1 - decay) * APE_t.
        - Recomputes normalized inverse-error weights after processing the batch.
        """
        if self._model_names is None or self._weights is None:
            return

        # Align to preds index and compute magnitudes for denominator stability.
        a = actuals.reindex(preds.index).astype(float)
        a_values = a.values.astype(float)
        denom = np.abs(a_values)

        for j, name in enumerate(self._model_names):
            if name not in preds.columns:
                logger.debug(
                    "ONLINE_INVERSE_ERROR.update: model column '%s' missing in preds; skipping.",
                    name,
                )
                continue

            yhat = preds[name].values.astype(float)
            mask = np.isfinite(denom) & np.isfinite(yhat) & (denom > self.eps)
            if not np.any(mask):
                logger.debug(
                    "ONLINE_INVERSE_ERROR.update: no valid samples for model '%s'; skipping.",
                    name,
                )
                continue

            # Correct APE: |y - yhat| / |y|
            ape = np.abs(a_values[mask] - yhat[mask]) / denom[mask]
            cur_err = float(np.nanmean(ape)) if ape.size > 0 else np.nan
            if np.isfinite(cur_err):
                self._errors[j] = (
                    self.decay * self._errors[j] + (1.0 - self.decay) * cur_err
                )

        # Recompute weights from updated errors
        inv = 1.0 / (self._errors + self.eps)
        self._weights = inv / inv.sum()
        logger.debug(
            "ONLINE_INVERSE_ERROR.update: updated weights=%s",
            (
                dict(zip(self._model_names, self._weights.tolist()))
                if self._model_names is not None
                else {}
            ),
        )

    # ---------- Optional state IO (pickleable) ----------

    def get_state(self) -> Dict:
        """
        Return a simple, pickleable state dict capturing the online weights/errors.
        """
        return {
            "model_names": self._model_names,
            "weights": None if self._weights is None else self._weights.tolist(),
            "errors": None if self._errors is None else self._errors.tolist(),
            "decay": self.decay,
            "eps": self.eps,
        }

    @classmethod
    def from_state(cls, state: Dict) -> "OnlineInverseErrorWeightsFunctional":
        """
        Restore an OnlineInverseErrorWeightsFunctional from a saved state.
        """
        obj = cls(
            eps=float(state.get("eps", 1e-9)),
            decay=float(state.get("decay", 0.8)),
        )
        obj._model_names = list(state.get("model_names", []))
        w = state.get("weights", None)
        e = state.get("errors", None)
        obj._weights = np.array(w, dtype=float) if w is not None else None
        obj._errors = np.array(e, dtype=float) if e is not None else None
        return obj
