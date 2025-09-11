# app/core/aggregation.py
"""
Aggregation functionals for combining model forecasts into an ensemble.

Updates (2025-09-11)
--------------------
- Improved NaN handling for stackers (Ridge/RandomForest):
  - Instead of falling back to a row-wise mean whenever any NaN is present,
    we now impute missing per-model predictions using training-time column
    means and preserve the learned model behavior.
  - We also ensure feature alignment by reindexing incoming frames to the
    training column order, adding missing model columns filled with training
    means when needed.
- Ridge/NNLS & RandomForest:
  - Training column means are stored; used for imputation at inference.
  - Added imputation diagnostics at DEBUG level with an INFO escalation when
    a large fraction of cells/rows require imputation. This helps identify
    upstream model outages or data drifts.
- For Ridge:
  - coefficients() remains as true coefficients.
  - Added normalized_weights(mode="abs"|"softmax") for interpretability only
    (NOT the weights used during prediction). See method docstring.

Enhancements (2025-09-11, hardened inference)
---------------------------------------------
- RidgeStackingFunctional and RandomTreesStackingFunctional:
  - _build_imputed_matrix now detects and records "no-signal" rows that remain
    non‑finite after all imputations. Stats fields added:
        * rows_still_nan_after_impute
        * pct_rows_still_nan_after_impute
  - aggregate() avoids calling predict on rows that still contain NaNs; it falls
    back to the row‑wise mean of the incoming predictions for those rows only and
    logs concise diagnostics. The previous global fallback remains as a last resort.

Existing features retained:
- coefficients() optional method to inspect learned weights/coefficients
- Non-negative NNLS variant via RidgeStackingFunctional(non_negative=True)
- Fallbacks when too few clean samples for fitting
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import logging
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor

try:
    # SciPy is typically available (statsmodels depends on it). Used for NNLS when non_negative=True.
    from scipy.optimize import nnls  # type: ignore
except Exception:  # pragma: no cover
    nnls = None  # type: ignore

logger = logging.getLogger(__name__)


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
    """
    Linear stacking via ridge regression (default) or non-negative NNLS stacking (optional).

    Behavior with NaNs at inference (2025-09-11 update)
    ---------------------------------------------------
    - We now impute missing model predictions using training-time column means.
    - We reindex input features to the training model order and add missing
      model columns filled with training means (so the estimator always sees
      the expected dimensionality).
    - If the model isn't fitted (too few clean samples), we still fall back to
      the row-wise mean for robustness.

    Diagnostics (2025-09-11)
    ------------------------
    - During aggregate(), we compute and log imputation diagnostics:
      percent of cells imputed and percent of rows fully imputed (all NaN before
      imputation). We log at DEBUG and escalate to INFO if either exceeds 20% cells
      or 5% rows, respectively.
    - We additionally record rows that remain non-finite after imputation and avoid
      calling predict on those rows, falling back to row-wise mean for them only.

    Interpretability helper
    -----------------------
    - normalized_weights(mode="abs"|"softmax"): returns a normalized, non-negative
      weight dictionary derived from coefficients for interpretability ONLY.
      The predictor continues to use raw coefficients. For NNLS (non_negative=True),
      normalized_weights("abs") equals coefficients normalized to sum to 1.
    """

    alphas: List[float] = None
    non_negative: bool = False

    def __post_init__(self):
        if self.alphas is None:
            self.alphas = [0.1, 1.0, 10.0]
        self._model: Optional[RidgeCV] = None
        self._model_names: Optional[List[str]] = None
        # For non-negative mode
        self._w: Optional[np.ndarray] = None
        self._x_mean: Optional[np.ndarray] = None
        self._y_mean: Optional[float] = None
        self._intercept: Optional[float] = None
        # Common: training column means for imputation
        self._col_means_map: Optional[Dict[str, float]] = None  # name -> mean
        # Last imputation diagnostics
        self._last_imputation_stats: Optional[Dict[str, float]] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_names: List[str],
        per_model_error: Optional[Dict[str, float]] = None,
    ) -> "RidgeStackingFunctional":
        del per_model_error
        mask = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
        self._model_names = list(model_names)

        if np.sum(mask) < 5:
            # Not enough clean samples
            self._model = None
            self._w = None
            # Still record means (if possible) for later imputation
            if np.any(mask):
                means = np.nanmean(X[mask], axis=0)
            else:
                means = np.full(len(model_names), np.nan, dtype=float)
            self._col_means_map = dict(zip(model_names, means.tolist()))
            return self

        Xtr = X[mask]
        ytr = y[mask]
        # Record training means for imputation
        means = np.nanmean(Xtr, axis=0)
        self._col_means_map = dict(zip(model_names, means.tolist()))

        if not self.non_negative or nnls is None:
            if self.non_negative and nnls is None:
                logger.warning(
                    "non_negative=True requested for RidgeStackingFunctional, but SciPy not available; "
                    "falling back to standard RidgeCV."
                )
            self._model = RidgeCV(alphas=self.alphas, fit_intercept=True)
            self._model.fit(Xtr, ytr)
            # Clear NNLS state
            self._w = None
            self._x_mean = None
            self._y_mean = None
            self._intercept = None
        else:
            # Non-negative ridge via augmented NNLS
            k = Xtr.shape[1]
            x_mean = np.mean(Xtr, axis=0)
            y_mean = float(np.mean(ytr))
            Xc = Xtr - x_mean  # center columns
            yc = ytr - y_mean

            best = (np.inf, None, None)  # (mse, w, alpha)
            I = np.eye(k, dtype=float)
            for alpha in self.alphas:
                # Augment with sqrt(alpha)*I rows to impose L2 penalty
                X_aug = np.vstack([Xc, np.sqrt(alpha) * I])
                y_aug = np.concatenate([yc, np.zeros(k, dtype=float)])
                w, _ = nnls(X_aug, y_aug)
                preds = Xc @ w
                mse = float(np.mean((yc - preds) ** 2))
                if mse < best[0]:
                    best = (mse, w, alpha)

            w = best[1] if best[1] is not None else np.zeros(k, dtype=float)
            b = y_mean - float(x_mean @ w)

            self._w = w
            self._x_mean = x_mean
            self._y_mean = y_mean
            self._intercept = b
            # Clear scikit model state
            self._model = None

        return self

    def _build_imputed_matrix(
        self, M: pd.DataFrame
    ) -> Optional[Tuple[np.ndarray, Dict[str, float]]]:
        """
        Construct an imputed design matrix aligned to training model order.
        - Reindex columns to training order (self._model_names)
        - Add any missing model columns filled with training means
        - Impute NaNs in present columns with training means
        - As a secondary pass, fill remaining NaNs with per-row finite mean
        Returns (X, stats) or None if training order is unknown.

        stats keys:
          - cells_total, cells_imputed, pct_cells_imputed
          - rows_total, rows_fully_imputed, pct_rows_fully_imputed
          - missing_columns_added
          - rows_still_nan_after_impute, pct_rows_still_nan_after_impute
        """
        if self._model_names is None:
            return None
        df = M.reindex(columns=self._model_names)  # may add missing columns as NaN

        # Diagnostics based on pre-imputation NaNs
        pre_vals = df.values.astype(float)
        rows_total = pre_vals.shape[0]
        cells_total = pre_vals.size
        nan_mask_pre = ~np.isfinite(pre_vals)
        cells_imputed = int(np.count_nonzero(nan_mask_pre))
        rows_fully_imputed = int(np.sum(~np.any(np.isfinite(pre_vals), axis=1)))
        missing_columns_added = int(
            len(self._model_names) - sum(c in M.columns for c in self._model_names)
        )

        X = pre_vals.copy()
        stats = {
            "cells_total": float(cells_total),
            "cells_imputed": float(cells_imputed),
            "pct_cells_imputed": (
                float(cells_imputed / cells_total) if cells_total > 0 else 0.0
            ),
            "rows_total": float(rows_total),
            "rows_fully_imputed": float(rows_fully_imputed),
            "pct_rows_fully_imputed": (
                float(rows_fully_imputed / rows_total) if rows_total > 0 else 0.0
            ),
            "missing_columns_added": float(missing_columns_added),
        }

        # If we don't have means, nothing more to do
        if self._col_means_map is None:
            # Detect remaining NaN rows (no-signal rows)
            still_nan_rows = int(np.sum(~np.all(np.isfinite(X), axis=1)))
            stats["rows_still_nan_after_impute"] = float(still_nan_rows)
            stats["pct_rows_still_nan_after_impute"] = (
                float(still_nan_rows / rows_total) if rows_total > 0 else 0.0
            )
            return X, stats

        # Build vector of means in training order
        means_vec = np.array(
            [self._col_means_map.get(n, np.nan) for n in self._model_names], dtype=float
        )
        # Where X is NaN, fill with corresponding training mean
        nan_mask = ~np.isfinite(X)
        if np.any(nan_mask):
            X[nan_mask] = np.take(means_vec, np.where(nan_mask)[1])
            # Secondary imputation if training means had NaNs: row-wise finite mean
            still_nan = ~np.isfinite(X)
            if np.any(still_nan):
                row_means = np.nanmean(X, axis=1)
                r_idx, _ = np.where(still_nan)
                X[still_nan] = row_means[r_idx]

        # Detect rows that remain non-finite (no signal even after all passes)
        rows_still_nan_after = int(np.sum(~np.all(np.isfinite(X), axis=1)))
        stats["rows_still_nan_after_impute"] = float(rows_still_nan_after)
        stats["pct_rows_still_nan_after_impute"] = (
            float(rows_still_nan_after / rows_total) if rows_total > 0 else 0.0
        )
        return X, stats

    def _log_imputation_stats(self, stats: Dict[str, float]) -> None:
        """
        Emit imputation diagnostics. Escalate to INFO if thresholds are exceeded.
        """
        self._last_imputation_stats = stats
        pct_cells = stats.get("pct_cells_imputed", 0.0)
        pct_rows = stats.get("pct_rows_fully_imputed", 0.0)
        rows_still_nan = stats.get("rows_still_nan_after_impute", 0.0)
        lvl = (
            logging.INFO
            if (pct_cells >= 0.20 or pct_rows >= 0.05 or rows_still_nan > 0.0)
            else logging.DEBUG
        )
        logger.log(
            lvl,
            "RidgeStacking: imputed %.1f%% cells (%d/%d), %.1f%% rows fully imputed (%d/%d), "
            "missing_columns_added=%d, rows_still_nan_after_impute=%d",
            100.0 * pct_cells,
            int(stats.get("cells_imputed", 0)),
            int(stats.get("cells_total", 0)),
            100.0 * pct_rows,
            int(stats.get("rows_fully_imputed", 0)),
            int(stats.get("rows_total", 0)),
            int(stats.get("missing_columns_added", 0)),
            int(rows_still_nan),
        )

    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        # If we never fitted anything and have no training order, fallback
        if self._model is None and self._w is None and self._model_names is None:
            return M.mean(axis=1, skipna=True)

        # Build imputed matrix in the training order
        built = self._build_imputed_matrix(M)
        if built is None:
            return M.mean(axis=1, skipna=True)
        X, stats = built
        self._log_imputation_stats(stats)

        # If everything remains non-finite (degenerate), fallback
        if not np.any(np.isfinite(X)):
            return M.mean(axis=1, skipna=True)

        # Row-level handling: predict only on rows that are fully finite
        good_rows = np.all(np.isfinite(X), axis=1)
        if not np.any(good_rows):
            # No row is fully finite after imputation → global fallback
            return M.mean(axis=1, skipna=True)

        # Prepare output vector with NaNs, fill good rows with model predictions
        preds = np.full(X.shape[0], np.nan, dtype=float)

        # If the model isn't fitted, fallback to row-wise mean
        if self._model is None and self._w is None:
            return M.mean(axis=1, skipna=True)

        if self._model is not None:
            try:
                preds[good_rows] = self._model.predict(X[good_rows])
            except Exception:
                # As a safety valve, revert to global fallback if predict fails
                return M.mean(axis=1, skipna=True)
        else:
            # Non-negative NNLS path
            assert (
                self._w is not None
                and self._x_mean is not None
                and self._intercept is not None
                and self._model_names is not None
            )
            Xc = X[good_rows] - self._x_mean
            preds[good_rows] = (Xc @ self._w) + self._intercept

        # For rows that still contain NaN features, apply per-row mean fallback on incoming predictions
        bad_rows = ~good_rows
        if np.any(bad_rows):
            row_means = M.mean(axis=1, skipna=True).values.astype(float)
            preds[bad_rows] = row_means[bad_rows]
            logger.info(
                "RidgeStacking: %d row(s) contained non-finite features after imputation; "
                "applied row-wise mean fallback for those rows.",
                int(np.sum(bad_rows)),
            )

        return pd.Series(preds, index=M.index, dtype=float)

    def coefficients(self) -> Optional[Dict[str, float]]:
        if self._model_names is None:
            return None
        if self._model is not None:
            coefs = self._model.coef_.tolist()
            return dict(zip(self._model_names, coefs))
        if self._w is not None:
            return dict(zip(self._model_names, self._w.tolist()))
        return None

    def normalized_weights(self, mode: str = "abs") -> Optional[Dict[str, float]]:
        """
        Return normalized, non-negative weights derived from the learned coefficients.

        IMPORTANT
        ---------
        - These are for interpretability ONLY. The predictor uses the raw
          coefficients learned by Ridge/NNLS.
        - For non-negative mode (NNLS), "abs" simply normalizes the learned w.
          For standard Ridge (coefficients may be negative), "abs" normalizes
          absolute values; "softmax" applies a softmax over raw coefficients.

        Parameters
        ----------
        mode : {"abs","softmax"}
            - "abs" (default): normalize abs(coef) to sum to 1 (or w for NNLS).
            - "softmax": normalize exp(coef - max(coef)) to sum to 1.

        Returns
        -------
        Optional[Dict[str, float]]
            Mapping model_name -> normalized weight; or None if not fitted.
        """
        names = self._model_names
        if names is None:
            return None

        if self._w is not None:  # NNLS path (non-negative)
            w = np.array(self._w, dtype=float)
            s = float(np.sum(w))
            if s <= 0:
                return None
            return dict(zip(names, (w / s).tolist()))

        if self._model is not None:
            c = np.array(self._model.coef_, dtype=float)
            if mode == "softmax":
                z = c - np.max(c)
                e = np.exp(z)
                s = float(np.sum(e))
                if s <= 0:
                    return None
                return dict(zip(names, (e / s).tolist()))
            # default "abs"
            a = np.abs(c)
            s = float(np.sum(a))
            if s <= 0:
                return None
            return dict(zip(names, (a / s).tolist()))

        return None


@dataclass
class RandomTreesStackingFunctional(AggregationFunctional):
    """
    Tree-based stacking with robust NaN handling at inference.

    Updates (2025-09-11)
    --------------------
    - Store training-time column means (by model) during fit.
    - At aggregate time, reindex the incoming frame to the training column
      order, add any missing model columns, and impute NaNs with training
      means. This avoids collapsing to simple row-wise means and lets the
      trained forest operate on consistent features.
    - Emit imputation diagnostics at DEBUG, with INFO escalation thresholds
      identical to RidgeStackingFunctional.

    Hardened behavior (2025-09-11)
    ------------------------------
    - Detect rows that remain non-finite after imputation, avoid predict() on
      those rows, and apply per-row mean fallback just for them. Record stats:
        * rows_still_nan_after_impute, pct_rows_still_nan_after_impute
    """

    n_estimators: int = 200
    max_depth: Optional[int] = None
    random_state: int = 42
    min_samples_leaf: int = 2

    def __post_init__(self):
        self._model: Optional[RandomForestRegressor] = None
        self._model_names: Optional[List[str]] = None
        self._col_means_map: Optional[Dict[str, float]] = None  # name -> mean
        self._last_imputation_stats: Optional[Dict[str, float]] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_names: List[str],
        per_model_error: Optional[Dict[str, float]] = None,
    ) -> "RandomTreesStackingFunctional":
        del per_model_error
        mask = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
        self._model_names = list(model_names)
        if np.sum(mask) < 10:
            self._model = None
            # still compute means for later imputation
            means = (
                np.nanmean(X[mask], axis=0)
                if np.any(mask)
                else np.full(len(model_names), np.nan)
            )
            self._col_means_map = dict(zip(model_names, means.tolist()))
        else:
            Xtr = X[mask]
            ytr = y[mask]
            means = np.nanmean(Xtr, axis=0)
            self._col_means_map = dict(zip(model_names, means.tolist()))
            self._model = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
                min_samples_leaf=self.min_samples_leaf,
                n_jobs=-1,
            )
            self._model.fit(Xtr, ytr)
        return self

    def _build_imputed_matrix(
        self, M: pd.DataFrame
    ) -> Optional[Tuple[np.ndarray, Dict[str, float]]]:
        if self._model_names is None:
            return None
        df = M.reindex(columns=self._model_names)
        pre_vals = df.values.astype(float)
        rows_total = pre_vals.shape[0]
        cells_total = pre_vals.size
        nan_mask_pre = ~np.isfinite(pre_vals)
        cells_imputed = int(np.count_nonzero(nan_mask_pre))
        rows_fully_imputed = int(np.sum(~np.any(np.isfinite(pre_vals), axis=1)))
        missing_columns_added = int(
            len(self._model_names) - sum(c in M.columns for c in self._model_names)
        )

        X = pre_vals.copy()
        stats = {
            "cells_total": float(cells_total),
            "cells_imputed": float(cells_imputed),
            "pct_cells_imputed": (
                float(cells_imputed / cells_total) if cells_total > 0 else 0.0
            ),
            "rows_total": float(rows_total),
            "rows_fully_imputed": float(rows_fully_imputed),
            "pct_rows_fully_imputed": (
                float(rows_fully_imputed / rows_total) if rows_total > 0 else 0.0
            ),
            "missing_columns_added": float(missing_columns_added),
        }

        if self._col_means_map is None:
            rows_still_nan_after = int(np.sum(~np.all(np.isfinite(X), axis=1)))
            stats["rows_still_nan_after_impute"] = float(rows_still_nan_after)
            stats["pct_rows_still_nan_after_impute"] = (
                float(rows_still_nan_after / rows_total) if rows_total > 0 else 0.0
            )
            return X, stats

        means_vec = np.array(
            [self._col_means_map.get(n, np.nan) for n in self._model_names], dtype=float
        )
        nan_mask = ~np.isfinite(X)
        if np.any(nan_mask):
            X[nan_mask] = np.take(means_vec, np.where(nan_mask)[1])
            still_nan = ~np.isfinite(X)
            if np.any(still_nan):
                row_means = np.nanmean(X, axis=1)
                r_idx, _ = np.where(still_nan)
                X[still_nan] = row_means[r_idx]

        rows_still_nan_after = int(np.sum(~np.all(np.isfinite(X), axis=1)))
        stats["rows_still_nan_after_impute"] = float(rows_still_nan_after)
        stats["pct_rows_still_nan_after_impute"] = (
            float(rows_still_nan_after / rows_total) if rows_total > 0 else 0.0
        )
        return X, stats

    def _log_imputation_stats(self, stats: Dict[str, float]) -> None:
        self._last_imputation_stats = stats
        pct_cells = stats.get("pct_cells_imputed", 0.0)
        pct_rows = stats.get("pct_rows_fully_imputed", 0.0)
        rows_still_nan = stats.get("rows_still_nan_after_impute", 0.0)
        lvl = (
            logging.INFO
            if (pct_cells >= 0.20 or pct_rows >= 0.05 or rows_still_nan > 0.0)
            else logging.DEBUG
        )
        logger.log(
            lvl,
            "RandomTreesStacking: imputed %.1f%% cells (%d/%d), %.1f%% rows fully imputed (%d/%d), "
            "missing_columns_added=%d, rows_still_nan_after_impute=%d",
            100.0 * pct_cells,
            int(stats.get("cells_imputed", 0)),
            int(stats.get("cells_total", 0)),
            100.0 * pct_rows,
            int(stats.get("rows_fully_imputed", 0)),
            int(stats.get("rows_total", 0)),
            int(stats.get("missing_columns_added", 0)),
            int(rows_still_nan),
        )

    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        # If no trained model and no training order, fallback
        if self._model is None and self._model_names is None:
            return M.mean(axis=1, skipna=True)

        built = self._build_imputed_matrix(M)
        if built is None:
            return M.mean(axis=1, skipna=True)
        X, stats = built
        self._log_imputation_stats(stats)

        # If model not fitted (too few samples), fallback to row-wise mean
        if self._model is None:
            return M.mean(axis=1, skipna=True)

        # Predict only on rows that are fully finite
        good_rows = np.all(np.isfinite(X), axis=1)
        if not np.any(good_rows):
            return M.mean(axis=1, skipna=True)

        preds = np.full(X.shape[0], np.nan, dtype=float)
        try:
            preds[good_rows] = self._model.predict(X[good_rows])
        except Exception:
            return M.mean(axis=1, skipna=True)

        # Row-wise mean fallback for bad rows
        bad_rows = ~good_rows
        if np.any(bad_rows):
            row_means = M.mean(axis=1, skipna=True).values.astype(float)
            preds[bad_rows] = row_means[bad_rows]
            logger.info(
                "RandomTreesStacking: %d row(s) contained non-finite features after imputation; "
                "applied row-wise mean fallback for those rows.",
                int(np.sum(bad_rows)),
            )

        return pd.Series(preds, index=M.index, dtype=float)

    # Tree ensembles don't expose linear weights meaningfully; return None
    def coefficients(self) -> Optional[Dict[str, float]]:
        return None
