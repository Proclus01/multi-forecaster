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
- For Ridge (both standard and non-negative NNLS):
  - Store training column means and use them for imputation at inference.
  - For the NNLS path, reuse the centering vector (`_x_mean`) for imputation.
- For RandomForest:
  - Store training column means and use them to impute NaNs at inference.

Existing features retained:
- coefficients() optional method to inspect learned weights/coefficients
- Non-negative NNLS variant via RidgeStackingFunctional(non_negative=True)
- Fallbacks when too few clean samples for fitting
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional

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

    def _build_imputed_matrix(self, M: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Construct an imputed design matrix aligned to training model order.
        - Reindex columns to training order (self._model_names)
        - Add any missing model columns filled with training means
        - Impute NaNs in present columns with training means
        Returns None if training order is unknown.
        """
        if self._model_names is None:
            return None
        df = M.reindex(columns=self._model_names)  # may add missing columns as NaN
        X = df.values.astype(float)
        # If we don't have means, nothing more to do
        if self._col_means_map is None:
            return X
        # Build vector of means in training order
        means_vec = np.array(
            [self._col_means_map.get(n, np.nan) for n in self._model_names], dtype=float
        )
        # Where X is NaN, fill with corresponding training mean
        nan_mask = ~np.isfinite(X)
        if np.any(nan_mask):
            # For any NaN where mean is also NaN, fallback to row-wise finite mean of the row (last resort)
            X_imputed = X.copy()
            # Primary imputation from training means
            X_imputed[nan_mask] = np.take(means_vec, np.where(nan_mask)[1])
            # Secondary imputation if training means had NaNs
            still_nan = ~np.isfinite(X_imputed)
            if np.any(still_nan):
                row_means = np.nanmean(X_imputed, axis=1)
                # If an entire row is NaN, keep it as NaN; prediction will fallback later
                r_idx, c_idx = np.where(still_nan)
                X_imputed[still_nan] = row_means[r_idx]
            return X_imputed
        return X

    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        # If we never fitted anything and have no training order, fallback
        if self._model is None and self._w is None and self._model_names is None:
            return M.mean(axis=1, skipna=True)

        # Build imputed matrix in the training order
        X = self._build_imputed_matrix(M)
        if X is None:
            return M.mean(axis=1, skipna=True)

        # If every row remains NaN (e.g., no columns and no means), fallback
        if not np.any(np.isfinite(X)):
            return M.mean(axis=1, skipna=True)

        # If the model isn't fitted, fallback to row-wise mean of available predictions
        if self._model is None and self._w is None:
            # Row-wise mean across whatever models are present in M
            return M.mean(axis=1, skipna=True)

        # Predict using the appropriate fitted variant
        if self._model is not None:
            preds = self._model.predict(X)
            return pd.Series(preds, index=M.index, dtype=float)

        # Non-negative NNLS path
        assert (
            self._w is not None
            and self._x_mean is not None
            and self._intercept is not None
            and self._model_names is not None
        )
        # Center using training means; X already aligned to training order
        Xc = X - self._x_mean
        preds = (Xc @ self._w) + self._intercept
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
    """

    n_estimators: int = 200
    max_depth: Optional[int] = None
    random_state: int = 42
    min_samples_leaf: int = 2

    def __post_init__(self):
        self._model: Optional[RandomForestRegressor] = None
        self._model_names: Optional[List[str]] = None
        self._col_means_map: Optional[Dict[str, float]] = None  # name -> mean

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

    def _build_imputed_matrix(self, M: pd.DataFrame) -> Optional[np.ndarray]:
        if self._model_names is None:
            return None
        df = M.reindex(columns=self._model_names)
        X = df.values.astype(float)
        if self._col_means_map is None:
            return X
        means_vec = np.array(
            [self._col_means_map.get(n, np.nan) for n in self._model_names], dtype=float
        )
        nan_mask = ~np.isfinite(X)
        if np.any(nan_mask):
            X_imputed = X.copy()
            X_imputed[nan_mask] = np.take(means_vec, np.where(nan_mask)[1])
            still_nan = ~np.isfinite(X_imputed)
            if np.any(still_nan):
                row_means = np.nanmean(X_imputed, axis=1)
                r_idx, _ = np.where(still_nan)
                X_imputed[still_nan] = row_means[r_idx]
            return X_imputed
        return X

    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        # If no trained model and no training order, fallback
        if self._model is None and self._model_names is None:
            return M.mean(axis=1, skipna=True)

        X = self._build_imputed_matrix(M)
        if X is None:
            return M.mean(axis=1, skipna=True)

        # If model not fitted (too few samples), fallback to row-wise mean
        if self._model is None:
            return M.mean(axis=1, skipna=True)

        preds = self._model.predict(X)
        return pd.Series(preds, index=M.index, dtype=float)

    # Tree ensembles don't expose linear weights meaningfully; return None
    def coefficients(self) -> Optional[Dict[str, float]]:
        return None
