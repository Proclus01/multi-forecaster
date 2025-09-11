"""
Aggregation functionals for combining model forecasts into an ensemble.

Adds:
- coefficients() optional method to inspect learned weights/coefficients for overfit scanning (returns dict or None)
- Robust inference-time fallbacks in stackers (Ridge/RandomForest): when input rows contain NaNs,
  return a row-wise mean (skipna) instead of calling the estimator, which cannot handle NaNs.
- New: RidgeStackingFunctional(non_negative=True) implements a non-negative linear stacking
  using NNLS with ridge-style L2 regularization via augmentation (alpha grid search).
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

    When non_negative=False:
        - Uses sklearn.linear_model.RidgeCV with alphas grid and intercept.
    When non_negative=True:
        - Solves a non-negative linear regression with L2 regularization by
          augmenting the design matrix (X; sqrt(alpha)*I) and target (y; 0),
          and picking the alpha with the lowest training MSE.
        - Stores an explicit intercept computed from training means:
              b = y_mean - x_mean @ w
        - Requires SciPy; if SciPy is unavailable, falls back to RidgeCV.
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
            # Not enough clean samples
            self._model = None
            self._w = None
        else:
            Xtr = X[mask]
            ytr = y[mask]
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

        self._model_names = list(model_names)
        return self

    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        # Fallback to row-wise mean when the model isn't fitted or NaNs are present in inputs
        cols = [c for c in (self._model_names or []) if c in M.columns]
        if not cols:
            return pd.Series([np.nan] * len(M), index=M.index, dtype=float)
        X = M[cols].values.astype(float)
        if not np.all(np.isfinite(X)):
            return M[cols].mean(axis=1, skipna=True)

        if self._model is None and self._w is None:
            # Not fitted: fallback
            return M.mean(axis=1, skipna=True)

        if self._model is not None:
            preds = self._model.predict(X)
            return pd.Series(preds, index=M.index, dtype=float)

        # Non-negative NNLS path
        assert (
            self._w is not None
            and self._x_mean is not None
            and self._intercept is not None
        )
        # Ensure feature alignment: if unexpected column set, fallback to row-wise mean
        if len(cols) != len(self._w):
            return M[cols].mean(axis=1, skipna=True)
        Xc = X - self._x_mean  # center using training means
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
