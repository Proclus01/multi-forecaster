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
