# app/models/base.py
"""
Base classes and shared utilities for forecast models (canonical).

Updates (2025-09-11)
--------------------
- Backtest metrics now use robust helpers from app.core.metrics:
  * MAPE -> app.core.metrics.mape (ignores zero-actual positions, masks non-finite)
  * RMSE -> app.core.metrics.rmse
  This replaces sklearn's metrics to ensure consistency and zero-safety across the codebase.

Contract
--------
- fit(full_df, seasonal_pivot) trains the model. `full_df` is a tidy DataFrame with
  columns ['ds','y'] where 'ds' are month-start timestamps (freq='MS').
- predict(periods) returns a DataFrame indexed by 'ds' with:
    ['forecast','ci_lower','ci_upper'].
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional

import numpy as np
import pandas as pd

from app.core.metrics import mape as robust_mape, rmse as robust_rmse


class ForecastModel(ABC):
    """
    Abstract base class for all models.

    Implementations must:
      - override fit() to train on the provided history,
      - override predict() to produce a future monthly forecast frame.
    """

    def __init__(self, name: str, config):
        self.name = name
        self.config = config
        self._last_date: Optional[pd.Timestamp] = None

    @abstractmethod
    def fit(self, full_df: pd.DataFrame, seasonal_pivot: Optional[pd.DataFrame] = None):
        """
        Train the model.

        Parameters
        ----------
        full_df : pd.DataFrame
            Tidy DataFrame with columns ['ds','y']; ds must be month-start timestamps.
        seasonal_pivot : Optional[pd.DataFrame]
            Months × years pivot of actuals (used by many seasonal models).
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, periods: int) -> pd.DataFrame:
        """
        Predict `periods` months ahead from the last training date (exclusive).

        Returns
        -------
        pd.DataFrame
            Indexed by 'ds' with columns ['forecast','ci_lower','ci_upper'].
        """
        raise NotImplementedError

    def backtest_fold(
        self, train_df: pd.DataFrame, test_year: int, seasonal_pivot: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        """
        Train on train_df and evaluate on a single test_year (12 months).

        Returns
        -------
        Dict[str, np.ndarray]
            {"preds": 12-length forecast vector, "actuals": 12-length actual vector}
        """
        actuals = seasonal_pivot[test_year].sort_index().values
        self.fit(train_df, seasonal_pivot)
        preds = self.predict(len(actuals))["forecast"].values
        return {"preds": preds, "actuals": actuals}

    def backtest(
        self, full_df: pd.DataFrame, seasonal_pivot: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Simple backtest: train on all years before config.backtest_year,
        predict the backtest_year vector, and compute robust MAPE/RMSE.

        Notes
        -----
        - Uses robust metrics (app.core.metrics) to remain finite when zeros are present
          in the test-year actuals and to mask non-finite positions consistently.
        """
        train_df = full_df[full_df["ds"].dt.year < self.config.backtest_year]
        res = self.backtest_fold(train_df, self.config.backtest_year, seasonal_pivot)

        # Robust metrics (zero-safe and NaN-masked)
        mape_val = robust_mape(res["actuals"], res["preds"])
        rmse_val = robust_rmse(res["actuals"], res["preds"])

        return {"MAPE": float(mape_val), "RMSE": float(rmse_val)}
