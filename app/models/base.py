# app/models/base.py
"""
Base classes and shared utilities for forecast models (canonical).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error


class ForecastModel(ABC):
    """
    Abstract base class for all models.

    Contract:
      - fit(full_df, seasonal_pivot) trains the model. full_df: ['ds','y'] monthly start.
      - predict(periods) returns a DataFrame indexed by 'ds' (month-start), with:
        ['forecast','ci_lower','ci_upper'].
    """

    def __init__(self, name: str, config):
        self.name = name
        self.config = config
        self._last_date: Optional[pd.Timestamp] = None

    @abstractmethod
    def fit(self, full_df: pd.DataFrame, seasonal_pivot: Optional[pd.DataFrame] = None):
        raise NotImplementedError

    @abstractmethod
    def predict(self, periods: int) -> pd.DataFrame:
        raise NotImplementedError

    def backtest_fold(
        self, train_df: pd.DataFrame, test_year: int, seasonal_pivot: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        actuals = seasonal_pivot[test_year].sort_index().values
        self.fit(train_df, seasonal_pivot)
        preds = self.predict(len(actuals))["forecast"].values
        return {"preds": preds, "actuals": actuals}

    def backtest(
        self, full_df: pd.DataFrame, seasonal_pivot: pd.DataFrame
    ) -> Dict[str, float]:
        train_df = full_df[full_df["ds"].dt.year < self.config.backtest_year]
        res = self.backtest_fold(train_df, self.config.backtest_year, seasonal_pivot)
        mape = mean_absolute_percentage_error(res["actuals"], res["preds"])
        rmse = np.sqrt(mean_squared_error(res["actuals"], res["preds"]))
        return {"MAPE": mape, "RMSE": rmse}
