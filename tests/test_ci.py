# tests/test_ci.py
"""
Unit tests for ResidualBootstrapCI.
"""

import numpy as np
import pandas as pd

from app.core.ci import ResidualBootstrapCI


def test_bootstrap_ci_shapes_and_monotonicity():
    idx = pd.date_range("2025-01-01", periods=6, freq="MS")
    point = pd.Series([100, 120, 110, 130, 125, 140], index=idx, dtype=float)
    # synthetic residual pool (slightly skewed)
    resid_all = np.array([ -8, -5, -2, 0, 2, 4, 6, 8, 3, -1 ], dtype=float)
    by_month = {m: resid_all for m in range(1, 13)}

    ci = ResidualBootstrapCI(simulations=2000, random_state=42, condition_by_month=True).compute(
        index=idx,
        ensemble_point_forecast=point,
        residuals_all=resid_all,
        residuals_by_month=by_month,
        lower_q=0.05,
        upper_q=0.95,
    )
    assert list(ci.index) == list(idx)
    assert set(ci.columns) == {"low", "high"}
    # bounds must respect low <= high
    assert ((ci["low"] <= ci["high"]).all())
    # bounds near point forecast (not absurd)
    assert (abs(ci["low"] - point) < 30).all()
    assert (abs(ci["high"] - point) < 30).all()
