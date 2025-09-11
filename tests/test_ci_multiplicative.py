"""
Test multiplicative CI semantics:
- Residual pools are relative shocks r = (y - yhat) / |y|.
- Bands around point>0 straddle the point.
- For point=0, bands collapse to 0 (with non-negative clipping), even with min-band floor.
"""

import numpy as np
import pandas as pd

from app.core.ci import ResidualBootstrapCI


def test_multiplicative_ci_with_point_zero_collapse():
    idx = pd.date_range("2025-01-01", periods=3, freq="MS")
    point = pd.Series([100.0, 200.0, 0.0], index=idx)

    # Relative residuals pool: ±10% shocks
    resid_all = np.array([-0.10, 0.0, 0.10], dtype=float)
    by_month = {m: resid_all for m in range(1, 13)}

    ci = ResidualBootstrapCI(
        simulations=5000,
        random_state=0,
        condition_by_month=True,
        error_mode="multiplicative",
        min_pool=0,  # disable band floor to check raw behavior
    ).compute(
        index=idx,
        ensemble_point_forecast=point,
        residuals_all=resid_all,
        residuals_by_month=by_month,
        lower_q=0.05,
        upper_q=0.95,
    )

    # For positive points, bands straddle the point
    assert ci.loc[idx[0], "low"] < point.iloc[0] < ci.loc[idx[0], "high"]
    assert ci.loc[idx[1], "low"] < point.iloc[1] < ci.loc[idx[1], "high"]

    # For point=0, multiplicative shocks produce 0
    assert ci.loc[idx[2], "low"] == 0.0
    assert ci.loc[idx[2], "high"] == 0.0
