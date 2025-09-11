# tests/test_ci_multiplicative_floor_zero.py
"""
Test: Multiplicative CI min-band floor respects point=0 collapse.

Purpose
-------
- In multiplicative CI mode, the minimum band floor uses a percentage of the point
  forecast. When point=0, the floor must be 0 and the bands collapse to exactly 0,
  regardless of min_pool or min_band_pct.
- This test complements the existing multiplicative test by explicitly enabling the
  min-band floor and verifying zero points remain at (0,0) bounds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.ci import ResidualBootstrapCI


def test_multiplicative_min_band_floor_with_zero_points():
    # Two timestamps: first = 0 point; second = positive point
    idx = pd.date_range("2025-01-01", periods=2, freq="MS")
    point = pd.Series([0.0, 200.0], index=idx, dtype=float)

    # Relative residuals pool ±10%
    resid_all = np.array([-0.10, 0.0, 0.10], dtype=float)
    by_month = {m: resid_all for m in range(1, 13)}

    ci = ResidualBootstrapCI(
        simulations=3000,
        random_state=123,
        condition_by_month=True,
        error_mode="multiplicative",
        similar_month_pool="none",
        min_pool=10,          # enforce min-band logic
        min_band_pct=0.05,    # 5% half-width floor of the point (→ 0 when point=0)
    ).compute(
        index=idx,
        ensemble_point_forecast=point,
        residuals_all=resid_all,
        residuals_by_month=by_month,
        lower_q=0.05,
        upper_q=0.95,
    )

    # For the zero point, both bounds must be exactly 0
    assert ci.loc[idx[0], "low"] == 0.0
    assert ci.loc[idx[0], "high"] == 0.0

    # For the positive point, standard multiplicative uncertainty applies
    assert ci.loc[idx[1], "low"] >= 0.0
    assert ci.loc[idx[1], "low"] < point.loc[idx[1]] < ci.loc[idx[1], "high"]