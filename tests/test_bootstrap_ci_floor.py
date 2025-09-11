# tests/test_bootstrap_ci_floor.py
import numpy as np
import pandas as pd
from app.core.ci import ResidualBootstrapCI


def test_bootstrap_ci_min_band_floor():
    idx = pd.date_range("2025-01-01", periods=3, freq="MS")
    point = pd.Series([100.0, 200.0, 300.0], index=idx)
    resid_all = np.array([1.0, -1.0])  # tiny pool
    by_month = {m: resid_all for m in range(1, 13)}
    ci = ResidualBootstrapCI(
        simulations=500,
        random_state=0,
        condition_by_month=True,
        min_pool=5,
        min_band_pct=0.05,
    ).compute(
        index=idx,
        ensemble_point_forecast=point,
        residuals_all=resid_all,
        residuals_by_month=by_month,
    )
    # With min_band_pct=5%, each half-width should be >= 5% of point
    assert np.all((point - ci["low"]) >= 0.05 * point - 1e-6)
    assert np.all((ci["high"] - point) >= 0.05 * point - 1e-6)
