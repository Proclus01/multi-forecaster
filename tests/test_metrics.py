# tests/test_metrics.py
"""
Unit tests for metric helpers (SMAPE, MAPE, MASE, RMSE).
"""

import numpy as np

from app.core.metrics import smape, mape, mase, rmse, choose_weighting_metric


def test_smape_basic():
    a = [100, 200, 300]
    f = [110, 190, 310]
    val = smape(a, f)
    assert 0.0 <= val < 0.1  # small relative symmetric error


def test_mape_with_zeros_protected():
    a = [0.0, 10.0, 0.0, 20.0]
    f = [0.0, 11.0, 5.0, 18.0]
    val = mape(a, f)
    # ignores positions where a==0
    assert 0.0 <= val < 0.1


def test_mase_consistency():
    actual = np.array([10, 12, 14, 16, 18], dtype=float)
    naive = np.array([10, 12, 14, 16, 18], dtype=float)  # perfect naive
    forecast = np.array([10, 13, 13, 16, 19], dtype=float)
    m = mase(actual, forecast, naive)
    assert m >= 0.0
    assert m < 1.0  # better than naive


def test_rmse_basic():
    a = [1.0, 2.0, 3.0]
    f = [1.0, 2.0, 3.0]
    assert rmse(a, f) == 0.0


def test_choose_weighting_metric_variants():
    a = [100, 120, 90]
    f = [110, 110, 95]
    n = [100, 100, 100]
    for name in ["SMAPE", "MAPE", "COMPOSITE", "unknown"]:
        fn = choose_weighting_metric(name, eps=1e-9)
        val = fn(a, f, n)
        assert np.isfinite(val)
        assert val >= 0.0
