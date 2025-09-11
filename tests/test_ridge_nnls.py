"""
Exercise RidgeStackingFunctional with non_negative=True (NNLS path) and assert non-negative coefficients.

Skips if SciPy isn't available in the runtime (NNLS required).
"""

import numpy as np
import pandas as pd
import pytest

from app.core.aggregation import RidgeStackingFunctional, nnls


@pytest.mark.skipif(nnls is None, reason="SciPy NNLS not available")
def test_ridge_nnls_non_negative_coeffs():
    rng = np.random.RandomState(42)
    n = 60
    # Two model predictions
    A = rng.normal(100, 10, size=n)
    B = rng.normal(80, 8, size=n)
    # Construct target as a positive combo with noise
    y = 0.3 * A + 0.7 * B + rng.normal(0, 1, size=n)

    X = np.vstack([A, B]).T
    names = ["A", "B"]

    f = RidgeStackingFunctional(alphas=[0.01, 0.1, 1.0], non_negative=True)
    f.fit(X=X, y=y, model_names=names, per_model_error=None)
    coefs = f.coefficients()
    assert coefs is not None
    assert all(v >= -1e-10 for v in coefs.values())  # numeric tolerance
