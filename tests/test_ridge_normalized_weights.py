# tests/test_ridge_normalized_weights.py
"""
Tests for RidgeStackingFunctional.normalized_weights helper:
- 'abs' mode: non-negative, sums to 1
- 'softmax' mode: non-negative, sums to 1
- When non_negative=True (NNLS path, SciPy available), 'abs' equals normalized coefficients.
"""

import numpy as np

from app.core.aggregation import RidgeStackingFunctional, nnls


def test_ridge_normalized_weights_abs_and_softmax():
    rng = np.random.RandomState(5)
    n = 80
    # Create mildly correlated model predictions
    A = rng.normal(100, 10, size=n)
    B = 0.6 * A + rng.normal(0, 8, size=n)
    C = rng.normal(90, 12, size=n)
    y = 1.2 * A - 0.7 * B + 0.3 * C + rng.normal(0, 3, size=n)

    X = np.vstack([A, B, C]).T
    names = ["A", "B", "C"]
    f = RidgeStackingFunctional(alphas=[0.1, 1.0, 10.0], non_negative=False)
    f.fit(X=X, y=y, model_names=names, per_model_error=None)
    w_abs = f.normalized_weights("abs")
    w_smx = f.normalized_weights("softmax")

    assert w_abs is not None and w_smx is not None
    assert set(w_abs.keys()) == set(names)
    assert set(w_smx.keys()) == set(names)
    # Non-negative and normalized
    assert all(v >= 0.0 for v in w_abs.values())
    assert abs(sum(w_abs.values()) - 1.0) < 1e-9
    assert all(v >= 0.0 for v in w_smx.values())
    assert abs(sum(w_smx.values()) - 1.0) < 1e-9


def test_ridge_nnls_normalized_matches_coeffs_when_available():
    if nnls is None:
        return  # skip gracefully if SciPy not present
    rng = np.random.RandomState(17)
    n = 60
    A = rng.uniform(10, 20, size=n)
    B = rng.uniform(5, 15, size=n)
    C = rng.uniform(1, 3, size=n)
    # Construct target as a positive combo with noise
    y = 0.2 * A + 0.5 * B + 0.3 * C + rng.normal(0, 0.5, size=n)
    X = np.vstack([A, B, C]).T
    names = ["A", "B", "C"]
    f = RidgeStackingFunctional(alphas=[0.01, 0.1, 1.0], non_negative=True)
    f.fit(X=X, y=y, model_names=names, per_model_error=None)
    coefs = f.coefficients()
    w_abs = f.normalized_weights("abs")
    assert coefs is not None and w_abs is not None
    tot = sum(coefs.values())
    # Normalize coefficients to sum 1 (they should already be non-negative)
    if tot <= 0:
        # degenerate case, but normalized_weights would have returned None; assert not reached
        assert False
    norm = {k: v / tot for k, v in coefs.items()}
    for k in names:
        assert abs(norm[k] - w_abs[k]) < 1e-6
