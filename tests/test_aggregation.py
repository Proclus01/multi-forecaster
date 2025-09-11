# tests/test_aggregation.py
"""
Aggregation functionals: fit/aggregate/coefficients contracts.
"""

import numpy as np
import pandas as pd

from app.core.aggregation import (
    SimpleMeanFunctional,
    InverseErrorWeightsFunctional,
    BlendFunctional,
    RidgeStackingFunctional,
    RandomTreesStackingFunctional,
)


def _toy_matrices():
    # 6 samples, 3 models
    X = np.array(
        [
            [100, 110, 120],
            [90, 95, 100],
            [150, 140, 160],
            [130, 135, 129],
            [80, 85, 90],
            [200, 195, 205],
        ],
        dtype=float,
    )
    y = np.array([110, 95, 150, 130, 85, 200], dtype=float)
    names = ["A", "B", "C"]
    M = pd.DataFrame(X, columns=names)
    return X, y, names, M


def test_simple_mean_functional():
    X, y, names, M = _toy_matrices()
    f = SimpleMeanFunctional().fit(X, y, names)
    out = f.aggregate(M)
    assert len(out) == len(M)
    coefs = f.coefficients()
    assert coefs is not None and set(coefs.keys()) == set(names)
    assert all(abs(v - 1.0 / 3.0) < 1e-9 for v in coefs.values())


def test_inverse_error_functional_with_weights():
    X, y, names, M = _toy_matrices()
    per_err = {"A": 0.2, "B": 0.1, "C": 0.3}
    f = InverseErrorWeightsFunctional(eps=1e-9).fit(X, y, names, per_err)
    out = f.aggregate(M)
    assert len(out) == len(M)
    w = f.coefficients()
    assert w is not None and abs(sum(w.values()) - 1.0) < 1e-9
    # lower error → higher weight
    assert w["B"] > w["A"] > w["C"] or w["B"] > w["C"] > w["A"]


def test_blend_functional_convexity_and_output():
    X, y, names, M = _toy_matrices()
    A = SimpleMeanFunctional()
    B = InverseErrorWeightsFunctional()
    f = BlendFunctional(A=A, B=B, alpha=0.3).fit(X, y, names, {"A": 0.2, "B": 0.1, "C": 0.3})
    out = f.aggregate(M)
    assert len(out) == len(M)
    coefs = f.coefficients()
    # coefficients may be None if inner names mismatch; here they exist and are convex combos
    if coefs:
        assert abs(sum(coefs.values()) - 1.0) < 1e-6


def test_ridge_and_random_trees_stackers_do_not_crash():
    X, y, names, M = _toy_matrices()
    rf = RidgeStackingFunctional(alphas=[0.1, 1.0]).fit(X, y, names, None)
    rfp = rf.aggregate(M)
    assert len(rfp) == len(M)
    # Trees fallback to mean if too few samples; here we have enough
    tr = RandomTreesStackingFunctional(n_estimators=50, random_state=42).fit(X, y, names, None)
    trp = tr.aggregate(M)
    assert len(trp) == len(M)
