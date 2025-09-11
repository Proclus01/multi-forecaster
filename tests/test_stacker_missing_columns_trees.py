# tests/test_stacker_missing_columns_trees.py
"""
Ensure RandomTreesStackingFunctional adds and imputes missing trained model columns at inference
and does not fall back to a simple row-wise mean when the model is fitted.

This mirrors the Ridge test in test_stacker_missing_columns.py but exercises the tree stacker path.
"""

import numpy as np
import pandas as pd

from app.core.aggregation import RandomTreesStackingFunctional


def test_trees_stacker_imputes_missing_columns_not_row_mean():
    # Train on three models A,B,C with a deterministic target y = 2A + 3B + 5C (no noise)
    rng = np.random.RandomState(13)
    n = 200
    A = rng.uniform(10, 20, size=n)
    B = rng.uniform(5, 15, size=n)
    C = rng.uniform(1, 3, size=n)
    y = 2 * A + 3 * B + 5 * C

    X = np.vstack([A, B, C]).T
    names = ["A", "B", "C"]
    f = RandomTreesStackingFunctional(
        n_estimators=200, random_state=42, min_samples_leaf=2
    )
    f.fit(X=X, y=y, model_names=names, per_model_error=None)

    # Inference frame missing column "C" entirely
    M = pd.DataFrame({"A": [12.0, 18.0], "B": [8.0, 9.5]})
    preds = f.aggregate(M)

    # Imputation diagnostics: missing column should be added; some cells imputed
    stats = f._last_imputation_stats
    assert stats is not None
    assert stats["missing_columns_added"] >= 1.0
    assert stats["pct_cells_imputed"] > 0.0

    # Row-wise mean fallback would be (A+B)/2; model prediction should differ substantially
    row_means = M.mean(axis=1)
    assert float(np.max(np.abs(preds.values - row_means.values))) > 1.0
