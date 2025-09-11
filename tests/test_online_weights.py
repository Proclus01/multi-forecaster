# tests/test_online_weights.py
"""
OnlineInverseErrorWeightsFunctional behavior:
- Seeds from per_model_error
- Updates with new actuals/preds
- Produces convex normalized weights
"""

import numpy as np
import pandas as pd

from app.core.online_weights import OnlineInverseErrorWeightsFunctional


def test_online_inverse_error_update_and_weights():
    names = ["A", "B", "C"]
    # Seed errors: A best, C worst
    seed_err = {"A": 0.1, "B": 0.2, "C": 0.4}
    f = OnlineInverseErrorWeightsFunctional(eps=1e-9, decay=0.7)
    f.fit(X=np.zeros((10, 3)), y=np.zeros(10), model_names=names, per_model_error=seed_err)

    # Initial weights reflect inverse error
    w0 = f.coefficients()
    assert w0 is not None and abs(sum(w0.values()) - 1.0) < 1e-9
    assert w0["A"] > w0["B"] > w0["C"]

    # Provide a batch where B performs best
    idx = pd.date_range("2025-01-01", periods=4, freq="MS")
    actuals = pd.Series([100, 110, 90, 120], index=idx, dtype=float)
    preds = pd.DataFrame(
        {
            "A": [98, 112, 95, 118],
            "B": [100, 110, 90, 120],   # perfect
            "C": [110, 95, 105, 130],
        },
        index=idx,
        dtype=float,
    )
    f.update(actuals=actuals, preds=preds)
    w1 = f.coefficients()
    # weights remain normalized and B increases relatively
    assert w1 is not None and abs(sum(w1.values()) - 1.0) < 1e-9
    assert w1["B"] > w0["B"]
