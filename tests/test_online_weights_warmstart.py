# tests/test_online_weights_warmstart.py
import numpy as np
from app.core.online_weights import OnlineInverseErrorWeightsFunctional


def test_online_inverse_error_warmstart_roundtrip():
    names = ["A", "B"]
    f = OnlineInverseErrorWeightsFunctional(decay=0.8).fit(
        X=np.zeros((5, 2)),
        y=np.zeros(5),
        model_names=names,
        per_model_error={"A": 0.1, "B": 0.2},
    )
    state = f.get_state()
    g = OnlineInverseErrorWeightsFunctional.from_state(state)
    assert g.coefficients() == f.coefficients()
