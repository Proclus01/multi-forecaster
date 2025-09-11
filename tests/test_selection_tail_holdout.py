"""
Ensure Champion–Challenger trains candidates on pre‑tail rows and evaluates on the held‑out tail.
We monkeypatch AggregatorFactory.create to return a spy functional that records how many
rows it was fitted on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.selection.aggregator_select import (
    AggregatorSpec,
    AggregatorFactory,
    ChampionChallengerSelector,
    OverfitGuard,
)


class _SpyFunctional:
    """
    Minimal AggregationFunctional-like object that records fit(X) length.
    Aggregate returns row-wise mean to keep behavior simple/deterministic.
    """

    def __init__(self):
        self._fit_n = None
        self._model_names = None

    def fit(self, X, y, model_names, per_model_error=None):
        self._fit_n = int(len(X))
        self._model_names = list(model_names)
        return self

    def aggregate(self, M: pd.DataFrame) -> pd.Series:
        return M.mean(axis=1, skipna=True)

    def get_name(self) -> str:
        return "SpyFunctional"

    def coefficients(self):
        return None


def test_selector_trains_on_pretail(monkeypatch):
    rng = np.random.RandomState(123)
    n = 12
    k = 3
    tail_len = 4

    # Synthesize OOF arrays
    y = rng.uniform(80, 120, size=n)
    X = np.vstack(
        [
            y + rng.normal(0, 3, size=n),  # M1
            y + rng.normal(0, 6, size=n),  # M2
            y + rng.normal(0, 10, size=n),  # M3
        ]
    ).T
    model_names = ["M1", "M2", "M3"]
    per_model_error = {"M1": 0.1, "M2": 0.2, "M3": 0.3}

    # Build oof_df and tail_df for last tail_len rows
    idx = pd.date_range("2020-01-01", periods=n, freq="MS")
    oof_df = pd.DataFrame(X, columns=model_names, index=idx)
    oof_df["actual"] = y
    tail_df = oof_df.iloc[-tail_len:]

    created: list[_SpyFunctional] = []

    def _patched_create(spec: AggregatorSpec):
        f = _SpyFunctional()
        created.append(f)
        return f

    monkeypatch.setattr(AggregatorFactory, "create", staticmethod(_patched_create))

    selector = ChampionChallengerSelector(
        OverfitGuard(
            ratio_tol=0.5, abs_tol=0.2, min_tail_months=3, complexity_penalty=0.01
        )
    )
    specs = [AggregatorSpec(name="ANY", params={})]
    sel = selector.select(
        specs=specs,
        X=X,
        y=y,
        model_names=model_names,
        per_model_error=per_model_error,
        oof_df=oof_df,
        tail_df=tail_df,
    )

    # We created exactly one functional and it must have been fit on pre-tail rows only
    assert len(created) == 1
    spy = created[0]
    assert spy._fit_n == n - tail_len
    assert sel.champion.name == "ANY"
