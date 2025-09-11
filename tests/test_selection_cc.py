# tests/test_selection_cc.py
"""
Champion–Challenger selection signals:
- Uses OOF bundle to compute tail vs OOF SMAPE
- Applies complexity penalty and selects a consistent champion
"""

import numpy as np
import pandas as pd

from app.selection.aggregator_select import (
    AggregatorSpec,
    AggregatorFactory,
    ChampionChallengerSelector,
    OverfitGuard,
)


def test_champion_challenger_simple_flow():
    # Toy OOF: three models, 12 samples
    rng = np.random.RandomState(7)
    y = rng.uniform(80, 120, size=12)
    X = np.vstack([
        y + rng.normal(0, 3, size=12),  # M1: best
        y + rng.normal(0, 6, size=12),  # M2: okay
        y + rng.normal(0, 10, size=12), # M3: worst
    ]).T
    model_names = ["M1", "M2", "M3"]
    per_model_error = {"M1": 0.10, "M2": 0.15, "M3": 0.25}

    # Construct oof_df and tail_df (last 4 rows)
    idx = pd.date_range("2020-01-01", periods=12, freq="MS")
    oof_df = pd.DataFrame(X, columns=model_names, index=idx)
    oof_df["actual"] = y
    tail_df = oof_df.iloc[-4:]

    specs = [
        AggregatorSpec(name="SIMPLE_MEAN", params={}),
        AggregatorSpec(name="INVERSE_ERROR", params={"eps": 1e-9}),
        AggregatorSpec(name="RIDGE_STACKING", params={"alphas": [0.1, 1.0]}),
        AggregatorSpec(name="RANDOM_TREES_STACKING", params={"n_estimators": 50}),
        AggregatorSpec(name="BLEND", params={"alpha": 0.5, "eps": 1e-9}),
        AggregatorSpec(name="ONLINE_INVERSE_ERROR", params={"eps": 1e-9, "decay": 0.8}),
    ]
    selector = ChampionChallengerSelector(
        OverfitGuard(ratio_tol=0.5, abs_tol=0.2, min_tail_months=3, complexity_penalty=0.01)
    )
    sel = selector.select(
        specs=specs,
        X=X,
        y=y,
        model_names=model_names,
        per_model_error=per_model_error,
        oof_df=oof_df,
        tail_df=tail_df,
    )
    assert sel.champion.name in {s.name for s in specs}
    assert len(sel.leaderboard) == len(specs)
    # ensure factory creates the champion functional without error
    func = AggregatorFactory.create(sel.champion)
    assert func.get_name() != ""
