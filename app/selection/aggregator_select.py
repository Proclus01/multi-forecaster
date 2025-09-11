# app/selection/aggregator_select.py
"""
Champion–Challenger selection for aggregation functionals.

We evaluate multiple AggregationFunctional candidates using:
  - OOF predictions (all folds) to get an in-sample proxy error (SMAPE)
  - A trailing validation window L (the last L known months = "tail") to estimate generalization
  - Overfit guard: reject/penalize candidates with large generalization gaps
  - Complexity penalty: prefer simpler aggregators when scores are close

Outputs:
  - Champion spec and an ordered leaderboard with metrics and flags
  - Ready-to-use fitted champion functional

Assumptions
-----------
- OOFBundle includes:
    X: (n_samples x n_models)
    y: (n_samples,)
    oof_df: DataFrame with index 'ds' and columns per-model predictions + 'actual'
- tail_df: slice of oof_df for the last L months available (chronological order)

Fixes
-----
- Removed inner imports in AggregatorFactory.create (BLEND case) that
  shadowed already-imported names and triggered UnboundLocalError.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Any
import numpy as np
import pandas as pd

from ..core.aggregation import (
    AggregationFunctional,
    SimpleMeanFunctional,
    InverseErrorWeightsFunctional,
    BlendFunctional,
    RidgeStackingFunctional,
    RandomTreesStackingFunctional,
)
from ..core.online_weights import OnlineInverseErrorWeightsFunctional


@dataclass
class AggregatorSpec:
    """
    Declarative specification for an aggregation functional.
    name: one of ["SIMPLE_MEAN","INVERSE_ERROR","BLEND","RIDGE_STACKING","RANDOM_TREES_STACKING","ONLINE_INVERSE_ERROR"]
    params: dict of keyword args to construct the functional (e.g. {"alpha":0.5} for Blend)
    """

    name: str
    params: Dict[str, Any]


class AggregatorFactory:
    """
    Build an AggregationFunctional from a spec.
    """

    @staticmethod
    def create(spec: AggregatorSpec) -> AggregationFunctional:
        n = spec.name.upper()
        p = dict(spec.params or {})
        if n == "SIMPLE_MEAN":
            return SimpleMeanFunctional()
        if n == "INVERSE_ERROR":
            return InverseErrorWeightsFunctional(eps=float(p.get("eps", 1e-9)))
        if n == "BLEND":
            # Default blend = InverseError + SimpleMean; only alpha exposed here.
            A = InverseErrorWeightsFunctional(eps=float(p.get("eps", 1e-9)))
            B = SimpleMeanFunctional()
            alpha = float(p.get("alpha", 0.5))
            return BlendFunctional(A=A, B=B, alpha=alpha)
        if n == "RIDGE_STACKING":
            return RidgeStackingFunctional(alphas=p.get("alphas", [0.1, 1.0, 10.0]))
        if n == "RANDOM_TREES_STACKING":
            return RandomTreesStackingFunctional(
                n_estimators=int(p.get("n_estimators", 200)),
                max_depth=p.get("max_depth", None),
                random_state=int(p.get("random_state", 42)),
                min_samples_leaf=int(p.get("min_samples_leaf", 2)),
            )
        if n == "ONLINE_INVERSE_ERROR":
            return OnlineInverseErrorWeightsFunctional(
                eps=float(p.get("eps", 1e-9)),
                decay=float(p.get("decay", 0.8)),
            )
        raise ValueError(f"Unknown aggregator name: {spec.name}")


@dataclass
class OverfitGuard:
    """
    Guardrails to detect/penalize overfitting.

    ratio_tol: tail_smape <= oof_smape * (1 + ratio_tol) OR else flag
    abs_tol  : tail_smape - oof_smape <= abs_tol OR else flag
    min_tail_months: need at least this many months in the tail for guard to apply
    complexity_penalty: scale factor multiplied by complexity score
    """

    ratio_tol: float = 0.35
    abs_tol: float = 0.05
    min_tail_months: int = 3
    complexity_penalty: float = 0.02  # 2 pts per unit complexity


def _complexity_of(name: str) -> float:
    """
    A simple relative complexity heuristic.
    """
    n = name.upper()
    if n in ("SIMPLE_MEAN", "INVERSE_ERROR"):
        return 0.5
    if n == "ONLINE_INVERSE_ERROR":
        return 0.8
    if n == "BLEND":
        return 1.0
    if n == "RIDGE_STACKING":
        return 1.5
    if n == "RANDOM_TREES_STACKING":
        return 2.0
    return 1.0


def _smape(a: np.ndarray, f: np.ndarray, eps: float = 1e-9) -> float:
    den = np.abs(a) + np.abs(f) + eps
    return float(np.mean(2.0 * np.abs(f - a) / den))


@dataclass
class CandidateScore:
    spec: AggregatorSpec
    oof_smape: float
    tail_smape: float
    generalization_gap: float
    complexity: float
    penalized_score: float
    flagged_overfit: bool


@dataclass
class SelectionResult:
    champion: AggregatorSpec
    leaderboard: List[CandidateScore]


class ChampionChallengerSelector:
    """
    Evaluate multiple aggregator candidates and choose a champion.

    Strategy
    --------
    - Fit each candidate on OOF (X,y)
    - Compute OOF SMAPE (functional on X)
    - Compute tail SMAPE using oof_df restricted to last L months (tail_df)
    - Penalize complexity and overfit gap to get a final score
    - Pick lowest penalized_score as champion; retain full leaderboard
    """

    def __init__(self, guard: OverfitGuard):
        self.guard = guard

    def select(
        self,
        *,
        specs: List[AggregatorSpec],
        X: np.ndarray,
        y: np.ndarray,
        model_names: List[str],
        per_model_error: Dict[str, float],
        oof_df: pd.DataFrame,
        tail_df: pd.DataFrame,
    ) -> SelectionResult:
        scores: List[CandidateScore] = []

        # Prepare convenient frames
        M_oof = pd.DataFrame(X, columns=model_names)

        for spec in specs:
            func = AggregatorFactory.create(spec)
            func.fit(X, y, model_names, per_model_error)

            # OOF SMAPE
            ens_oof = func.aggregate(M_oof).values
            oof_s = _safe_smape(y, ens_oof)

            # Tail SMAPE (last-L known months)
            if tail_df is not None and not tail_df.empty:
                preds_tail = func.aggregate(tail_df[model_names]).values
                a_tail = tail_df["actual"].values
                mask = np.isfinite(preds_tail) & np.isfinite(a_tail)
                if np.any(mask):
                    tail_s = _smape(a_tail[mask], preds_tail[mask])
                else:
                    tail_s = float("nan")
            else:
                tail_s = float("nan")

            # Gap and overfit flag
            gap = float("nan")
            flagged = False
            if (
                np.isfinite(oof_s)
                and np.isfinite(tail_s)
                and len(tail_df) >= self.guard.min_tail_months
            ):
                gap = max(0.0, tail_s - oof_s)
                if (
                    tail_s > oof_s * (1.0 + self.guard.ratio_tol)
                    and gap > self.guard.abs_tol
                ):
                    flagged = True

            # Complexity penalty
            cx = _complexity_of(spec.name)
            penalty = cx * self.guard.complexity_penalty
            penalized = (
                (
                    tail_s
                    if np.isfinite(tail_s)
                    else (oof_s if np.isfinite(oof_s) else 1.0)
                )
                + penalty
                + (gap if np.isfinite(gap) else 0.0) * 0.5  # half-weight the raw gap
            )

            scores.append(
                CandidateScore(
                    spec=spec,
                    oof_smape=oof_s,
                    tail_smape=tail_s,
                    generalization_gap=gap if np.isfinite(gap) else float("nan"),
                    complexity=cx,
                    penalized_score=penalized,
                    flagged_overfit=flagged,
                )
            )

        # Rank: primary by penalized score; if all flagged, still pick the best penalized
        ranked = sorted(scores, key=lambda s: (s.flagged_overfit, s.penalized_score))
        champion = ranked[0].spec
        return SelectionResult(champion=champion, leaderboard=ranked)


def _safe_smape(a: np.ndarray, f: np.ndarray) -> float:
    a = a.astype(float)
    f = f.astype(float)
    mask = np.isfinite(a) & np.isfinite(f)
    if not np.any(mask):
        return float("nan")
    den = np.abs(a[mask]) + np.abs(f[mask]) + 1e-9
    return float(np.mean(2.0 * np.abs(f[mask] - a[mask]) / den))
