# app/selection/aggregator_select.py
"""
Champion–Challenger selection for aggregation functionals.

Enhancements (2025-09-11)
-------------------------
- True holdout for tail selection:
  We now train each candidate functional on the OOF rows excluding the tail
  window (pre-tail), and evaluate "tail SMAPE" strictly on the held-out tail
  slice. This removes leakage where a candidate could previously be trained on
  the same tail rows it was evaluated on.

- Gap definition:
  The generalization gap is computed as (tail_smape - pre_tail_smape), which is
  the most faithful signal of holdout performance relative to in-sample
  (pre-tail) behavior.

- Ranking:
  Penalized score is primarily based on tail SMAPE, plus a complexity penalty,
  a half-weighted generalization gap, and a small tie-breaker term based on the
  tail residual variance. Candidates below the min_models_covered constraint are
  disqualified with a reason recorded on the score.

Additional hardening (2025-09-11)
---------------------------------
- Add a defensive alignment check and warning if len(oof_df) != X.shape[0].
  This guards against future mismatches between OOF arrays and the DataFrame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Any, Optional

import logging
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

logger = logging.getLogger(__name__)


@dataclass
class AggregatorSpec:
    """
    Declarative specification for an aggregation functional.

    Parameters
    ----------
    name : str
        One of ["SIMPLE_MEAN","INVERSE_ERROR","BLEND","RIDGE_STACKING",
        "RANDOM_TREES_STACKING","ONLINE_INVERSE_ERROR"].
    params : Dict[str, Any]
        Keyword arguments to construct the functional (e.g., {"alpha":0.5} for Blend).
    """

    name: str
    params: Dict[str, Any]


class AggregatorFactory:
    """
    Build an AggregationFunctional from a spec.

    Notes
    -----
    - Parameters falling back to reasonable defaults preserve the original behavior.
    - The ONLINE_INVERSE_ERROR variant is constructed in a neutral (fresh) state suitable
      for OOF-based evaluation; warm-starting is handled at the pipeline level where needed.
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
            return RidgeStackingFunctional(
                alphas=p.get("alphas", [0.1, 1.0, 10.0]),
                non_negative=bool(p.get("non_negative", False)),
            )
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

    Parameters
    ----------
    ratio_tol : float
        tail_smape <= pre_tail_smape * (1 + ratio_tol) OR else flag.
    abs_tol : float
        tail_smape - pre_tail_smape <= abs_tol OR else flag.
    min_tail_months : int
        Need at least this many months in the tail for guard to apply.
    complexity_penalty : float
        Scale factor multiplied by a simple complexity score of the functional.
    min_models_covered : float
        Minimum average fraction of models with finite predictions across tail rows (0..1).
        Set to 0.0 to disable the coverage constraint.
    tie_breaker_weight : float
        Tiny positive weight applied to tail residual variance to prefer more stable
        candidates when penalized scores otherwise tie.
    """

    ratio_tol: float = 0.35
    abs_tol: float = 0.05
    min_tail_months: int = 3
    complexity_penalty: float = 0.02  # 2 pts per unit complexity
    min_models_covered: float = 0.0
    tie_breaker_weight: float = 0.001


def _complexity_of(name: str) -> float:
    """
    A simple relative complexity heuristic for aggregation functionals.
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


def _safe_smape(a: np.ndarray, f: np.ndarray) -> float:
    """
    SMAPE with NaN-safety and zero-protection akin to app.core.metrics.smape.

    Parameters
    ----------
    a : np.ndarray
        Actual values.
    f : np.ndarray
        Forecast values.

    Returns
    -------
    float
        SMAPE in [0, +inf), NaN if no finite overlap.
    """
    a = a.astype(float)
    f = f.astype(float)
    mask = np.isfinite(a) & np.isfinite(f)
    if not np.any(mask):
        return float("nan")
    den = np.abs(a[mask]) + np.abs(f[mask]) + 1e-9
    return float(np.mean(2.0 * np.abs(f[mask] - a[mask]) / den))


@dataclass
class CandidateScore:
    """
    Scored results for a single candidate functional.
    """

    spec: AggregatorSpec
    oof_smape: float
    tail_smape: float
    generalization_gap: float
    complexity: float
    penalized_score: float
    flagged_overfit: bool
    tail_resid_var: float
    avg_model_coverage: float
    # Explicit disqualification reason (e.g., coverage) or None
    disqualified_reason: Optional[str] = None


@dataclass
class SelectionResult:
    """
    Result of Champion–Challenger selection: chosen champion and full leaderboard.
    """

    champion: AggregatorSpec
    leaderboard: List[CandidateScore]


class ChampionChallengerSelector:
    """
    Evaluate multiple aggregator candidates and choose a champion.

    Strategy (Holdout Tail)
    -----------------------
    - Split the OOF rows into pre-tail (train) and tail (holdout) using `tail_df`.
    - Fit each candidate on (X_pre, y_pre).
    - Compute:
        * pre-tail SMAPE on (X_pre, y_pre) — used to compute generalization gap,
        * tail SMAPE on tail_df — true holdout performance,
        * OOF SMAPE on the entire OOF for reference only.
    - Penalize complexity and half the generalization gap to derive a final score.
    - Enforce minimum model coverage in the tail window (optional).
    - Rank by (disqualified?, overfit flagged?, penalized_score asc).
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
        # Defensive alignment check
        n_arr = int(X.shape[0])
        n_df = int(len(oof_df)) if oof_df is not None else 0
        if oof_df is None or n_df != n_arr:
            logger.warning(
                "ChampionChallengerSelector: length mismatch between OOF arrays and oof_df "
                "(X.shape[0]=%d, len(oof_df)=%d). Proceeding best-effort.",
                n_arr,
                n_df,
            )

        scores: List[CandidateScore] = []

        # Prepare convenient frames for the full OOF block (reference evaluation).
        M_oof = pd.DataFrame(X, columns=model_names)

        tail_len = int(len(tail_df)) if tail_df is not None else 0
        n = int(X.shape[0])

        # Determine pre-tail train window (X_pre, y_pre)
        use_holdout = tail_len > 0 and n > tail_len
        pre_end = n - tail_len if use_holdout else n
        X_pre = (
            X[:pre_end, :] if pre_end > 0 else np.empty((0, X.shape[1]), dtype=float)
        )
        y_pre = y[:pre_end] if pre_end > 0 else np.empty((0,), dtype=float)
        M_pre = (
            pd.DataFrame(X_pre, columns=model_names)
            if pre_end > 0
            else pd.DataFrame(columns=model_names)
        )

        for spec in specs:
            # Construct the candidate functional
            func = AggregatorFactory.create(spec)

            # Fit on pre-tail (holdout the tail), or on all OOF rows if holdout not available
            func.fit(
                X_pre if use_holdout else X,
                y_pre if use_holdout else y,
                model_names,
                per_model_error,
            )

            # OOF SMAPE (reference only)
            ens_oof = func.aggregate(M_oof).values
            oof_s = _safe_smape(y, ens_oof)

            # Pre-tail SMAPE (for gap)
            if use_holdout and len(M_pre) > 0:
                ens_pre = func.aggregate(M_pre).values
                pre_tail_s = _safe_smape(y_pre, ens_pre)
            else:
                pre_tail_s = float("nan")

            # Tail SMAPE (true holdout) and stability/coverage diagnostics
            if use_holdout and tail_df is not None and not tail_df.empty:
                preds_tail = func.aggregate(tail_df[model_names]).values
                a_tail = tail_df["actual"].values
                mask = np.isfinite(preds_tail) & np.isfinite(a_tail)
                if np.any(mask):
                    tail_s = _safe_smape(a_tail[mask], preds_tail[mask])
                    tail_resid_var = float(np.nanvar(a_tail[mask] - preds_tail[mask]))
                else:
                    tail_s = float("nan")
                    tail_resid_var = float("nan")

                # Model coverage across tail rows
                M_tail = tail_df[model_names].to_numpy(dtype=float)
                per_row_cov = (
                    np.mean(np.isfinite(M_tail), axis=1)
                    if M_tail.size
                    else np.array([])
                )
                avg_cov = (
                    float(np.nanmean(per_row_cov)) if per_row_cov.size else float("nan")
                )
            else:
                tail_s = float("nan")
                tail_resid_var = float("nan")
                avg_cov = float("nan")

            # Gap and overfit flag (only when both sides are evaluable and tail is sufficient)
            gap = float("nan")
            flagged = False
            if (
                np.isfinite(tail_s)
                and np.isfinite(pre_tail_s)
                and (tail_len >= self.guard.min_tail_months)
            ):
                gap = max(0.0, tail_s - pre_tail_s)
                if (
                    tail_s > pre_tail_s * (1.0 + self.guard.ratio_tol)
                    and gap > self.guard.abs_tol
                ):
                    flagged = True

            # Complexity penalty and base score (tail preferred if available)
            cx = _complexity_of(spec.name)
            base_score = (
                tail_s
                if np.isfinite(tail_s)
                else (oof_s if np.isfinite(oof_s) else 1.0)
            )
            penalty = cx * self.guard.complexity_penalty
            penalized = base_score + penalty + (gap if np.isfinite(gap) else 0.0) * 0.5

            # Stability tie-breaker
            if np.isfinite(tail_resid_var):
                penalized += self.guard.tie_breaker_weight * tail_resid_var

            # Coverage constraint (optional) with explicit reason
            disq_reason: Optional[str] = None
            if (
                self.guard.min_models_covered > 0.0
                and np.isfinite(avg_cov)
                and avg_cov < self.guard.min_models_covered
            ):
                disq_reason = f"avg_coverage={avg_cov:.3f} < min_models_covered={self.guard.min_models_covered:.3f}"
                penalized = float("inf")

            scores.append(
                CandidateScore(
                    spec=spec,
                    oof_smape=oof_s,
                    tail_smape=tail_s,
                    generalization_gap=gap if np.isfinite(gap) else float("nan"),
                    complexity=cx,
                    penalized_score=penalized,
                    flagged_overfit=flagged,
                    tail_resid_var=tail_resid_var,
                    avg_model_coverage=avg_cov,
                    disqualified_reason=disq_reason,
                )
            )

        # Rank: disqualified first, then overfit flag, then penalized score
        ranked = sorted(
            scores,
            key=lambda s: (
                s.disqualified_reason is not None,
                s.flagged_overfit,
                s.penalized_score,
            ),
        )
        champion = ranked[0].spec
        return SelectionResult(champion=champion, leaderboard=ranked)
