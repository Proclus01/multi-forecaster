# app/storage/store.py
"""
ForecastStore: versioned storage for forecast runs, predictions, metrics, and state.

Local filesystem implementation (default). Files per run:
- meta.json            → run metadata (config digest, dataset fingerprint, as_of, etc.)
- predictions.parquet  → point forecasts + per-model + bounds (fallback CSV if parquet not available)
- state.pkl            → serialized ensemble state (aggregation functional + residuals pools)
- retro_metrics.json   → metrics computed retroactively vs actuals available now for a prior run
- oof_summary.json     → per-model error summary from cross-validation (if provided)

Auxiliary:
- LATEST               → text file containing latest run_id for a series/year
- metrics_history.parquet (or CSV) → cumulative history of retro metrics per run

SECURITY WARNING
----------------
state.pkl is a Python pickle intended to be read by this application only.
Never load pickles from untrusted sources. If you need a portable artifact,
use the CSV/Parquet/JSON outputs instead.

Auditability
------------
The pipeline writes relevant configuration (including 'residual_ci_error_mode')
to meta.json. Use meta.json as the source of truth when inspecting the semantics
of stored residual pools and CIs across runs.

Enhancement (2025-09-11)
------------------------
- Writing the LATEST marker is now atomic (temp file + os.replace), with a tiny
  retry loop to improve safety under concurrent writers (e.g., parallel runs
  targeting the same series/year directory on shared storage).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from joblib import dump, load


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _to_json(obj: Dict, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True))


def _from_json(path: Path) -> Dict:
    return json.loads(path.read_text())


def _fingerprint_df(df: pd.DataFrame) -> str:
    """
    Create a stable content hash for a tidy ds,y DataFrame.
    """
    view = (
        df[["ds", "y"]]
        .copy()
        .astype({"ds": "datetime64[ns]", "y": "float64"})
        .sort_values("ds")
    )
    # Serialize to bytes in a stable way
    buf = view.assign(ds=view["ds"].view("int64")).to_csv(index=False).encode("utf-8")
    return hashlib.sha256(buf).hexdigest()


@dataclass
class ForecastStore:
    base_dir: Path

    def __init__(self, base_dir: str | Path = "forecasts"):
        self.base_dir = Path(base_dir)

    # ---------- Paths ----------
    def _series_year_dir(self, series_id: str, year: int) -> Path:
        return self.base_dir / series_id / str(year)

    def _runs_dir(self, series_id: str, year: int) -> Path:
        return self._series_year_dir(series_id, year) / "runs"

    def run_dir(self, series_id: str, year: int, run_id: str) -> Path:
        return self._runs_dir(series_id, year) / run_id

    def latest_path(self, series_id: str, year: int) -> Path:
        return self._series_year_dir(series_id, year) / "LATEST"

    def metrics_history_path(self, series_id: str, year: int) -> Path:
        return self._series_year_dir(series_id, year) / "metrics_history.parquet"

    # ---------- Run IDs ----------
    @staticmethod
    def new_run_id() -> str:
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        return f"{ts}_{uuid.uuid4().hex[:8]}"

    # ---------- Save ----------
    def save_run(
        self,
        *,
        series_id: str,
        year: int,
        run_id: str,
        meta: Dict,
        predictions: pd.DataFrame,
        state_obj: Dict,
        oof_summary: Optional[Dict] = None,
    ) -> Path:
        rdir = self.run_dir(series_id, year, run_id)
        _ensure_dir(rdir)

        # meta.json
        meta_obj = dict(meta)
        meta_obj["run_id"] = run_id
        meta_obj["saved_at"] = _now_iso()
        _to_json(meta_obj, rdir / "meta.json")

        # predictions
        self._write_table(
            predictions, rdir / "predictions.parquet", rdir / "predictions.csv"
        )

        # state.pkl
        dump(state_obj, rdir / "state.pkl")

        # oof
        if oof_summary:
            _to_json(oof_summary, rdir / "oof_summary.json")

        # Update LATEST atomically
        latest = self.latest_path(series_id, year)
        _ensure_dir(latest.parent)
        self._atomic_write_text(latest, run_id + "\n")

        return rdir

    def _atomic_write_text(
        self, path: Path, text: str, retries: int = 3, backoff: float = 0.02
    ) -> None:
        """
        Atomically write text to `path` using a temp file and os.replace.

        Parameters
        ----------
        path : Path
            Destination file path.
        text : str
            File content to write.
        retries : int
            Number of retries for os.replace under transient errors.
        backoff : float
            Seconds to sleep between retries.

        Notes
        -----
        - os.replace is atomic on POSIX and Windows NTFS.
        - The temp file is created in the same directory to ensure atomicity.
        """
        tmp_path = path.with_suffix(path.suffix + f".tmp.{uuid.uuid4().hex}")
        try:
            tmp_path.write_text(text, encoding="utf-8")
            attempts = 0
            while True:
                try:
                    os.replace(str(tmp_path), str(path))
                    break
                except Exception:
                    attempts += 1
                    if attempts > retries:
                        # Fall back to non-atomic write as a last resort
                        path.write_text(text, encoding="utf-8")
                        break
                    time.sleep(backoff)
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass

    def _write_table(
        self, df: pd.DataFrame, parquet_path: Path, csv_path: Path
    ) -> None:
        try:
            df.to_parquet(parquet_path, index=True)
        except Exception:
            df.to_csv(csv_path, index=True)

    def _read_table(self, dir_path: Path, base_name: str) -> Optional[pd.DataFrame]:
        pq = dir_path / f"{base_name}.parquet"
        if pq.exists():
            try:
                return pd.read_parquet(pq)
            except Exception:
                pass
        csv = dir_path / f"{base_name}.csv"
        if csv.exists():
            try:
                return pd.read_csv(csv, parse_dates=["ds"]).set_index("ds")
            except Exception:
                pass
        return None

    # ---------- Query ----------
    def list_runs(self, series_id: str, year: int) -> List[str]:
        rdir = self._runs_dir(series_id, year)
        if not rdir.exists():
            return []
        return sorted([p.name for p in rdir.iterdir() if p.is_dir()])

    def get_latest(self, series_id: str, year: int) -> Optional[str]:
        latest = self.latest_path(series_id, year)
        if latest.exists():
            return latest.read_text().strip()
        runs = self.list_runs(series_id, year)
        return runs[-1] if runs else None

    def load_predictions(
        self, series_id: str, year: int, run_id: str
    ) -> Optional[pd.DataFrame]:
        rdir = self.run_dir(series_id, year, run_id)
        df = self._read_table(rdir, "predictions")
        return df

    def load_state(
        self, series_id: str, year: int, run_id: Optional[str] = None
    ) -> Optional[Dict]:
        rid = run_id or self.get_latest(series_id, year)
        if not rid:
            return None
        p = self.run_dir(series_id, year, rid) / "state.pkl"
        if not p.exists():
            return None
        try:
            return load(p)
        except Exception:
            return None

    def save_retro_metrics(
        self, series_id: str, year: int, run_id: str, retro_metrics: Dict
    ) -> None:
        """
        Persist retro metrics:
        - Write as JSON under the evaluated run's directory
        - Append a row to metrics history with identifiers and timestamp
        """
        rdir = self.run_dir(series_id, year, run_id)
        _to_json(retro_metrics, rdir / "retro_metrics.json")

        # Append to metrics history with identifiers
        hist_pq = self.metrics_history_path(series_id, year)
        row = pd.DataFrame(
            [
                {
                    "series_id": series_id,
                    "year": year,
                    "run_id_evaluated": retro_metrics.get("run_id_evaluated", run_id),
                    "saved_at": _now_iso(),
                    **retro_metrics,
                }
            ]
        )
        try:
            if hist_pq.exists():
                hist = pd.read_parquet(hist_pq)
                hist = pd.concat([hist, row], ignore_index=True)
                hist.to_parquet(hist_pq, index=False)
            else:
                _ensure_dir(hist_pq.parent)
                row.to_parquet(hist_pq, index=False)
        except Exception:
            # CSV fallback
            csv = hist_pq.with_suffix(".csv")
            if csv.exists():
                hist = pd.read_csv(csv)
                hist = pd.concat([hist, row], ignore_index=True)
                hist.to_csv(csv, index=False)
            else:
                _ensure_dir(csv.parent)
                row.to_csv(csv, index=False)

    # ---------- Helpers for meta ----------
    @staticmethod
    def build_meta(
        *,
        series_id: str,
        year: int,
        as_of: Optional[str],
        config: Dict,
        dataset_fingerprint: str,
        training_years: List[int],
        model_names: List[str],
        git_commit: Optional[str] = None,
    ) -> Dict:
        return {
            "series_id": series_id,
            "year": year,
            "as_of": as_of or _now_iso(),
            "config": config,
            "dataset_fingerprint": dataset_fingerprint,
            "training_years": training_years,
            "model_names": model_names,
            "git_commit": git_commit,
        }

    @staticmethod
    def dataset_fingerprint_from_tidy(df: pd.DataFrame) -> str:
        return _fingerprint_df(df)

    # ---------- Convenience ----------
    def load_latest_bundle(
        self, series_id: str, year: int
    ) -> Tuple[Optional[str], Optional[pd.DataFrame], Optional[Dict]]:
        """
        Convenience: return (run_id, predictions_df, state_dict) for the latest run,
        or (None, None, None) if nothing exists.
        """
        rid = self.get_latest(series_id, year)
        if not rid:
            return None, None, None
        return (
            rid,
            self.load_predictions(series_id, year, rid),
            self.load_state(series_id, year, rid),
        )
