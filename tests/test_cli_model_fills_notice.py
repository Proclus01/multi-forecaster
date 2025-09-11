# tests/test_cli_model_fills_notice.py
"""
Test: CLI notice for --full-year-model-fills model option.

Purpose
-------
- The CLI accepts '--full-year-model-fills model' for forward compatibility, but the
  current implementation treats it as 'blank'. The CLI should print an informative
  one-time note to stdout/stderr when 'model' is used to prevent user confusion.
- This test invokes the CLI with the 'model' fill setting and asserts that the
  explanatory note is present in the output.

Notes
-----
- The test will fail until main.py is updated to emit the note when the 'model'
  option is provided.
"""

from __future__ import annotations

import pandas as pd
from subprocess import run, PIPE


def test_cli_full_year_model_fills_emits_notice(tmp_path):
    # Minimal 24-month history
    idx = pd.date_range("2023-01-01", periods=24, freq="MS")
    y = [100 + (i % 12) for i in range(len(idx))]
    df = pd.DataFrame({"ds": idx, "y": y})
    csv_path = tmp_path / "s.csv"
    df.to_csv(csv_path, index=False)

    outdir = tmp_path / "out"
    outdir.mkdir(parents=True, exist_ok=True)

    # Run CLI with the forward-compatible option
    proc = run(
        [
            "python",
            "-m",
            "main",
            "csv",
            str(csv_path),
            "--year",
            "2025",
            "--id",
            "ModelFillNotice",
            "--save-dir",
            str(outdir),
            "--no-excel",
            "--full-year-output",
            "--full-year-model-fills",
            "model",
        ],
        stdout=PIPE,
        stderr=PIPE,
        text=True,
    )

    assert proc.returncode == 0, proc.stderr
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")

    # Expect an explanatory note in the output (exact wording may vary; check key phrases)
    assert "full-year-model-fills" in combined.lower()
    assert "model" in combined.lower()
    assert (
        "treated as blank" in combined.lower()
        or "forward compatibility" in combined.lower()
    )
