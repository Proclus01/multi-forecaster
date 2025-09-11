# tests/test_cli_csv_smoke.py
import pandas as pd
from subprocess import run, PIPE


def test_cli_csv_smoke(tmp_path):
    # Minimal 2-year monthly series
    idx = pd.date_range("2023-01-01", periods=24, freq="MS")
    y = [100 + (i % 12) for i in range(len(idx))]
    df = pd.DataFrame({"ds": idx, "y": y})
    csv_path = tmp_path / "s.csv"
    df.to_csv(csv_path, index=False)
    outdir = tmp_path / "out"
    outdir.mkdir(parents=True, exist_ok=True)

    # Run CLI with --no-excel to exercise flag parsing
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
            "SeriesA",
            "--save-dir",
            str(outdir),
            "--no-excel",
        ],
        stdout=PIPE,
        stderr=PIPE,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
