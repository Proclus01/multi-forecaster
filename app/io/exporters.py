# app/io/exporters.py
"""
Writers/exporters for forecast artifacts (Excel workbook).

Enhancements
------------
- base_dir: new parameter to place the workbook under the chosen output root
  (e.g., save_dir from the pipeline). Defaults to "forecasts" for backward compatibility.
- Optional 'notes' block appended below the annual summary (e.g., champion/leaderboard).
- Freeze panes (header row + first column) for better UX.
- Autosize columns based on content.

Notes (2025-09-11)
------------------
- This writer is agnostic to "full-year" vs "missing-only" content. The pipeline
  selects which DataFrames to pass (full-year or missing-only). The writer simply
  renders what it receives.
- The 'notes' field may contain multiple lines; each is appended as a separate row.
- Values are coerced to float for numeric fields; downstream Excel may display
  'nan' strings for missing values. If you prefer blanks, customize here by
  replacing float(np.nan) with "" for presentation-only changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as XLImage


@dataclass
class ExcelResultsWriter:
    """
    Writes or appends a worksheet per series into <base_dir>/<year>_results.xlsx.

    Parameters
    ----------
    forecast_year : int
        Year used to determine workbook path naming convention.
    base_dir : str
        Root directory for the workbook. Defaults to "forecasts" to preserve
        legacy behavior. The pipeline should pass its save_dir here so all
        artifacts live under a single root.
    """

    forecast_year: int
    base_dir: str = "forecasts"

    def write(
        self,
        sheet_name: str,
        header: List[str],
        df_fc: pd.DataFrame,
        df_lo: pd.DataFrame,
        df_hi: pd.DataFrame,
        model_cols: List[str],
        annual: float,
        annual_l: float,
        annual_h: float,
        plot_file: str,
        notes: Optional[str] = None,
    ) -> None:
        """
        Write or overwrite a worksheet with the forecast results.

        Parameters
        ----------
        sheet_name : str
            Desired sheet name (will be truncated/deduped to satisfy Excel's 31-char limit).
        header : List[str]
            Column headers for the leading columns (Month, Ensemble, HighMidpoint, LowMidpoint, Low, High).
        df_fc : pd.DataFrame
            Point forecasts (including 'Ensemble' and per-model columns).
        df_lo : pd.DataFrame
            Lower CI bound; must include 'Ensemble'.
        df_hi : pd.DataFrame
            Upper CI bound; must include 'Ensemble'.
        model_cols : List[str]
            List of per-model column names in df_fc to append after the standard columns.
        annual, annual_l, annual_h : float
            Annual totals and CI bounds for the ensemble.
        plot_file : str
            Path to the PNG plot to embed (best-effort).
        notes : Optional[str]
            Optional multi-line text block appended for audit details (champion, leaderboard, etc.).
        """
        wb_path = os.path.join(self.base_dir, f"{self.forecast_year}_results.xlsx")
        os.makedirs(os.path.dirname(wb_path), exist_ok=True)

        if os.path.exists(wb_path):
            wb = load_workbook(wb_path)
        else:
            wb = Workbook()
            if "Sheet" in wb.sheetnames:
                del wb["Sheet"]

        # Excel sheet name max length is 31; dedupe if needed
        base_name = sheet_name[:31]
        name = base_name
        suffix = 1
        while name in wb.sheetnames:
            suffix += 1
            name = f"{base_name[:28]}_{suffix}"

        # Create or clear the sheet
        if name in wb.sheetnames:
            ws = wb[name]
            ws.delete_rows(1, ws.max_row)
        else:
            ws = wb.create_sheet(title=name)

        # Header
        ws.append(header + model_cols)

        # Rows
        for ds in df_fc.index:
            month_num = int(pd.to_datetime(ds).month)
            row = [
                month_num,
                float(df_fc.loc[ds, "Ensemble"]),
                float(df_fc.loc[ds, "High_Midpoint"]),
                float(df_fc.loc[ds, "Low_Midpoint"]),
                float(df_lo.loc[ds, "Ensemble"]),
                float(df_hi.loc[ds, "Ensemble"]),
            ] + [float(df_fc.loc[ds, c]) for c in model_cols]
            ws.append(row)

        # Annual summary and optional notes
        ws.append([])
        ws.append([f"Annual: ${annual:.2f} (CI: ${annual_l:.2f} - ${annual_h:.2f})"])
        if notes:
            ws.append([])
            for line in notes.splitlines():
                ws.append([line])

        # Embed plot best-effort
        try:
            img = XLImage(plot_file)
            anchor_row = ws.max_row + 2
            ws.add_image(img, f"A{anchor_row}")
        except Exception:
            pass

        # Freeze header row and first column
        ws.freeze_panes = "B2"

        # Autosize columns by content length (simple heuristic)
        for col_cells in ws.columns:
            try:
                first_cell = next(iter(col_cells))
            except StopIteration:
                continue
            col_letter = first_cell.column_letter
            max_len = 0
            for cell in col_cells:
                val_len = len(str(cell.value)) if cell.value is not None else 0
                if val_len > max_len:
                    max_len = val_len
            ws.column_dimensions[col_letter].width = min(max(12, max_len + 2), 40)

        wb.save(wb_path)