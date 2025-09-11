from __future__ import annotations

import os
import calendar
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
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
    write_blank_for_nan : bool
        If True, write blank cells (None) instead of the string "nan" when values
        are missing. This improves presentation in Excel.
    include_month_name : bool
        If True, add a MonthName column (e.g., "Jan", "Feb") after the Month number.
        Header is adjusted automatically.
    """

    forecast_year: int
    base_dir: str = "forecasts"
    write_blank_for_nan: bool = False
    include_month_name: bool = False

    def _wb_path(self) -> str:
        return os.path.join(self.base_dir, f"{self.forecast_year}_results.xlsx")

    @staticmethod
    def _cell_value(x: float | int | None, write_blank_for_nan: bool) -> float | int | None:
        """
        Convert value to a cell content honoring blank preference for NaN.
        Return None to produce an empty cell in Excel.
        """
        if x is None:
            return None if write_blank_for_nan else x
        try:
            xf = float(x)
        except Exception:
            return x
        if np.isnan(xf):
            return None if write_blank_for_nan else xf
        return xf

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
            If include_month_name=True, a "MonthName" column is inserted after "Month".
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
        wb_path = self._wb_path()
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

        # Header (optionally insert MonthName)
        effective_header = list(header)
        if self.include_month_name and "Month" in effective_header:
            mi = effective_header.index("Month") + 1
            effective_header.insert(mi, "MonthName")

        ws.append(effective_header + model_cols)

        # Rows
        for ds in df_fc.index:
            month_num = int(pd.to_datetime(ds).month)
            # Month name (short form)
            month_name = calendar.month_abbr[month_num]
            base_cols: List[float | int | None] = [
                month_num,
                self._cell_value(df_fc.loc[ds, "Ensemble"], self.write_blank_for_nan),
                self._cell_value(df_fc.loc[ds, "High_Midpoint"], self.write_blank_for_nan),
                self._cell_value(df_fc.loc[ds, "Low_Midpoint"], self.write_blank_for_nan),
                self._cell_value(df_lo.loc[ds, "Ensemble"], self.write_blank_for_nan),
                self._cell_value(df_hi.loc[ds, "Ensemble"], self.write_blank_for_nan),
            ]
            if self.include_month_name:
                # Insert MonthName right after Month number
                base_cols.insert(1, month_name)

            model_vals = [
                self._cell_value(df_fc.loc[ds, c], self.write_blank_for_nan) for c in model_cols
            ]
            ws.append(base_cols + model_vals)

        # Annual summary and optional notes
        ws.append([])
        summary_line = f"Annual: ${annual:.2f} (CI: ${annual_l:.2f} - ${annual_h:.2f})"
        ws.append([summary_line])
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