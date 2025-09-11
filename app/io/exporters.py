# app/io/exporters.py
"""
Writers/exporters for forecast artifacts (Excel workbook).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as XLImage


@dataclass
class ExcelResultsWriter:
    """
    Writes / appends a worksheet per series into forecasts/<year>_results.xlsx.
    """

    forecast_year: int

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
    ) -> None:
        wb_path = os.path.join("forecasts", f"{self.forecast_year}_results.xlsx")
        os.makedirs(os.path.dirname(wb_path), exist_ok=True)

        if os.path.exists(wb_path):
            wb = load_workbook(wb_path)
        else:
            wb = Workbook()
            if "Sheet" in wb.sheetnames:
                del wb["Sheet"]

        base_name = sheet_name[:31]
        name = base_name
        suffix = 1
        while name in wb.sheetnames:
            suffix += 1
            name = f"{base_name[:28]}_{suffix}"

        if name in wb.sheetnames:
            ws = wb[name]
            ws.delete_rows(1, ws.max_row)
        else:
            ws = wb.create_sheet(title=name)

        ws.append(header)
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

        ws.append([])
        ws.append([f"Annual: ${annual:.2f} (CI: ${annual_l:.2f} - ${annual_h:.2f})"])

        try:
            img = XLImage(plot_file)
            anchor_row = ws.max_row + 2
            ws.add_image(img, f"A{anchor_row}")
        except Exception:
            pass

        wb.save(wb_path)
