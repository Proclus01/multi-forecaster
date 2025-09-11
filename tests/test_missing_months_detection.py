# tests/test_missing_months_detection.py
import pandas as pd
from app.adapters.location_adapter import LocationDataAdapter, LocationDataAdapterConfig
from app.pipeline import ForecastPipeline, ForecastConfig


def test_needed_dates_detection(location_data, adapter_cfg):
    state = LocationDataAdapter(adapter_cfg).adapt(location_data, "HQ")
    cfg = ForecastConfig(
        forecast_year=state.forecast_year,
        write_excel_results=False,
        show_progress=False,
        configure_logging=False,
        models=["SeasonalNaive"],
    )
    pipe = ForecastPipeline(cfg)
    op = pipe.operator.fit(state)
    res = op.forecast(state)
    fy = state.forecast_year
    missing = [m for m, v in state.seasonal_pivot_all[fy].items() if pd.isna(v)]
    assert len(res.df_fc) == len(missing)
    assert set(int(pd.to_datetime(ds).month) for ds in res.df_fc.index) == set(missing)
