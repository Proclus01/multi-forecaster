# tests/test_pipeline_integration.py
"""
End-to-end pipeline test:
- Builds a SeriesState from the adapter fixture
- Runs the ForecastPipeline with a fast config
- Verifies artifacts are written and results are sensible (non-empty, finite, CI bounds)
"""

import os
import numpy as np
import pandas as pd
import pytest

from app.pipeline import ForecastPipeline
from app.storage.store import ForecastStore


@pytest.mark.parametrize("series_name", ["HQ", "EU"])
def test_pipeline_run_e2e(series_name, fast_config, location_data, adapter_cfg, tmp_outdir):
    from app.adapters.location_adapter import LocationDataAdapter

    # In tests we want IO under tmp_outdir
    pipe = ForecastPipeline(fast_config)
    state = LocationDataAdapter(adapter_cfg).adapt(location_data, series_name)
    result = pipe.run(state, save_dir=tmp_outdir)

    # Validate result structure
    assert isinstance(result.df_fc, pd.DataFrame)
    assert isinstance(result.df_lo, pd.DataFrame)
    assert isinstance(result.df_hi, pd.DataFrame)

    # Needed months (NaNs in FY) should be forecasted
    fy = state.forecast_year
    missing = [m for m, v in state.seasonal_pivot_all[fy].items() if isinstance(v, float) and np.isnan(v)]
    assert len(result.df_fc) == len(missing)

    # Ensemble column present and finite (CI generated)
    assert "Ensemble" in result.df_fc.columns
    assert result.df_fc["Ensemble"].notna().all()
    assert result.df_lo["Ensemble"].notna().all()
    assert result.df_hi["Ensemble"].notna().all()
    assert (result.df_lo["Ensemble"] <= result.df_hi["Ensemble"]).all()

    # Artifacts exist: plot + csv under the newly-created run dir
    store = ForecastStore(base_dir=tmp_outdir)
    latest = store.get_latest(series_name, fy)
    assert latest is not None
    rdir = store.run_dir(series_name, fy, latest)
    assert (rdir / "forecast_plot.png").exists()
    assert (rdir / "forecast.csv").exists()
    # predictions saved
    assert (rdir / "predictions.parquet").exists() or (rdir / "predictions.csv").exists()
    # meta and state present
    assert (rdir / "meta.json").exists()
    assert (rdir / "state.pkl").exists()
