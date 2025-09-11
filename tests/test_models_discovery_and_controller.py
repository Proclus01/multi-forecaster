# tests/test_models_discovery_and_controller.py
"""
Model discovery and ModelController/OOF bundle contracts.
"""

import numpy as np
import pandas as pd

from app.models import MODEL_REGISTRY, ModelController
from app.pipeline import ForecastConfig


def test_models_discovery_has_expected_models():
    # We expect the shipped models to be registered (imports happen in app.models.__init__)
    expected = {"ARIMA", "HoltWinters", "MonteCarlo", "SeasonalNaive", "Prophet", "NeuralProphet"}
    assert expected.issubset(set(MODEL_REGISTRY.keys()))


def test_oof_bundle_no_nans_in_oof_df(series_state_HQ):
    cfg = ForecastConfig(
        forecast_year=series_state_HQ.forecast_year,
        models=["SeasonalNaive", "MonteCarlo"],
        configure_logging=False,
        show_progress=False,
        parallel_jobs=1,
        write_excel_results=False,
        mc_simulations=500,
    )
    mc = ModelController(cfg)
    bundle = mc.build_oof(series_state_HQ)
    # oof_df can be empty for short histories; otherwise it should be clean
    if not bundle.oof_df.empty:
        assert "actual" in bundle.oof_df.columns
        # Allow finite numeric values
        assert np.isfinite(bundle.oof_df.values).all()
        assert bundle.X.shape[1] == len(mc.model_names)
        assert bundle.X.shape[0] == bundle.y.shape[0]
