# tests/test_models_discovery_and_controller.py
"""
Model discovery and ModelController/OOF bundle contracts.

Notes
-----
- Prophet and NeuralProphet are optional dependencies. We always require the core models
  (ARIMA, HoltWinters, MonteCarlo, SeasonalNaive).
- Optional models are asserted only if their wrapper modules import successfully.
  Importing the wrapper both (a) triggers registration via @register_model and
  (b) confirms the runtime has the necessary third‑party libs to use the wrapper.
"""

import importlib
import numpy as np
import pandas as pd

from app.models import MODEL_REGISTRY, ModelController
from app.pipeline import ForecastConfig


def _is_importable(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
        return True
    except Exception:
        return False


def test_models_discovery_has_expected_models():
    # Always required core models
    core_expected = {"ARIMA", "HoltWinters", "MonteCarlo", "SeasonalNaive"}

    # Try to import optional wrapper modules directly:
    # - This triggers @register_model on success
    # - If it fails, we treat the model as unavailable (env doesn't support it)
    prophet_wrapper_available = _is_importable("app.models.src.prophet_model")
    neuralprophet_wrapper_available = _is_importable(
        "app.models.src.neuralprophet_model"
    )

    keys = set(MODEL_REGISTRY.keys())

    # Core models must be present
    assert core_expected.issubset(keys)

    # Optional models: assert only when their wrappers import successfully
    if prophet_wrapper_available:
        assert "Prophet" in keys
    if neuralprophet_wrapper_available:
        assert "NeuralProphet" in keys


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
