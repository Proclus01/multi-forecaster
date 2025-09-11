# app/models/src/__init__.py
"""
Subpackage for concrete model implementations.

Place model modules here (e.g., arima.py) with:

    from ..base import ForecastModel
    from ..registry import register_model

    @register_model(style=("dashdot", "C2"))
    class ARIMAModel(ForecastModel):
        ...

This subpackage is discovered automatically by app.models.discovery.
"""