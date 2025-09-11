# app/models/__init__.py
"""
Models package: registry, controller, and dynamic discovery.

This package auto-discovers and imports all modules under app.models.*
(excluding internal infrastructure modules), so you can place concrete
models anywhere under this package (e.g., app/models/src/*.py).

Example model file (app/models/src/my_model.py):
    from ..base import ForecastModel
    from ..registry import register_model

    @register_model()
    class MyModel(ForecastModel):
        ...
"""

from __future__ import annotations

import logging

from .registry import MODEL_REGISTRY, register_model
from .controller import ModelController
from .discovery import discover_and_register_models as _discover

logger = logging.getLogger(__name__)

# Auto-discover concrete model modules recursively under this package.
_discover(__name__)

# Helpful log for visibility
if MODEL_REGISTRY:
    logger.info("Registered models: %s", ", ".join(sorted(MODEL_REGISTRY.keys())))
else:
    logger.warning(
        "MODEL_REGISTRY is empty after discovery. "
        "Check your package layout and relative imports in model files."
    )

__all__ = [
    "MODEL_REGISTRY",
    "register_model",
    "ModelController",
]
