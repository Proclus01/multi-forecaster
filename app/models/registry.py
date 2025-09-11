# app/models/registry.py
"""
Model registry and decorator.
"""

from __future__ import annotations

from typing import Dict, Tuple, Type

from .base import ForecastModel

MODEL_REGISTRY: Dict[str, Dict] = {}


def register_model(style: Tuple[str, str] = ("solid", "gray")):
    """
    Decorator to register a ForecastModel subclass.

    Parameters
    ----------
    style : tuple
        A (linestyle, colour) pair that plotting surfaces can use.
    """

    def _decorator(cls: Type[ForecastModel]):
        name = cls.__name__
        if name.endswith("Model"):
            name = name[:-5]
        MODEL_REGISTRY[name] = {"class": cls, "style": style}
        # Expose for convenience
        cls._registry_name = name  # type: ignore[attr-defined]
        cls._plot_style = style  # type: ignore[attr-defined]
        return cls

    return _decorator
