# app/models/discovery.py
"""
Dynamic discovery and import of model modules under a package.

We walk the package's __path__ recursively and import modules. Any model
class decorated with @register_model will be registered on import.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from types import ModuleType
from typing import List

logger = logging.getLogger(__name__)

# Modules to skip importing explicitly (infra, not concrete models)
_SKIP_BASENAMES = {
    "__init__",
    "base",
    "registry",
    "controller",
    "discovery",
}


def discover_and_register_models(package_name: str) -> List[str]:
    """
    Recursively import all submodules under 'package_name' except for known infra modules.

    Returns
    -------
    List[str]
        A list of successfully imported module names.
    """
    imported: List[str] = []
    try:
        pkg: ModuleType = importlib.import_module(package_name)
    except Exception as e:
        logger.warning("Failed to import package '%s': %s", package_name, e)
        return imported

    if not hasattr(pkg, "__path__"):
        # Not a package; nothing to walk
        return imported

    prefix = package_name + "."
    for modinfo in pkgutil.walk_packages(pkg.__path__, prefix=prefix):
        name = modinfo.name
        base = name.rsplit(".", 1)[-1]
        if base in _SKIP_BASENAMES:
            continue
        try:
            importlib.import_module(name)
            imported.append(name)
        except ModuleNotFoundError as e:
            # Optional dependencies (e.g., prophet, neuralprophet) may cause imports to fail.
            logger.debug("Optional model module '%s' not imported: %s", name, e)
        except Exception as e:
            # Any other error during import: keep going, log at debug.
            logger.debug("Skipping model module '%s' due to import error: %s", name, e)

    if imported:
        logger.info("Discovered and imported %d model modules.", len(imported))
        logger.debug("Discovered model modules: %s", imported)
    else:
        logger.warning(
            "No model modules discovered under package '%s'. "
            "Ensure subpackages (like '%s.src') contain an __init__.py "
            "and that model files import with relative paths, e.g.: "
            "from ..base import ForecastModel; from ..registry import register_model",
            package_name,
            package_name,
        )
    return imported