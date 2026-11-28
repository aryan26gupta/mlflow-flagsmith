"""MLflow plugin for routing inference between Model Registry aliases via Flagsmith.

``RouterRuntime`` is loaded lazily. MLflow imports this package while it is still
initialising, in order to load the ``mlflow.run_context_provider`` entry point, and the
runtime module imports MLflow. Importing it here would be a cycle.
"""

from typing import Any

from mlflow_flagsmith.__about__ import __version__
from mlflow_flagsmith.config import RouterSettings
from mlflow_flagsmith.conversions import ConversionStats, ConversionTracker
from mlflow_flagsmith.errors import (
    AliasNotFoundError,
    ConfigurationError,
    InvalidConversionError,
    InvalidFlagValueError,
    InvalidIdentityError,
    MlflowFlagsmithError,
    ModelLoadError,
    PredictionError,
    RouterNotReadyError,
    RuntimeLifecycleError,
    RuntimeStartupError,
)
from mlflow_flagsmith.ports import ConversionRecorder, ConversionValue, MetadataValue
from mlflow_flagsmith.router import FlagRoutedModel, RoutedPrediction
from mlflow_flagsmith.routing import FallbackReason, RouteConfig, RouteSource

_RUNTIME_EXPORTS = {"RouterRuntime", "RuntimeStats"}


def __getattr__(name: str) -> Any:
    """Resolve runtime exports on first use so package import does not import MLflow."""
    if name in _RUNTIME_EXPORTS:
        from mlflow_flagsmith import runtime

        return getattr(runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AliasNotFoundError",
    "ConfigurationError",
    "ConversionRecorder",
    "ConversionStats",
    "ConversionTracker",
    "ConversionValue",
    "FallbackReason",
    "FlagRoutedModel",
    "InvalidConversionError",
    "InvalidFlagValueError",
    "InvalidIdentityError",
    "MetadataValue",
    "MlflowFlagsmithError",
    "ModelLoadError",
    "PredictionError",
    "RouteConfig",
    "RouteSource",
    "RoutedPrediction",
    "RouterNotReadyError",
    "RouterRuntime",
    "RouterSettings",
    "RuntimeLifecycleError",
    "RuntimeStartupError",
    "RuntimeStats",
    "__version__",
]
