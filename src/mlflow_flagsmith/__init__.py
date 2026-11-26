"""MLflow plugin for routing inference between Model Registry aliases via Flagsmith."""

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
from mlflow_flagsmith.runtime import RouterRuntime, RuntimeStats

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
