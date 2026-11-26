"""MLflow plugin for routing inference between Model Registry aliases via Flagsmith."""

from mlflow_flagsmith.__about__ import __version__
from mlflow_flagsmith.config import RouterSettings
from mlflow_flagsmith.errors import (
    AliasNotFoundError,
    ConfigurationError,
    InvalidFlagValueError,
    InvalidIdentityError,
    MlflowFlagsmithError,
    ModelLoadError,
    PredictionError,
    RouterNotReadyError,
)
from mlflow_flagsmith.router import FlagRoutedModel, RoutedPrediction
from mlflow_flagsmith.routing import FallbackReason, RouteConfig, RouteSource

__all__ = [
    "AliasNotFoundError",
    "ConfigurationError",
    "FallbackReason",
    "FlagRoutedModel",
    "InvalidFlagValueError",
    "InvalidIdentityError",
    "MlflowFlagsmithError",
    "ModelLoadError",
    "PredictionError",
    "RouteConfig",
    "RouteSource",
    "RoutedPrediction",
    "RouterNotReadyError",
    "RouterSettings",
    "__version__",
]
