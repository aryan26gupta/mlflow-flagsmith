"""Exception hierarchy for mlflow-flagsmith."""

from __future__ import annotations


class MlflowFlagsmithError(Exception):
    """Base class for every error raised by this package."""


class ConfigurationError(MlflowFlagsmithError):
    """Configuration is missing or invalid."""


class InvalidFlagValueError(MlflowFlagsmithError):
    """A Flagsmith flag value could not be parsed into a route."""


class AliasNotFoundError(MlflowFlagsmithError):
    """A registered-model alias does not exist in the Model Registry."""


class ModelLoadError(MlflowFlagsmithError):
    """A model version could not be loaded."""


class RouterNotReadyError(MlflowFlagsmithError):
    """The router was used before its first successful refresh."""


class InvalidIdentityError(MlflowFlagsmithError):
    """The identity supplied for routing is empty or too long."""
