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


class InvalidConversionError(MlflowFlagsmithError):
    """A conversion event, value or metadata supplied by the caller is invalid."""


class RuntimeLifecycleError(MlflowFlagsmithError):
    """The runtime was started twice, or started after it was closed."""


class RuntimeStartupError(MlflowFlagsmithError):
    """The runtime's first alias refresh failed, so it cannot serve."""


class PredictionError(MlflowFlagsmithError):
    """The routed model raised while predicting."""

    def __init__(self, message: str, *, alias: str, model_version: str) -> None:
        super().__init__(message)
        self.alias = alias
        self.model_version = model_version


class FlagsmithAdminError(MlflowFlagsmithError):
    """The Flagsmith Admin API rejected a request or could not be reached.

    ``status_code`` is ``None`` for transport failures (timeouts, connection errors).
    Messages never contain credentials.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        method: str | None = None,
        path: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.method = method
        self.path = path


class FlagsmithAuthError(FlagsmithAdminError):
    """The Admin API credential was missing, invalid or not permitted (HTTP 401/403)."""


class FlagsmithNotFoundError(FlagsmithAdminError):
    """The requested Admin API resource does not exist (HTTP 404)."""


class FlagsmithConflictError(FlagsmithAdminError):
    """The Admin API refused the change because of existing state (HTTP 409)."""


class InvalidSyncInputError(MlflowFlagsmithError):
    """Operator input for a sync or experiment command is invalid (e.g. bad ``--weights``)."""


class RegistryReadError(MlflowFlagsmithError):
    """The Model Registry could not be read or updated."""


class WebhookSignatureError(MlflowFlagsmithError):
    """The webhook signature is missing, unverifiable, or does not match the secret."""


class WebhookPayloadError(MlflowFlagsmithError):
    """The webhook body is not a JSON Flagsmith payload this receiver can parse.

    The message names the structural problem only. It never includes the body, which can
    carry the operator identity that changed the flag.
    """


class WebhookBodyTooLargeError(MlflowFlagsmithError):
    """The webhook body exceeds the configured size limit."""


class InputLimitError(MlflowFlagsmithError):
    """A predict request has more input rows than the server allows."""


class UnserialisablePredictionError(MlflowFlagsmithError):
    """Model output could not be encoded as JSON.

    ``value_type`` is a type name only. The output itself is never stored on the
    exception, so logs and HTTP responses cannot leak it.
    """

    def __init__(
        self,
        value_type: str,
        *,
        alias: str | None = None,
        model_version: str | None = None,
    ) -> None:
        super().__init__("prediction could not be serialized")
        self.value_type = value_type
        self.alias = alias
        self.model_version = model_version
