"""Environment-driven settings for the router."""

from __future__ import annotations

import json
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from mlflow_flagsmith.errors import ConfigurationError


class RouterSettings(BaseSettings):
    """Router configuration read from ``MLFLOW_FLAGSMITH_*`` environment variables.

    ``aliases`` accepts a JSON list or a comma-separated string. The Flagsmith
    environment key is a ``SecretStr`` and never appears in ``repr`` output.

    ``events_*`` tune the Flagsmith SDK's own event buffer and apply only when
    ``enable_events`` is true. ``alias_refresh_interval_seconds`` is how often the
    runtime re-resolves registry aliases; ``shutdown_timeout_seconds`` is the single
    budget ``close`` spends joining the refresher thread and then flushing buffered
    events (the flush gets what remains). The flush is guaranteed at least 0.5 seconds,
    so ``close`` can exceed the budget by at most that.

    ``enable_analytics`` reports flag evaluation counts to Flagsmith's usage analytics
    every ``analytics_flush_interval_seconds``, from a background thread.
    """

    model_config = SettingsConfigDict(
        env_prefix="MLFLOW_FLAGSMITH_",
        extra="ignore",
        frozen=True,
    )

    flagsmith_environment_key: SecretStr
    flagsmith_api_url: str | None = None
    events_api_url: str | None = None
    enable_events: bool = True
    enable_local_evaluation: bool = True
    enable_analytics: bool = False
    analytics_flush_interval_seconds: float = Field(default=10, gt=0)
    environment_refresh_interval_seconds: float = Field(default=60, gt=0)
    events_max_buffer_items: int = Field(default=1000, ge=1)
    events_flush_interval_seconds: float = Field(default=10, gt=0)
    alias_refresh_interval_seconds: float = Field(default=30, gt=0)
    shutdown_timeout_seconds: float = Field(default=10, gt=0)
    model_name: str = Field(min_length=1)
    flag_key: str = Field(min_length=1)
    default_alias: str = Field(default="champion", min_length=1)
    aliases: Annotated[list[str], NoDecode]
    mlflow_tracking_uri: str | None = None

    @field_validator("aliases", mode="before")
    @classmethod
    def _parse_aliases(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        text = value.strip()
        if text.startswith("["):
            try:
                return json.loads(text)
            except json.JSONDecodeError as err:
                raise ValueError(f"aliases is not valid JSON: {err}") from err
        return [part.strip() for part in text.split(",") if part.strip()]

    @field_validator("flagsmith_environment_key")
    @classmethod
    def _key_not_blank(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("flagsmith_environment_key must not be blank")
        return value

    @model_validator(mode="after")
    def _validate_aliases(self) -> RouterSettings:
        if not self.aliases:
            raise ValueError("aliases must not be empty")
        if any(not alias.strip() for alias in self.aliases):
            raise ValueError("aliases must not contain blank entries")
        if len(set(self.aliases)) != len(self.aliases):
            raise ValueError(f"aliases must be unique, got {self.aliases}")
        if self.default_alias not in self.aliases:
            raise ValueError(
                f"default_alias {self.default_alias!r} must be included in aliases {self.aliases}"
            )
        return self


class AdminSettings(BaseSettings):
    """Settings for the admin-side commands (``sync``, ``experiment``, ``warehouse``, ``doctor``).

    Read from ``MLFLOW_FLAGSMITH_*`` environment variables; the CLI passes its flags as
    init kwargs, which take precedence over the environment.

    ``environment_key`` is the Flagsmith *client-side* environment API key, the one that
    appears in Admin API URLs (``/environments/<key>/...``). It is not the server-side SDK
    key (``flagsmith_environment_key``, ``ser.…``) that ``RouterSettings`` uses to evaluate
    flags; the two are different secrets with different powers.

    ``admin_api_key`` is an organisation master API key (``Authorization: Api-Key``).
    ``admin_user_token`` is an optional user token (``Authorization: Token``) used instead
    when a command is run with ``--auth token``. Both are ``SecretStr``.

    ``model_name``, ``flag_key`` and ``project_id`` are only needed by commands that touch
    a feature; use ``require`` to fail with a clear message when one is missing.
    ``aliases`` optionally restricts which registry aliases are synced; when unset, every
    alias of the registered model is synced.
    """

    model_config = SettingsConfigDict(
        env_prefix="MLFLOW_FLAGSMITH_",
        extra="ignore",
        frozen=True,
    )

    admin_api_url: str
    admin_api_key: SecretStr
    admin_user_token: SecretStr | None = None
    environment_key: str = Field(min_length=1)
    project_id: int | None = Field(default=None, ge=1)
    admin_timeout_seconds: float = Field(default=10, gt=0)
    model_name: str | None = Field(default=None, min_length=1)
    flag_key: str | None = Field(default=None, min_length=1)
    default_alias: str = Field(default="champion", min_length=1)
    aliases: Annotated[list[str] | None, NoDecode] = None
    mlflow_tracking_uri: str | None = None
    events_api_url: str | None = None

    @field_validator("admin_api_url")
    @classmethod
    def _valid_url(cls, value: str) -> str:
        parsed = urlparse(value.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("admin_api_url must be an http(s) URL such as http://host/api/v1/")
        return value.strip().rstrip("/")

    @field_validator("admin_api_key", "admin_user_token")
    @classmethod
    def _secret_not_blank(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and not value.get_secret_value().strip():
            raise ValueError("credentials must not be blank")
        return value

    @field_validator("environment_key")
    @classmethod
    def _env_key_clean(cls, value: str) -> str:
        if not value.strip() or "/" in value or value != value.strip():
            raise ValueError("environment_key must be a bare Flagsmith environment API key")
        return value

    @field_validator("aliases", mode="before")
    @classmethod
    def _parse_aliases(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        text = value.strip()
        if text.startswith("["):
            try:
                return json.loads(text)
            except json.JSONDecodeError as err:
                raise ValueError(f"aliases is not valid JSON: {err}") from err
        return [part.strip() for part in text.split(",") if part.strip()] or None

    @model_validator(mode="after")
    def _validate_aliases(self) -> AdminSettings:
        if self.aliases is None:
            return self
        if any(not alias.strip() for alias in self.aliases):
            raise ValueError("aliases must not contain blank entries")
        if len(set(self.aliases)) != len(self.aliases):
            raise ValueError(f"aliases must be unique, got {self.aliases}")
        if self.default_alias not in self.aliases:
            raise ValueError(
                f"default_alias {self.default_alias!r} must be included in aliases {self.aliases}"
            )
        return self

    def require(self, *names: Literal["model_name", "flag_key", "project_id"]) -> None:
        """Raise ``ConfigurationError`` naming every listed setting that is unset."""
        missing = [name for name in names if getattr(self, name) is None]
        if missing:
            joined = ", ".join(f"MLFLOW_FLAGSMITH_{name.upper()}" for name in missing)
            raise ConfigurationError(f"missing required setting(s): {joined}")

    def model_and_flag(self) -> tuple[str, str]:
        """Return ``(model_name, flag_key)``, raising ``ConfigurationError`` if either is unset."""
        self.require("model_name", "flag_key")
        return str(self.model_name), str(self.flag_key)

    def project(self) -> int:
        """Return ``project_id``, raising ``ConfigurationError`` if unset."""
        self.require("project_id")
        return int(self.project_id or 0)


class AuditSettings(BaseSettings):
    """Settings for the flag-change audit trail and the MLflow run context provider.

    Read from ``MLFLOW_FLAGSMITH_*``. ``webhook_secret`` is the HMAC secret configured on
    the Flagsmith environment webhook; it is a ``SecretStr`` and never appears in
    ``repr``. Unsigned deliveries are rejected unless ``allow_unsigned`` is set, which is
    a local-development escape hatch.

    ``environment`` filters which deliveries are applied. The webhook payload carries the
    environment **name** and numeric **id**, not the client API key, so this value is
    matched against those two. Leave it unset to accept every environment.

    ``audit_record_actor_raw`` defaults to false: the operator identity (``changed_by``,
    often an email) is stored as a short hash. Set it true only when the registry is an
    acceptable place for that raw identity. The raw value is never logged either way.
    """

    model_config = SettingsConfigDict(
        env_prefix="MLFLOW_FLAGSMITH_",
        extra="ignore",
        frozen=True,
    )

    webhook_secret: SecretStr | None = None
    allow_unsigned: bool = False
    flag_key: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    default_alias: str = Field(default="champion", min_length=1)
    aliases: Annotated[list[str] | None, NoDecode] = None
    environment: str | None = None
    environment_name: str | None = None
    audit_record_actor_raw: bool = False
    max_body_bytes: int = Field(default=1_048_576, ge=1)
    webhook_path: str = "/webhooks/flagsmith"
    context_fetch_split: bool = False
    context_fetch_timeout_seconds: float = Field(default=0.5, gt=0, le=2)

    @field_validator("webhook_secret")
    @classmethod
    def _blank_secret_is_unset(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and not value.get_secret_value().strip():
            return None
        return value

    @field_validator("environment", "environment_name")
    @classmethod
    def _blank_optional_is_unset(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("webhook_path")
    @classmethod
    def _webhook_path(cls, value: str) -> str:
        path = value.strip()
        if not path.startswith("/") or any(char.isspace() for char in path):
            raise ValueError("webhook_path must be an absolute path such as /webhooks/flagsmith")
        return path

    @field_validator("aliases", mode="before")
    @classmethod
    def _parse_aliases(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        text = value.strip()
        if not text:
            return None
        if text.startswith("["):
            try:
                return json.loads(text)
            except json.JSONDecodeError as err:
                raise ValueError(f"aliases is not valid JSON: {err}") from err
        return [part.strip() for part in text.split(",") if part.strip()] or None

    @model_validator(mode="after")
    def _validate_aliases(self) -> AuditSettings:
        if not self.aliases:
            return self
        if any(not alias.strip() for alias in self.aliases):
            raise ValueError("aliases must not contain blank entries")
        if len(set(self.aliases)) != len(self.aliases):
            raise ValueError(f"aliases must be unique, got {self.aliases}")
        return self

    def known_environment_name(self) -> str | None:
        """Name to put on a run, when one is configured without calling Flagsmith."""
        if self.environment_name:
            return self.environment_name
        if self.environment and not self.environment.isdigit():
            return self.environment
        return None

    def webhook_secret_text(self) -> str | None:
        """Return the webhook secret, or ``None`` when unsigned mode is the only option."""
        if self.webhook_secret is None:
            return None
        return self.webhook_secret.get_secret_value()


_LOG_LEVELS = ("debug", "info", "warning", "error", "critical")


class ServeSettings(BaseSettings):
    """HTTP server configuration, read from ``MLFLOW_FLAGSMITH_*`` environment variables.

    ``aliases`` is the same list the router is configured with. It exists here so metric
    labels can be restricted to that set (anything else is recorded as ``other``) without
    the serving package importing the router. The CLI constructs this from the same
    environment as ``RouterSettings``.

    ``max_in_flight`` is how many predictions may run at once. Further requests are
    rejected immediately with HTTP 503 and ``Retry-After`` rather than queued.
    ``max_body_bytes`` caps the raw request body; ``max_inputs`` caps how many rows a
    predict payload may contain (a list, or the longest list column of a dataframe-like
    dict). ``retry_after_seconds`` is the ``Retry-After`` value sent with that 503.
    """

    model_config = SettingsConfigDict(
        env_prefix="MLFLOW_FLAGSMITH_",
        extra="ignore",
        frozen=True,
    )

    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)
    max_in_flight: int = Field(default=32, ge=1)
    max_body_bytes: int = Field(default=1_048_576, ge=1)
    max_inputs: int = Field(default=64, ge=1)
    retry_after_seconds: int = Field(default=1, ge=0)
    log_level: Literal["debug", "info", "warning", "error", "critical"] = "info"
    aliases: Annotated[list[str], NoDecode]

    @field_validator("host")
    @classmethod
    def _host_not_blank(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("host must not be blank")
        return text

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalise_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered not in _LOG_LEVELS:
                raise ValueError(f"log_level must be one of {', '.join(_LOG_LEVELS)}")
            return lowered
        return value

    @field_validator("aliases", mode="before")
    @classmethod
    def _parse_aliases(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        text = value.strip()
        if text.startswith("["):
            try:
                return json.loads(text)
            except json.JSONDecodeError as err:
                raise ValueError(f"aliases is not valid JSON: {err}") from err
        return [part.strip() for part in text.split(",") if part.strip()]

    @model_validator(mode="after")
    def _validate_aliases(self) -> ServeSettings:
        if not self.aliases:
            raise ValueError("aliases must not be empty")
        if any(not alias.strip() for alias in self.aliases):
            raise ValueError("aliases must not contain blank entries")
        if len(set(self.aliases)) != len(self.aliases):
            raise ValueError(f"aliases must be unique, got {self.aliases}")
        return self
