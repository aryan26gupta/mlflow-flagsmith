"""Environment-driven settings for the router."""

from __future__ import annotations

import json
from typing import Annotated

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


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
