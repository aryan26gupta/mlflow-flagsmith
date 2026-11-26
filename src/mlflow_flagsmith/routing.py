"""Pure flag-value parsing and routing vocabulary (no I/O)."""

from __future__ import annotations

import json
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from mlflow_flagsmith.errors import InvalidFlagValueError

JSONValue = Any


class FallbackReason(str, Enum):
    """Why a request was served by the default alias instead of the flag's choice."""

    EVALUATION_ERROR = "evaluation_error"
    INVALID_FLAG_VALUE = "invalid_flag_value"
    UNKNOWN_ALIAS = "unknown_alias"


class RouteSource(str, Enum):
    """Where a routing decision came from."""

    FLAG = "flag"
    FLAG_DISABLED = "flag_disabled"
    FALLBACK = "fallback"


class RouteConfig(BaseModel):
    """A parsed routing instruction: which alias to serve and with what options."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    alias: str = Field(min_length=1)
    min_confidence: float | None = Field(default=None, ge=0, le=1)
    params: dict[str, JSONValue] = Field(default_factory=dict)

    @field_validator("alias")
    @classmethod
    def _alias_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("alias must not be blank")
        return value


def parse_flag_value(raw: object) -> RouteConfig:
    """Parse a Flagsmith flag value into a ``RouteConfig``.

    Accepts a plain alias string (``"champion"``), a JSON-object string, or a dict.

    Raises:
        InvalidFlagValueError: if the value is of an unsupported shape or fails validation.
    """
    payload = _to_payload(raw)
    try:
        return RouteConfig.model_validate(payload)
    except ValidationError as err:
        raise InvalidFlagValueError(f"invalid flag value: {err}") from err


def _to_payload(raw: object) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        return _payload_from_string(raw)
    raise InvalidFlagValueError(f"flag value must be a string or object, got {type(raw).__name__}")


def _payload_from_string(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        raise InvalidFlagValueError("flag value is empty")
    if not text.startswith(("{", "[", '"')):
        return {"alias": text}
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as err:
        raise InvalidFlagValueError(f"flag value is not valid JSON: {err}") from err
    if isinstance(decoded, str):
        return {"alias": decoded}
    if not isinstance(decoded, dict):
        raise InvalidFlagValueError("flag JSON value must be an object")
    return decoded
