"""``AuditSettings`` defaults and validation."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from mlflow_flagsmith.config import AuditSettings


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_FLAGSMITH_FLAG_KEY", "sentiment-routing")
    monkeypatch.setenv("MLFLOW_FLAGSMITH_MODEL_NAME", "sentiment-classifier")
    settings = AuditSettings()
    assert settings.allow_unsigned is False
    assert settings.audit_record_actor_raw is False
    assert settings.default_alias == "champion"
    assert settings.max_body_bytes == 1_048_576
    assert settings.webhook_path == "/webhooks/flagsmith"
    assert settings.context_fetch_split is False
    assert settings.context_fetch_timeout_seconds == 0.5
    assert settings.webhook_secret is None
    assert settings.known_environment_name() is None
    secret = AuditSettings(
        flag_key="flag", model_name="model", webhook_secret=SecretStr("super-secret-value")
    )
    assert "super-secret-value" not in repr(secret)


def test_blank_secret_and_environment_are_unset() -> None:
    settings = AuditSettings(
        flag_key="flag",
        model_name="model",
        webhook_secret=SecretStr("  "),
        environment="  ",
        environment_name="",
    )
    assert settings.webhook_secret_text() is None
    assert settings.environment is None
    assert settings.known_environment_name() is None


def test_environment_name_falls_back_to_a_non_numeric_filter() -> None:
    named = AuditSettings(flag_key="flag", model_name="model", environment="production")
    assert named.known_environment_name() == "production"
    numbered = AuditSettings(flag_key="flag", model_name="model", environment="7")
    assert numbered.known_environment_name() is None
    explicit = AuditSettings(
        flag_key="flag", model_name="model", environment="7", environment_name="production"
    )
    assert explicit.known_environment_name() == "production"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"webhook_path": "webhooks"},
        {"webhook_path": "/web hooks"},
        {"max_body_bytes": 0},
        {"context_fetch_timeout_seconds": 0},
        {"context_fetch_timeout_seconds": 3},
        {"aliases": "champion,champion"},
        {"flag_key": ""},
    ],
)
def test_validation(kwargs: dict[str, object]) -> None:
    values: dict[str, object] = {"flag_key": "flag", "model_name": "model"}
    values.update(kwargs)
    with pytest.raises(ValidationError):
        AuditSettings(**values)  # type: ignore[arg-type]


def test_aliases_parse() -> None:
    settings = AuditSettings(flag_key="flag", model_name="model", aliases="champion, challenger")
    assert settings.aliases == ["champion", "challenger"]
