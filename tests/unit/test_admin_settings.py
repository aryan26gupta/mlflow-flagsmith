from __future__ import annotations

import pytest
from pydantic import ValidationError

from mlflow_flagsmith.config import AdminSettings
from mlflow_flagsmith.errors import ConfigurationError

ENV = {
    "MLFLOW_FLAGSMITH_ADMIN_API_URL": "http://localhost:8000/api/v1/",
    "MLFLOW_FLAGSMITH_ADMIN_API_KEY": "master.not-a-real-key",
    "MLFLOW_FLAGSMITH_ENVIRONMENT_KEY": "envkey",
}


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    return monkeypatch


def load() -> AdminSettings:
    return AdminSettings()  # type: ignore[call-arg]  # env-provided


def test_defaults_and_url_normalisation(env: pytest.MonkeyPatch) -> None:
    settings = load()
    assert settings.admin_api_url == "http://localhost:8000/api/v1"
    assert settings.admin_timeout_seconds == 10
    assert settings.default_alias == "champion"
    assert settings.project_id is None
    assert settings.aliases is None
    assert settings.admin_user_token is None


def test_init_kwargs_override_environment(env: pytest.MonkeyPatch) -> None:
    settings = AdminSettings(environment_key="from-cli", project_id=4)  # type: ignore[call-arg]
    assert settings.environment_key == "from-cli"
    assert settings.project_id == 4


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"ADMIN_API_URL": "localhost:8000"}, "http"),
        ({"ADMIN_API_URL": "ftp://x/api"}, "http"),
        ({"ADMIN_API_KEY": "  "}, "blank"),
        ({"ADMIN_USER_TOKEN": " "}, "blank"),
        ({"ENVIRONMENT_KEY": "a/b"}, "bare"),
        ({"ENVIRONMENT_KEY": " padded "}, "bare"),
        ({"ENVIRONMENT_KEY": ""}, "environment_key"),
        ({"PROJECT_ID": "0"}, "greater than or equal to 1"),
        ({"ADMIN_TIMEOUT_SECONDS": "0"}, "greater than 0"),
        ({"ALIASES": "challenger"}, "default_alias"),
        ({"ALIASES": "champion,champion"}, "unique"),
        ({"ALIASES": '["champion", " "]'}, "blank"),
        ({"ALIASES": '["champion", '}, "valid JSON"),
    ],
)
def test_validation_errors(
    env: pytest.MonkeyPatch, overrides: dict[str, str], message: str
) -> None:
    for key, value in overrides.items():
        env.setenv(f"MLFLOW_FLAGSMITH_{key}", value)
    with pytest.raises(ValidationError, match=message):
        load()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("champion,social", ["champion", "social"]),
        ('["champion","social"]', ["champion", "social"]),
        ("", None),
    ],
)
def test_aliases_parsing(env: pytest.MonkeyPatch, raw: str, expected: list[str] | None) -> None:
    env.setenv("MLFLOW_FLAGSMITH_ALIASES", raw)
    assert load().aliases == expected


def test_secrets_never_in_repr(env: pytest.MonkeyPatch) -> None:
    env.setenv("MLFLOW_FLAGSMITH_ADMIN_USER_TOKEN", "user-token-value")
    settings = load()
    text = repr(settings) + str(settings) + settings.model_dump_json()
    assert "not-a-real-key" not in text
    assert "user-token-value" not in text


def test_require_names_missing_settings(env: pytest.MonkeyPatch) -> None:
    settings = load()
    with pytest.raises(ConfigurationError, match="MODEL_NAME, MLFLOW_FLAGSMITH_PROJECT_ID"):
        settings.require("model_name", "project_id")
    env.setenv("MLFLOW_FLAGSMITH_MODEL_NAME", "m")
    load().require("model_name")
