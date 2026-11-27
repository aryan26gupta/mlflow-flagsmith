from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlflow_flagsmith.config import RouterSettings, ServeSettings

BASE_ENV = {
    "MLFLOW_FLAGSMITH_FLAGSMITH_ENVIRONMENT_KEY": "ser.super-secret-key",
    "MLFLOW_FLAGSMITH_MODEL_NAME": "sentiment-classifier",
    "MLFLOW_FLAGSMITH_FLAG_KEY": "sentiment-routing",
    "MLFLOW_FLAGSMITH_ALIASES": "champion,challenger,social",
}


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for key, value in BASE_ENV.items():
        monkeypatch.setenv(key, value)
    return monkeypatch


def test_defaults(env: pytest.MonkeyPatch) -> None:
    settings = RouterSettings()  # type: ignore[call-arg]  # fields come from the environment
    assert settings.aliases == ["champion", "challenger", "social"]
    assert settings.default_alias == "champion"
    assert settings.enable_events is True
    assert settings.enable_local_evaluation is True
    assert settings.environment_refresh_interval_seconds == 60
    assert settings.alias_refresh_interval_seconds == 30
    assert settings.shutdown_timeout_seconds == 10
    assert settings.events_max_buffer_items == 1000
    assert settings.events_flush_interval_seconds == 10
    assert settings.flagsmith_api_url is None
    assert settings.events_api_url is None
    assert settings.mlflow_tracking_uri is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("champion,challenger", ["champion", "challenger"]),
        (" champion , challenger ,", ["champion", "challenger"]),
        ('["champion", "social"]', ["champion", "social"]),
    ],
)
def test_alias_parsing(env: pytest.MonkeyPatch, raw: str, expected: list[str]) -> None:
    env.setenv("MLFLOW_FLAGSMITH_ALIASES", raw)
    assert RouterSettings().aliases == expected  # type: ignore[call-arg]  # env-provided


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"ALIASES": ""}, "aliases must not be empty"),
        ({"ALIASES": "champion,champion"}, "unique"),
        ({"ALIASES": "challenger,social"}, "default_alias"),
        ({"ALIASES": '["champion", '}, "valid JSON"),
        ({"ALIASES": '["champion", " "]'}, "blank"),
        ({"ENVIRONMENT_REFRESH_INTERVAL_SECONDS": "0"}, "greater than 0"),
        ({"ENVIRONMENT_REFRESH_INTERVAL_SECONDS": "-3"}, "greater than 0"),
        ({"ALIAS_REFRESH_INTERVAL_SECONDS": "0"}, "greater than 0"),
        ({"SHUTDOWN_TIMEOUT_SECONDS": "-1"}, "greater than 0"),
        ({"EVENTS_FLUSH_INTERVAL_SECONDS": "0"}, "greater than 0"),
        ({"EVENTS_MAX_BUFFER_ITEMS": "0"}, "greater than or equal to 1"),
        ({"FLAGSMITH_ENVIRONMENT_KEY": "   "}, "must not be blank"),
        ({"MODEL_NAME": ""}, "model_name"),
        ({"FLAG_KEY": ""}, "flag_key"),
    ],
)
def test_validation_errors(
    env: pytest.MonkeyPatch, overrides: dict[str, str], message: str
) -> None:
    for key, value in overrides.items():
        env.setenv(f"MLFLOW_FLAGSMITH_{key}", value)
    with pytest.raises(ValidationError, match=message):
        RouterSettings()  # type: ignore[call-arg]  # env-provided


def test_missing_required_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in BASE_ENV:
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValidationError) as excinfo:
        RouterSettings(_env_file=None)  # type: ignore[call-arg]  # intentionally missing
    missing = {err["loc"][0] for err in excinfo.value.errors()}
    assert missing == {"flagsmith_environment_key", "model_name", "flag_key", "aliases"}


def test_secret_not_in_repr_or_str(env: pytest.MonkeyPatch) -> None:
    settings = RouterSettings()  # type: ignore[call-arg]  # env-provided
    assert "super-secret" not in repr(settings)
    assert "super-secret" not in str(settings)
    assert "super-secret" not in settings.model_dump_json()
    assert settings.flagsmith_environment_key.get_secret_value() == "ser.super-secret-key"


def test_serve_settings_defaults(env: pytest.MonkeyPatch) -> None:
    settings = ServeSettings()  # type: ignore[call-arg]  # env-provided
    assert settings.host == "127.0.0.1"
    assert settings.port == 8080
    assert settings.max_in_flight == 32
    assert settings.max_body_bytes == 1_048_576
    assert settings.max_inputs == 64
    assert settings.retry_after_seconds == 1
    assert settings.log_level == "info"
    assert settings.aliases == ["champion", "challenger", "social"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"HOST": "   "}, "host"),
        ({"PORT": "0"}, "greater than or equal to 1"),
        ({"PORT": "70000"}, "less than or equal to 65535"),
        ({"MAX_IN_FLIGHT": "0"}, "greater than or equal to 1"),
        ({"MAX_BODY_BYTES": "0"}, "greater than or equal to 1"),
        ({"MAX_INPUTS": "0"}, "greater than or equal to 1"),
        ({"RETRY_AFTER_SECONDS": "-1"}, "greater than or equal to 0"),
        ({"LOG_LEVEL": "loud"}, "log_level"),
        ({"ALIASES": "champion,champion"}, "unique"),
        ({"ALIASES": ""}, "aliases must not be empty"),
    ],
)
def test_serve_settings_validation(
    env: pytest.MonkeyPatch, overrides: dict[str, str], message: str
) -> None:
    for key, value in overrides.items():
        env.setenv(f"MLFLOW_FLAGSMITH_{key}", value)
    with pytest.raises(ValidationError, match=message):
        ServeSettings()  # type: ignore[call-arg]  # env-provided


def test_serve_log_level_is_case_insensitive(env: pytest.MonkeyPatch) -> None:
    env.setenv("MLFLOW_FLAGSMITH_LOG_LEVEL", "INFO")
    assert ServeSettings().log_level == "info"  # type: ignore[call-arg]  # env-provided


def test_unit_suite_ignores_ambient_environment() -> None:
    """Regression: a sourced integration.env must not change unit-test outcomes.

    Runs the two tests that used to fail in a child pytest whose environment carries
    ambient ``MLFLOW_FLAGSMITH_*`` values.
    """
    env = {
        **os.environ,
        "MLFLOW_FLAGSMITH_EVENTS_API_URL": "http://ambient.invalid/api/",
        "MLFLOW_FLAGSMITH_FLAGSMITH_API_URL": "http://ambient.invalid/api/v1/",
        "MLFLOW_FLAGSMITH_FLAGSMITH_ENVIRONMENT_KEY": "ambient-key",
    }
    here = Path(__file__).parent
    result = subprocess.run(  # noqa: S603
        [
            sys.executable, "-m", "pytest", "-q", "--no-cov", "-p", "no:cacheprovider",
            f"{here / 'test_config.py'}::test_defaults",
            f"{here / 'test_flagsmith_adapter.py'}::test_build_client_kwargs",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
