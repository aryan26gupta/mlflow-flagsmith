"""Run context provider: in and out of context, split fetch, and the entry point."""

from __future__ import annotations

import importlib.metadata

import pytest
from pydantic import SecretStr

from mlflow_flagsmith.admin_models import Allocation, Feature, FeatureEnvState, MvOption
from mlflow_flagsmith.config import AdminSettings
from mlflow_flagsmith.context import FlagsmithRunContextProvider, _make_client
from mlflow_flagsmith.errors import FlagsmithAdminError
from mlflow_flagsmith.identity import identity_hash

FLAG = "sentiment-routing"
MODEL = "sentiment-classifier"
API_KEY = "master.context-secret"


class _FakeClient:
    def __init__(self, *, fail: Exception | None = None, timeout: float = 0) -> None:
        self.fail = fail
        self.timeout = timeout
        self.closed = False

    def get_environment(self, environment_key: str) -> object:
        if self.fail:
            raise self.fail
        from mlflow_flagsmith.admin_models import EnvironmentInfo

        return EnvironmentInfo(1, environment_key, "production", 1)

    def find_feature(self, project_id: int, name: str) -> Feature | None:
        if name != FLAG:
            return None
        return Feature(
            4,
            name,
            "MULTIVARIATE",
            "champion",
            (
                MvOption(9, "challenger", "challenger", "unicode", 0),
                MvOption(10, "social", "social", "unicode", 0),
            ),
        )

    def get_environment_state(self, environment_key: str, feature_id: int) -> FeatureEnvState:
        return FeatureEnvState(
            1,
            feature_id,
            True,
            "champion",
            (Allocation(1, 9, 20), Allocation(2, 10, 10)),
        )

    def close(self) -> None:
        self.closed = True


def _configure(monkeypatch: pytest.MonkeyPatch, **extra: str) -> None:
    monkeypatch.setenv("MLFLOW_FLAGSMITH_FLAG_KEY", FLAG)
    monkeypatch.setenv("MLFLOW_FLAGSMITH_MODEL_NAME", MODEL)
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ALIASES", "champion,challenger,social")
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ENVIRONMENT_NAME", "production")
    monkeypatch.setenv("MLFLOW_FLAGSMITH_WEBHOOK_SECRET", "whsec-do-not-leak")
    for key, value in extra.items():
        monkeypatch.setenv(key, value)


def test_out_of_context_without_flag_or_model(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FlagsmithRunContextProvider()
    assert provider.in_context() is False
    assert provider.tags() == {}
    monkeypatch.setenv("MLFLOW_FLAGSMITH_FLAG_KEY", FLAG)
    assert provider.in_context() is False
    monkeypatch.delenv("MLFLOW_FLAGSMITH_FLAG_KEY")
    monkeypatch.setenv("MLFLOW_FLAGSMITH_MODEL_NAME", MODEL)
    assert provider.in_context() is False


def test_in_context_static_tags_omit_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch)
    provider = FlagsmithRunContextProvider()
    assert provider.in_context() is True
    tags = provider.tags()
    assert tags["flagsmith.flag_key"] == FLAG
    assert tags["flagsmith.model_name"] == MODEL
    assert tags["flagsmith.default_alias"] == "champion"
    assert tags["flagsmith.aliases"] == "champion,challenger,social"
    assert tags["flagsmith.environment_name"] == "production"
    assert "flagsmith.split" not in tags
    rendered = " ".join(tags.values())
    assert "whsec-do-not-leak" not in rendered
    assert API_KEY not in rendered


def test_invalid_settings_stay_out_of_context(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch, MLFLOW_FLAGSMITH_ALIASES="champion,champion")
    provider = FlagsmithRunContextProvider()
    assert provider.in_context() is False
    assert provider.tags() == {}


def test_fetch_split_success_failure_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(
        monkeypatch,
        MLFLOW_FLAGSMITH_CONTEXT_FETCH_SPLIT="true",
        MLFLOW_FLAGSMITH_CONTEXT_FETCH_TIMEOUT_SECONDS="0.2",
        MLFLOW_FLAGSMITH_ADMIN_API_URL="http://localhost:8000/api/v1",
        MLFLOW_FLAGSMITH_ADMIN_API_KEY=API_KEY,
        MLFLOW_FLAGSMITH_ENVIRONMENT_KEY="env-key",
        MLFLOW_FLAGSMITH_PROJECT_ID="1",
    )
    seen: dict[str, float] = {}

    def factory(settings: AdminSettings, timeout: float) -> _FakeClient:
        seen["timeout"] = timeout
        assert settings.admin_api_key.get_secret_value() == API_KEY
        return _FakeClient(timeout=timeout)

    monkeypatch.setattr("mlflow_flagsmith.context._make_client", factory)
    tags = FlagsmithRunContextProvider().tags()
    assert seen["timeout"] == 0.2
    assert tags["flagsmith.split"] == '{"challenger":20,"champion":70,"social":10}'
    assert tags["flagsmith.enabled"] == "true"
    assert tags["flagsmith.environment_name"] == "production"
    assert API_KEY not in " ".join(tags.values())

    monkeypatch.setattr(
        "mlflow_flagsmith.context._make_client",
        lambda settings, timeout: _FakeClient(fail=FlagsmithAdminError("down")),
    )
    failed = FlagsmithRunContextProvider().tags()
    assert "flagsmith.split" not in failed
    assert failed["flagsmith.flag_key"] == FLAG

    monkeypatch.setattr(
        "mlflow_flagsmith.context._make_client",
        lambda settings, timeout: _FakeClient(fail=TimeoutError("timed out")),
    )
    timed_out = FlagsmithRunContextProvider().tags()
    assert "flagsmith.split" not in timed_out
    assert timed_out["flagsmith.model_name"] == MODEL


def test_fetch_without_project_skips_the_client(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(
        monkeypatch,
        MLFLOW_FLAGSMITH_CONTEXT_FETCH_SPLIT="true",
        MLFLOW_FLAGSMITH_ADMIN_API_URL="http://localhost:8000/api/v1",
        MLFLOW_FLAGSMITH_ADMIN_API_KEY=API_KEY,
        MLFLOW_FLAGSMITH_ENVIRONMENT_KEY="env-key",
    )

    def factory(settings: AdminSettings, timeout: float) -> _FakeClient:
        raise AssertionError("client should not be built without a project id")

    monkeypatch.setattr("mlflow_flagsmith.context._make_client", factory)
    tags = FlagsmithRunContextProvider().tags()
    assert "flagsmith.split" not in tags
    assert tags["flagsmith.flag_key"] == FLAG


def test_make_client_forwards_the_timeout() -> None:
    settings = AdminSettings(
        admin_api_url="http://localhost:8000/api/v1",
        admin_api_key=SecretStr(API_KEY),
        environment_key="env-key",
    )
    client = _make_client(settings, 0.25)
    try:
        assert client._timeout == 0.25
    finally:
        client.close()


def test_entry_point_is_discoverable() -> None:
    import warnings

    import mlflow.tracking.context.registry as registry

    matches = [
        entry
        for entry in importlib.metadata.entry_points(group="mlflow.run_context_provider")
        if entry.name == "flagsmith"
    ]
    assert len(matches) == 1
    assert matches[0].value == "mlflow_flagsmith.context:FlagsmithRunContextProvider"
    loaded = matches[0].load()
    assert loaded is FlagsmithRunContextProvider
    # MLflow constructs the provider with no arguments while importing itself.
    assert loaded().in_context() is False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        registry._run_context_provider_registry.register_entrypoints()
    assert not [item for item in caught if "flagsmith" in str(item.message)]
    registered = list(registry._run_context_provider_registry)
    assert any(isinstance(provider, FlagsmithRunContextProvider) for provider in registered)


def test_actor_hash_helper_is_stable() -> None:
    assert identity_hash("operator@example.com") == identity_hash("operator@example.com")
    assert len(identity_hash("operator@example.com")) == 12
