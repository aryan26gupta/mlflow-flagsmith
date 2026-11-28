from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
import requests
from pydantic import SecretStr

from mlflow_flagsmith.adapters.flagsmith_admin import (
    AdminCredential,
    FlagsmithAdminClient,
    FlagsmithExperimentLookup,
    FlagsmithFlagStateLookup,
    credential_from_settings,
)
from mlflow_flagsmith.admin_models import (
    Allocation,
    FeatureEnvState,
    MetricAttachment,
    MvOption,
    NewExperiment,
    ServerInfo,
)
from mlflow_flagsmith.config import AdminSettings
from mlflow_flagsmith.errors import (
    ConfigurationError,
    FlagsmithAdminError,
    FlagsmithAuthError,
    FlagsmithConflictError,
    FlagsmithNotFoundError,
)

SECRET = "master.SUPER-SECRET-VALUE"  # noqa: S105  (fake test credential)


class FakeResponse:
    def __init__(self, status: int = 200, body: Any = None, *, text: str | None = None) -> None:
        self.status_code = status
        self._body = body
        self.content = (
            text if text is not None else json.dumps(body) if body is not None else ""
        ).encode()

    def json(self) -> Any:
        if not self.content:
            raise ValueError("empty")
        return json.loads(self.content)


class FakeSession(requests.Session):
    """Records requests and replays queued responses (or raises queued exceptions)."""

    def __init__(self, *responses: FakeResponse | Exception) -> None:
        super().__init__()
        self.queue = list(responses)
        self.calls: list[dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> Any:  # type: ignore[override]
        self.calls.append({"method": method, "url": url, **kwargs})
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make(
    *responses: FakeResponse | Exception, scheme: str = "api-key"
) -> tuple[FlagsmithAdminClient, FakeSession]:
    session = FakeSession(*responses)
    credential = AdminCredential(scheme, SecretStr(SECRET))  # type: ignore[arg-type]
    return FlagsmithAdminClient(
        "http://flag/api/v1/", credential, timeout_seconds=7, session=session
    ), session


OPTION = {
    "id": 5,
    "type": "unicode",
    "string_value": "social",
    "key": "social",
    "default_percentage_allocation": 0.0,
    "integer_value": None,
    "boolean_value": None,
}
FEATURE = {
    "id": 2,
    "name": "flag",
    "type": "MULTIVARIATE",
    "initial_value": "champion",
    "multivariate_options": [OPTION],
}
STATE = {
    "id": 9,
    "feature": 2,
    "enabled": True,
    "feature_state_value": "champion",
    "identity": None,
    "feature_segment": None,
    "multivariate_feature_state_values": [
        {"id": 11, "multivariate_feature_option": 5, "percentage_allocation": 10.0}
    ],
}
WAREHOUSE = {
    "id": 3,
    "warehouse_type": "postgres",
    "status": "connected",
    "status_detail": None,
    "name": "w",
    "config": {"source": "flagsmith_database"},
}
EXPERIMENT = {
    "id": 4,
    "name": "e",
    "feature": FEATURE,
    "status": "running",
    "metrics": [{"metric": 1, "metric_name": "m", "expected_direction": "increase"}],
    "rollout_decision": None,
    "started_at": "t0",
    "ended_at": None,
}


@pytest.mark.parametrize(
    ("scheme", "header"),
    [("api-key", f"Api-Key {SECRET}"), ("token", f"Token {SECRET}")],
)
def test_auth_header_and_timeout_on_every_call(scheme: str, header: str) -> None:
    client, session = make(
        FakeResponse(200, {"id": 1, "api_key": "k", "name": "n", "project": 3}), scheme=scheme
    )
    env = client.get_environment("k")
    assert env.project_id == 3
    (call,) = session.calls
    assert call["url"] == "http://flag/api/v1/environments/k/"
    assert call["headers"] == {"Authorization": header}
    assert call["timeout"] == 7


def test_credential_repr_hides_secret() -> None:
    assert SECRET not in repr(AdminCredential("api-key", SecretStr(SECRET)))


@pytest.mark.parametrize(
    ("status", "exc"),
    [
        (401, FlagsmithAuthError),
        (403, FlagsmithAuthError),
        (404, FlagsmithNotFoundError),
        (409, FlagsmithConflictError),
        (400, FlagsmithAdminError),
        (500, FlagsmithAdminError),
    ],
)
def test_error_mapping(status: int, exc: type[FlagsmithAdminError]) -> None:
    client, _ = make(FakeResponse(status, {"detail": f"bad {SECRET} thing"}))
    with pytest.raises(exc) as info:
        client.get_environment("k")
    assert type(info.value) is exc
    assert info.value.status_code == status
    assert info.value.method == "GET"
    assert SECRET not in str(info.value)
    assert "***" in str(info.value)


def test_non_json_error_body_is_summarised() -> None:
    client, _ = make(FakeResponse(500, text="<html>boom</html>"))
    with pytest.raises(FlagsmithAdminError, match="non-JSON"):
        client.get_environment("k")


def test_transport_error_has_no_status_and_no_secret() -> None:
    client, _ = make(requests.ConnectTimeout(f"timed out talking with {SECRET}"))
    with pytest.raises(FlagsmithAdminError) as info:
        client.get_environment("k")
    assert info.value.status_code is None
    assert SECRET not in str(info.value)
    assert "ConnectTimeout" in str(info.value)


def test_non_json_success_body_raises() -> None:
    client, _ = make(FakeResponse(200, text="nope"))
    with pytest.raises(FlagsmithAdminError, match="non-JSON"):
        client.get_environment("k")


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.get_environment("k"),
        lambda c: c.list_environments(1),
        lambda c: c.list_warehouses("k"),
    ],
)
def test_malformed_payloads_raise_admin_error(call: Callable[[FlagsmithAdminClient], Any]) -> None:
    client, _ = make(FakeResponse(200, {"unexpected": True}))
    with pytest.raises(FlagsmithAdminError, match="unexpected Admin API response"):
        call(client)


def test_find_feature_paginates_and_matches_exact_name() -> None:
    page1 = {"next": "http://x?page=2", "results": [{**FEATURE, "id": 1, "name": "flag-other"}]}
    page2 = {"next": None, "results": [FEATURE]}
    client, session = make(FakeResponse(200, page1), FakeResponse(200, page2))
    feature = client.find_feature(3, "flag")
    assert feature is not None
    assert (feature.id, feature.type, feature.initial_value) == (2, "MULTIVARIATE", "champion")
    assert feature.options[0].key == "social"
    assert [c["params"] for c in session.calls] == [
        {"search": "flag", "page": 1},
        {"search": "flag", "page": 2},
    ]
    assert session.calls[0]["url"].endswith("/projects/3/features/")


def test_find_feature_returns_none_when_absent() -> None:
    client, _ = make(FakeResponse(200, {"next": None, "results": []}))
    assert client.find_feature(3, "flag") is None


def test_get_environment_state_ignores_overrides() -> None:
    override = {**STATE, "id": 10, "feature_segment": 4}
    client, session = make(FakeResponse(200, {"next": None, "results": [override, STATE]}))
    state = client.get_environment_state("k", 2)
    assert state is not None
    assert state.id == 9
    assert state.allocations == (Allocation(11, 5, 10.0),)
    assert session.calls[0]["params"] == {"feature": 2, "page": 1}


def test_get_environment_state_none() -> None:
    client, _ = make(FakeResponse(200, {"next": None, "results": []}))
    assert client.get_environment_state("k", 2) is None


def test_create_feature_payload() -> None:
    client, session = make(FakeResponse(201, {**FEATURE, "multivariate_options": []}))
    feature = client.create_feature(3, "flag", "champion")
    assert feature.options == ()
    assert session.calls[0]["json"] == {
        "name": "flag",
        "type": "MULTIVARIATE",
        "initial_value": "champion",
    }


def test_create_and_update_option_payloads() -> None:
    client, session = make(FakeResponse(201, OPTION), FakeResponse(200, OPTION))
    client.create_option(3, 2, "social", "social")
    option = MvOption(5, None, "social", "unicode", 0.0)
    client.update_option(3, 2, option, "social", "social")
    create, update = session.calls
    assert create["method"] == "POST" and create["url"].endswith(
        "/projects/3/features/2/mv-options/"
    )
    assert create["json"] == {
        "feature": 2,
        "type": "unicode",
        "string_value": "social",
        "key": "social",
        "default_percentage_allocation": 0,
    }
    assert update["method"] == "PUT" and update["url"].endswith("/mv-options/5/")
    assert update["json"]["key"] == "social"
    assert update["json"]["default_percentage_allocation"] == 0.0


def test_delete_option_handles_204() -> None:
    client, session = make(FakeResponse(204))
    client.delete_option(3, 2, 5)
    assert session.calls[0]["method"] == "DELETE"


def test_update_environment_state_uses_put_with_ids_and_rereads() -> None:
    client, session = make(
        FakeResponse(200, {"id": 9}), FakeResponse(200, {"next": None, "results": [STATE]})
    )
    state = FeatureEnvState(
        9, 2, True, "champion", (Allocation(11, 5, 10.0), Allocation(12, 6, 0.0))
    )
    client.update_environment_state("k", state, enabled=False, percentages={5: 20.0})
    put = session.calls[0]
    assert put["method"] == "PUT" and put["url"].endswith("/environments/k/featurestates/9/")
    assert put["json"] == {
        "feature": 2,
        "enabled": False,
        "feature_state_value": "champion",
        "multivariate_feature_state_values": [
            {"id": 11, "multivariate_feature_option": 5, "percentage_allocation": 20.0},
            {"id": 12, "multivariate_feature_option": 6, "percentage_allocation": 0.0},
        ],
    }


def test_update_environment_state_fails_if_state_vanishes() -> None:
    client, _ = make(FakeResponse(200, {"id": 9}), FakeResponse(200, {"next": None, "results": []}))
    state = FeatureEnvState(9, 2, True, "champion", ())
    with pytest.raises(FlagsmithAdminError, match="vanished"):
        client.update_environment_state("k", state, enabled=True, percentages={})


def test_warehouse_calls() -> None:
    client, session = make(
        FakeResponse(200, [WAREHOUSE]),
        FakeResponse(201, WAREHOUSE),
        FakeResponse(200, WAREHOUSE),
        FakeResponse(200, WAREHOUSE),
    )
    (listed,) = client.list_warehouses("k")
    assert listed.config == {"source": "flagsmith_database"}
    client.create_warehouse("k", "postgres", {"source": "flagsmith_database"}, "n")
    client.update_warehouse("k", 3, "postgres", {"source": "flagsmith_database"})
    tested = client.test_warehouse("k", 3)
    assert tested.status == "connected"
    lst, create, patch, test = session.calls
    assert lst["params"] == {"exclude_event_stats": "true"}
    assert create["json"] == {
        "warehouse_type": "postgres",
        "config": {"source": "flagsmith_database"},
        "name": "n",
    }
    assert patch["method"] == "PATCH" and patch["url"].endswith("/warehouse-connections/3/")
    assert test["method"] == "POST" and test["url"].endswith("/3/test-warehouse-connection/")


def test_metric_calls() -> None:
    metric = {
        "id": 1,
        "name": "m",
        "aggregation": "mean",
        "direction": "up",
        "definition": {"version": 1, "event": "thumbs_up"},
    }
    client, session = make(
        FakeResponse(200, {"next": None, "results": [metric]}), FakeResponse(201, metric)
    )
    (listed,) = client.list_metrics("k")
    assert listed.event == "thumbs_up"
    client.create_metric("k", "m", "thumbs_up", "mean", "up")
    assert session.calls[1]["json"] == {
        "name": "m",
        "aggregation": "mean",
        "direction": "up",
        "definition": {"version": 1, "event": "thumbs_up"},
    }
    assert session.calls[1]["url"].endswith("/environments/k/experiment-metrics/")


def test_experiment_calls_and_bare_feature_id() -> None:
    created = {"id": 4, "name": "e", "feature": 2, "status": "created"}
    client, session = make(
        FakeResponse(200, {"next": None, "results": [EXPERIMENT]}),
        FakeResponse(201, created),
        FakeResponse(200, EXPERIMENT),
        FakeResponse(200, {**EXPERIMENT, "status": "completed"}),
        FakeResponse(200, {**EXPERIMENT, "status": "completed"}),
    )
    (listed,) = client.list_experiments("k")
    assert (listed.feature_name, listed.metrics[0].expected_direction) == ("flag", "increase")
    assert listed.environment_key == "k"
    spec = NewExperiment(
        2, "e", "h", "champion", 80.0, {5: 10.0}, (MetricAttachment(1, "increase"),)
    )
    made = client.create_experiment("k", spec)
    assert (made.feature_id, made.feature_name) == (2, "")
    client.start_experiment("k", 4)
    client.complete_experiment("k", 4, "variant", 5)
    client.complete_experiment("k", 4, "control", None)
    _, create, start, complete_variant, complete_control = session.calls
    assert create["json"] == {
        "feature": 2,
        "name": "e",
        "hypothesis": "h",
        "metrics": [{"metric": 1, "expected_direction": "increase"}],
        "experiment_rollout": {
            "enabled": True,
            "rollout_percentage": 80.0,
            "feature_state_value": {"type": "string", "value": "champion"},
            "multivariate_feature_state_values": [
                {"multivariate_feature_option": 5, "percentage_allocation": 10.0}
            ],
        },
    }
    assert start["url"].endswith("/experiments/4/start/")
    assert complete_variant["json"] == {"rollout_decision": "variant", "rollout_variant": 5}
    assert complete_control["json"] == {"rollout_decision": "control"}


def test_experiment_cohort_uses_the_detail_rollout() -> None:
    detail = {
        **EXPERIMENT,
        "experiment_rollout": {
            "enabled": True,
            "rollout_percentage": 40,
            "feature_state_value": {"type": "string", "value": "champion"},
            "multivariate_feature_state_values": [
                {"multivariate_feature_option": 5, "percentage_allocation": 10}
            ],
        },
    }
    completed = {**EXPERIMENT, "id": 3, "status": "completed", "ended_at": "t1"}
    client, session = make(
        FakeResponse(200, {"next": None, "results": [EXPERIMENT, completed]}),
        FakeResponse(200, detail),
    )
    found = FlagsmithExperimentLookup(client, "k").experiments_for_feature("flag")
    running = next(item for item in found if item.status == "running")
    closed = next(item for item in found if item.status == "completed")
    assert running.rollout_percentage == 40
    assert running.control_value == "champion"
    assert running.variants == (("social", 10.0),)
    assert closed.rollout_percentage is None and closed.variants == ()
    detail_gets = [call for call in session.calls if call["url"].endswith("/experiments/4/")]
    assert len(detail_gets) == 1


def test_results_null_and_present() -> None:
    present = {
        "results": {
            "as_of": "t",
            "is_final": False,
            "payload": {
                "srm_p_value": 0.4,
                "metrics": [
                    {
                        "metric_id": 1,
                        "variants": {"control": {"n": 3}},
                        "inference": {"challenger": None},
                    }
                ],
            },
        }
    }
    client, _ = make(FakeResponse(200, {"results": None}), FakeResponse(200, present))
    assert client.get_experiment_results("k", 4) is None
    results = client.get_experiment_results("k", 4)
    assert results is not None
    assert results.srm_p_value == 0.4
    assert results.metrics[0].variants == {"control": {"n": 3}}


def test_close_only_closes_owned_session() -> None:
    client, session = make()
    client.close()  # injected session: must stay open
    owned = FlagsmithAdminClient("http://x", AdminCredential("api-key", SecretStr("s")))
    owned.close()
    assert session.calls == []


ENV = {
    "MLFLOW_FLAGSMITH_ADMIN_API_URL": "http://localhost:8000/api/v1/",
    "MLFLOW_FLAGSMITH_ADMIN_API_KEY": SECRET,
    "MLFLOW_FLAGSMITH_ENVIRONMENT_KEY": "envkey",
}


def test_credential_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    settings = AdminSettings()  # type: ignore[call-arg]
    assert credential_from_settings(settings, "api-key").header_value() == f"Api-Key {SECRET}"
    with pytest.raises(ConfigurationError, match="ADMIN_USER_TOKEN"):
        credential_from_settings(settings, "token")
    with_token = AdminSettings(admin_user_token=SecretStr("utok"))  # type: ignore[call-arg]
    assert credential_from_settings(with_token, "token").header_value() == "Token utok"
    client = FlagsmithAdminClient.from_settings(settings)
    client.close()


# -- server info (<host>/version/) ------------------------------------------------


def test_get_server_info_uses_host_root_and_same_timeout() -> None:
    client, session = make(
        FakeResponse(
            200,
            {
                "image_tag": "2.295.2",
                "experimentation_enabled": True,
                "is_saas": False,
                "package_versions": {".": "2.295.2"},
            },
        )
    )
    assert client.get_server_info() == ServerInfo("2.295.2", True, False)
    (call,) = session.calls
    assert call["url"] == "http://flag/version/"  # host root, not under /api/v1
    assert call["timeout"] == 7


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({}, ServerInfo(None, None, None)),
        ({"image_tag": 5, "experimentation_enabled": "yes"}, ServerInfo(None, None, None)),
        (
            {"image_tag": "latest", "experimentation_enabled": False},
            ServerInfo("latest", False, None),
        ),
    ],
)
def test_get_server_info_tolerates_missing_or_odd_fields(body: Any, expected: ServerInfo) -> None:
    client, _ = make(FakeResponse(200, body))
    assert client.get_server_info() == expected


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(200, ["not", "an", "object"]),
        FakeResponse(200, text="<html>"),
        FakeResponse(404, {"detail": "no"}),
    ],
)
def test_get_server_info_errors_are_admin_errors(response: FakeResponse) -> None:
    client, _ = make(response)
    with pytest.raises(FlagsmithAdminError):
        client.get_server_info()


def test_get_server_info_transport_error_and_redaction() -> None:
    client, _ = make(requests.ConnectionError(SECRET))
    with pytest.raises(FlagsmithAdminError) as caught:
        client.get_server_info()
    assert SECRET not in str(caught.value)


WEBHOOK = {"id": 8, "url": "https://hooks.example.com/hook", "enabled": True, "secret": "whsec"}


def test_environment_webhook_list_create_and_update() -> None:
    client, session = make(
        FakeResponse(200, [WEBHOOK]),
        FakeResponse(201, WEBHOOK),
        FakeResponse(200, {**WEBHOOK, "enabled": False}),
    )
    listed = client.list_environment_webhooks("env")
    assert listed[0].id == 8
    assert listed[0].secret == "whsec"  # noqa: S105
    assert "whsec" not in repr(listed[0])
    created = client.create_environment_webhook("env", WEBHOOK["url"], "whsec")
    assert created.url == WEBHOOK["url"]
    updated = client.update_environment_webhook("env", 8, WEBHOOK["url"], "whsec", enabled=False)
    assert updated.enabled is False
    assert session.calls[0]["method"] == "GET"
    assert session.calls[0]["url"].endswith("/environments/env/webhooks/")
    assert session.calls[1]["method"] == "POST"
    assert session.calls[1]["json"]["secret"] == "whsec"  # noqa: S105
    assert session.calls[2]["method"] == "PUT"
    assert session.calls[2]["url"].endswith("/webhooks/8/")


def test_flag_state_lookup_joins_raw_option_values() -> None:
    option = {**OPTION, "string_value": '{"alias": "social"}'}
    feature = {**FEATURE, "multivariate_options": [option]}
    client, session = make(
        FakeResponse(200, {"id": 1, "api_key": "k", "name": "n", "project": 3}),
        FakeResponse(200, {"next": None, "results": [feature]}),
        FakeResponse(200, {"next": None, "results": [STATE]}),
    )
    found = FlagsmithFlagStateLookup(client, "k").environment_default("flag")
    assert found.enabled is True
    assert found.control_value == "champion"
    assert found.variants == (('{"alias": "social"}', 10.0),)
    assert session.calls[1]["url"].endswith("/projects/3/features/")
    assert session.calls[2]["params"] == {"feature": 2, "page": 1}


def test_flag_state_lookup_reports_a_missing_feature_or_state() -> None:
    env = FakeResponse(200, {"id": 1, "api_key": "k", "name": "n", "project": 3})
    missing_feature, _ = make(env, FakeResponse(200, {"next": None, "results": []}))
    with pytest.raises(FlagsmithAdminError, match="not found"):
        FlagsmithFlagStateLookup(missing_feature, "k").environment_default("flag")
    missing_state, _ = make(
        FakeResponse(200, {"id": 1, "api_key": "k", "name": "n", "project": 3}),
        FakeResponse(200, {"next": None, "results": [FEATURE]}),
        FakeResponse(200, {"next": None, "results": []}),
    )
    with pytest.raises(FlagsmithAdminError, match="not found"):
        FlagsmithFlagStateLookup(missing_state, "k").environment_default("flag")


def test_flag_state_lookup_wraps_admin_errors() -> None:
    client, _session = make(FakeResponse(503, {"detail": "unavailable"}))
    with pytest.raises(FlagsmithAdminError, match="environment default for 'flag'") as caught:
        FlagsmithFlagStateLookup(client, "k").environment_default("flag")
    assert caught.value.__cause__ is not None
    assert caught.value.status_code == 503


def test_webhook_errors_redact_the_webhook_secret() -> None:
    client, _session = make(FakeResponse(400, {"detail": "bad url whsec-super"}))
    with pytest.raises(FlagsmithAdminError) as caught:
        client.create_environment_webhook("env", "http://x", "whsec-super")
    assert "whsec-super" not in str(caught.value)
    assert "***" in str(caught.value)
