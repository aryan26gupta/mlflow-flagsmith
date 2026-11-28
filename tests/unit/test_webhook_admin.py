"""``webhook register`` planning and the CLI dry-run / apply contract."""

from __future__ import annotations

import json

import pytest

from mlflow_flagsmith.admin_models import EnvironmentWebhook
from mlflow_flagsmith.errors import ConfigurationError
from mlflow_flagsmith.webhook_admin import plan_register
from tests.unit.test_cli import BASE, Harness

URL = "https://hooks.example.com/webhooks/flagsmith"
WEBHOOK_SECRET = "whsec-register"  # noqa: S105


@pytest.fixture(autouse=True)
def admin_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ADMIN_API_URL", "http://localhost:8000/api/v1/")
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ADMIN_API_KEY", "master.webhook-admin-secret")


def test_plan_create_update_and_noop_never_embeds_the_secret() -> None:
    created = plan_register((), url=URL, secret=WEBHOOK_SECRET)
    assert created.changes[0].action == "create"  # type: ignore[attr-defined]
    assert WEBHOOK_SECRET not in created.changes[0].describe()
    assert WEBHOOK_SECRET not in json.dumps(created.to_dict())

    same = EnvironmentWebhook(4, URL, True, WEBHOOK_SECRET)
    assert plan_register((same,), url=URL, secret=WEBHOOK_SECRET).changes == ()

    disabled = EnvironmentWebhook(4, URL, False, WEBHOOK_SECRET)
    updated = plan_register((disabled,), url=URL, secret=WEBHOOK_SECRET)
    assert updated.changes[0].action == "update"  # type: ignore[attr-defined]
    assert updated.changes[0].secret_changes is False  # type: ignore[attr-defined]

    rotated = plan_register((same,), url=URL, secret="other")  # noqa: S106
    assert rotated.changes[0].secret_changes is True  # type: ignore[attr-defined]
    assert "other" not in rotated.changes[0].describe()

    duplicates = (
        EnvironmentWebhook(9, URL, True, "a"),
        EnvironmentWebhook(3, URL, False, "b"),
    )
    planned = plan_register(duplicates, url=URL, secret="b")  # noqa: S106
    assert planned.changes[0].webhook_id == 3  # type: ignore[attr-defined]
    assert planned.notes


def test_invalid_url_is_a_configuration_error() -> None:
    code, _out, err = Harness().run("webhook", "register", *BASE, "--url", "not a url")
    assert code == 1
    assert "--url" in err


def test_dry_run_does_not_create_and_warns_when_the_secret_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MLFLOW_FLAGSMITH_WEBHOOK_SECRET", raising=False)
    harness = Harness()
    code, out, _err = harness.run("webhook", "register", *BASE, "--url", URL)
    assert code == 3
    assert "create environment webhook" in out
    assert "WEBHOOK_SECRET" in out
    assert "create_environment_webhook" not in harness.admin.calls


def test_apply_without_secret_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_FLAGSMITH_WEBHOOK_SECRET", raising=False)
    code, _out, err = Harness().run("webhook", "register", *BASE, "--url", URL, "--apply")
    assert code == 1
    assert "WEBHOOK_SECRET" in err
    assert WEBHOOK_SECRET not in err


def test_apply_creates_then_is_a_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_FLAGSMITH_WEBHOOK_SECRET", WEBHOOK_SECRET)
    harness = Harness()
    code, out, err = harness.run("webhook", "register", *BASE, "--url", URL, "--apply")
    assert code == 0, err
    assert "Applied" in out
    assert WEBHOOK_SECRET not in out
    stored = harness.admin.webhooks["env-key"]
    assert stored[0].url == URL
    assert stored[0].secret == WEBHOOK_SECRET
    assert "create_environment_webhook" in harness.admin.calls

    again, text, _err = harness.run("webhook", "register", *BASE, "--url", URL, "--apply")
    assert again == 0
    assert "No changes" in text
    assert harness.admin.calls.count("create_environment_webhook") == 1


def test_allow_unsigned_apply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_FLAGSMITH_WEBHOOK_SECRET", raising=False)
    harness = Harness()
    code, _out, err = harness.run(
        "webhook", "register", *BASE, "--url", URL, "--allow-unsigned", "--apply"
    )
    assert code == 0, err
    assert harness.admin.webhooks["env-key"][0].secret == ""


def test_json_output_has_no_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_FLAGSMITH_WEBHOOK_SECRET", WEBHOOK_SECRET)
    code, out, _err = Harness().run("webhook", "register", *BASE, "--url", URL, "--output", "json")
    assert code == 3
    document = json.loads(out)
    assert document["command"] == "webhook register"
    assert WEBHOOK_SECRET not in out


def test_configuration_error_type_is_the_cli_error() -> None:
    assert issubclass(ConfigurationError, Exception)
