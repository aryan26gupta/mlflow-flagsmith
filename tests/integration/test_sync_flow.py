"""Phase 3 end-to-end flow against a real local Flagsmith (Experimentation enabled).

Run with ``RUN_INTEGRATION=1`` after ``source .flagsmith-local/integration.env``.
Everything is created in a fresh organisation per test and deleted afterwards.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
import requests
import structlog
from pydantic import SecretStr

from mlflow_flagsmith.adapters.flagsmith_admin import AdminCredential, FlagsmithAdminClient
from mlflow_flagsmith.cli import main
from mlflow_flagsmith.warehouse import is_flagsmith_database
from tests.integration.flagsmith_sandbox import Sandbox, make_registry, make_sandbox

pytestmark = pytest.mark.integration

MODEL = "sentiment-classifier"
FLAG = "sentiment-routing"


@pytest.fixture
def sandbox() -> Iterator[Sandbox]:
    yield from make_sandbox()


@pytest.fixture
def tracking_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    # MLflow's telemetry consumer thread would trip the thread-leak guard.
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("DO_NOT_TRACK", "true")
    return make_registry(tmp_path, MODEL)


@pytest.fixture
def cli(
    sandbox: Sandbox,
    tracking_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ADMIN_API_URL", sandbox.api_url + "/")
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ADMIN_API_KEY", sandbox.master_key)
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ADMIN_USER_TOKEN", sandbox.user_token)
    for name in ("ENVIRONMENT_KEY", "PROJECT_ID", "MODEL_NAME", "FLAG_KEY", "ALIASES"):
        monkeypatch.delenv(f"MLFLOW_FLAGSMITH_{name}", raising=False)
    common = [
        "--environment-key", sandbox.environment_key,
        "--project-id", str(sandbox.project_id),
        "--model-name", MODEL,
        "--flag-key", FLAG,
        "--mlflow-tracking-uri", tracking_uri,
        "--events-api-url", sandbox.sdk_events_url,
    ]  # fmt: skip

    def run(*argv: str, json_output: bool = False) -> tuple[int, str]:
        extra = ["--output", "json"] if json_output else []
        code = main([*argv, *common, *extra])
        return code, capsys.readouterr().out

    return run


@pytest.fixture
def admin(sandbox: Sandbox) -> Iterator[FlagsmithAdminClient]:
    # Silent logger: the test's own admin calls must not pollute the CLI output we assert on.
    silent = structlog.make_filtering_bound_logger(logging.CRITICAL)(
        structlog.ReturnLoggerFactory()(), [], {}
    )
    client = FlagsmithAdminClient(
        sandbox.api_url, AdminCredential("api-key", SecretStr(sandbox.master_key)), logger=silent
    )
    yield client
    client.close()


def post_empty_sdk_batch(sandbox: Sandbox) -> int:
    """POST an empty batch to the self-hosted SDK events endpoint; 404 means 'wrong mode'."""
    response = requests.post(
        f"{sandbox.api_url}/events",
        headers={"X-Environment-Key": sandbox.environment_key},
        json={"events": []},
        timeout=20,
    )
    return response.status_code


def test_warehouse_ensure_fixes_the_flagsmith_type_trap(
    sandbox: Sandbox,
    admin: FlagsmithAdminClient,
    cli,  # type: ignore[no-untyped-def]
) -> None:
    key = sandbox.environment_key
    wrong = admin.create_warehouse(key, "flagsmith", {}, "Flagsmith")
    assert wrong.warehouse_type == "flagsmith"
    assert post_empty_sdk_batch(sandbox) == 404  # events silently dropped in this mode

    code, out = cli("doctor")
    assert code == 1 and "[FAIL] warehouse" in out

    code, out = cli("warehouse", "ensure")  # dry run
    assert code == 3 and "PATCH warehouse connection" in out
    assert admin.list_warehouses(key)[0].warehouse_type == "flagsmith"

    code, out = cli("warehouse", "ensure", "--apply")
    assert code == 0, out
    (fixed,) = admin.list_warehouses(key)
    assert is_flagsmith_database(fixed) and fixed.status == "connected"
    assert fixed.id == wrong.id  # patched in place, not recreated
    assert post_empty_sdk_batch(sandbox) == 400  # endpoint now exists (empty batch rejected)

    code, out = cli("warehouse", "ensure")
    assert code == 0 and "No changes" in out


def test_warehouse_ensure_creates_when_missing(
    sandbox: Sandbox,
    admin: FlagsmithAdminClient,
    cli,  # type: ignore[no-untyped-def]
) -> None:
    code, _ = cli("warehouse", "ensure", "--apply")
    assert code == 0
    (connection,) = admin.list_warehouses(sandbox.environment_key)
    assert is_flagsmith_database(connection) and connection.status == "connected"


def test_full_sync_and_experiment_flow(
    sandbox: Sandbox,
    admin: FlagsmithAdminClient,
    cli,  # type: ignore[no-untyped-def]
) -> None:
    key = sandbox.environment_key
    assert cli("warehouse", "ensure", "--apply")[0] == 0

    # sync: dry run, apply, then idempotent
    code, out = cli("sync", "--weights", "challenger=20,social=10", "--enable")
    assert code == 3 and "create MULTIVARIATE feature" in out
    assert admin.find_feature(sandbox.project_id, FLAG) is None
    code, out = cli("sync", "--weights", "challenger=20,social=10", "--enable", "--apply")
    assert code == 0, out
    feature = admin.find_feature(sandbox.project_id, FLAG)
    assert feature is not None and feature.type == "MULTIVARIATE"
    assert feature.initial_value == "champion"
    assert {o.key: o.value for o in feature.options} == {
        "challenger": "challenger",
        "social": "social",
    }
    state = admin.get_environment_state(key, feature.id)
    assert state is not None and state.enabled and state.control_value == "champion"
    by_key = {o.id: o.key for o in feature.options}
    assert {by_key[a.option_id]: a.percentage for a in state.allocations} == {
        "challenger": 20.0, "social": 10.0}  # fmt: skip
    code, out = cli("sync", "--weights", "challenger=20,social=10", "--enable")
    assert code == 0 and "No changes" in out

    # weights change
    code, out = cli("sync", "--weights", "challenger=30", "--apply")
    assert code == 0, out
    state = admin.get_environment_state(key, feature.id)
    assert state is not None
    assert {by_key[a.option_id]: a.percentage for a in state.allocations} == {
        "challenger": 30.0, "social": 10.0}  # fmt: skip

    # everything is healthy
    code, out = cli("doctor")
    assert code == 0, out
    assert "[PASS] warehouse" in out and "[PASS] events url" in out
    assert "[PASS] server capability" in out and "[PASS] server version" in out

    # experiment: create + start
    code, out = cli(
        "experiment", "create", "--metric-event", "thumbs_up", "--aggregation", "mean",
        "--weights", "challenger=50", "--apply",
    )  # fmt: skip
    assert code == 0, out
    (experiment,) = [e for e in admin.list_experiments(key) if e.status != "completed"]
    assert experiment.status == "created" and experiment.feature_id == feature.id
    assert cli("experiment", "start", "--apply")[0] == 0
    assert admin.list_experiments(key)[0].status == "running"

    # sync refuses while the experiment runs, and changes nothing
    before = admin.get_environment_state(key, feature.id)
    code, out = cli("sync", "--weights", "challenger=5", "--apply")
    assert code == 2 and "BLOCKED: experiment" in out and "running" in out
    assert admin.get_environment_state(key, feature.id) == before
    code, out = cli("sync", "--weights", "challenger=5", json_output=True)
    assert code == 2 and json.loads(out)["plan"]["blockers"]

    # status: results are null until the server computes them
    code, out = cli("experiment", "status")
    assert code == 0 and "running" in out and "not computed yet" in out

    # complete -> sync is unblocked again
    code, out = cli("experiment", "complete", "--decision", "control", "--apply")
    assert code == 0, out
    assert admin.list_experiments(key)[0].status == "completed"
    code, out = cli("sync", "--weights", "challenger=25", "--apply")
    assert code == 0, out
    code, out = cli("sync", "--weights", "challenger=25")
    assert code == 0 and "No changes" in out


def test_sync_repairs_keyless_option_and_prunes(
    sandbox: Sandbox,
    admin: FlagsmithAdminClient,
    cli,  # type: ignore[no-untyped-def]
) -> None:
    feature = admin.create_feature(sandbox.project_id, FLAG, "champion")
    admin.create_option(sandbox.project_id, feature.id, "social", "social")
    admin.create_option(sandbox.project_id, feature.id, "legacy", "legacy")
    # The client always sets a key; create the keyless option the way a UI user might.
    response = requests.post(
        f"{sandbox.api_url}/projects/{sandbox.project_id}/features/{feature.id}/mv-options/",
        headers={"Authorization": f"Api-Key {sandbox.master_key}"},
        json={"feature": feature.id, "type": "unicode", "string_value": "challenger",
              "default_percentage_allocation": 0},
        timeout=20,
    )  # fmt: skip
    response.raise_for_status()

    code, out = cli("doctor")
    assert code == 1 and "[FAIL] option keys" in out

    code, out = cli("sync", "--prune")
    assert code == 3 and "has no key" in out and "delete option" in out
    code, out = cli("sync", "--prune", "--apply")
    assert code == 0, out
    refreshed = admin.find_feature(sandbox.project_id, FLAG)
    assert refreshed is not None
    assert {o.key: o.value for o in refreshed.options} == {
        "challenger": "challenger", "social": "social"}  # fmt: skip
    code, out = cli("sync", "--prune")
    assert code == 0 and "No changes" in out


def test_user_token_fallback_also_works(
    sandbox: Sandbox,
    admin: FlagsmithAdminClient,
    cli,  # type: ignore[no-untyped-def]
) -> None:
    assert cli("warehouse", "ensure", "--apply", "--auth", "token")[0] == 0
    assert cli("sync", "--apply", "--auth", "token")[0] == 0
    code, out = cli(
        "experiment",
        "create",
        "--metric-event",
        "e",
        "--weights",
        "challenger=10",
        "--apply",
        "--auth",
        "token",
    )
    assert code == 0, out
    assert cli("experiment", "start", "--apply", "--auth", "token")[0] == 0
    assert (
        cli("experiment", "complete", "--decision", "disable", "--apply", "--auth", "token")[0] == 0
    )
    assert cli("doctor", "--auth", "token")[0] == 0
