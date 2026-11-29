"""Flag-change webhook against a throwaway Flagsmith organisation.

Flagsmith 2.295.2 refuses to store a webhook URL that resolves to a private address,
which includes ``host.docker.internal`` under Docker Desktop (see
``docs/flagsmith-webhooks.md``). The container can open a TCP connection to the host; it
cannot be *configured* to deliver there. This test asserts that rejection with a literal
private IP, so it holds on Linux runners too, then posts every ``FLAG_UPDATED`` body
Flagsmith queued after each admin action to an in-process receiver with the admin
lookups. Tags are compared
to the live state, and an earlier payload is replayed to show it does not move them.

Run with ``RUN_INTEGRATION=1`` after sourcing the Flagsmith admin env.
``FLAGSMITH_LOCAL_COMPOSE_PROJECT`` selects the compose project whose Postgres holds
the task-processor rows (default ``flagsmith-local``).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import requests
import uvicorn
from fastapi import FastAPI
from mlflow import MlflowClient
from pydantic import SecretStr

from mlflow_flagsmith.adapters.flagsmith_admin import (
    AdminCredential,
    FlagsmithAdminClient,
    FlagsmithExperimentLookup,
    FlagsmithFlagStateLookup,
)
from mlflow_flagsmith.adapters.mlflow_tags import MlflowAuditStore
from mlflow_flagsmith.admin_models import NewExperiment
from mlflow_flagsmith.audit_apply import WebhookHandler
from mlflow_flagsmith.config import AuditSettings
from mlflow_flagsmith.errors import FlagsmithAdminError
from mlflow_flagsmith.webhook import create_webhook_router
from tests.integration.flagsmith_sandbox import Sandbox, make_registry, make_sandbox

pytestmark = [pytest.mark.integration, pytest.mark.timeout(120)]

SECRET = "whsec-integration"  # noqa: S105  (throwaway webhook secret, not a server credential)
# A literal private address. ``host.docker.internal`` only resolves under Docker Desktop;
# on a Linux runner it is unresolvable, and Flagsmith stores unresolvable hosts.
PRIVATE_HOST = "10.0.0.1"


@pytest.fixture
def sandbox() -> Iterator[Sandbox]:
    yield from make_sandbox()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("0.0.0.0", 0))  # noqa: S104  (the probe URL uses this port; delivery is SSRF-blocked)
        return int(sock.getsockname()[1])


def _psql(query: str, **variables: int) -> str:
    """Run ``query`` against the local Flagsmith database.

    ``variables`` are psql ``-v`` bindings (``:name`` in the SQL). Values are ints.
    """
    bindings: list[str] = []
    for name, value in variables.items():
        if not isinstance(value, int):
            raise TypeError(f"{name} must be an int")
        bindings.extend(["-v", f"{name}={value}"])
    project = os.environ.get("FLAGSMITH_LOCAL_COMPOSE_PROJECT", "flagsmith-local")
    command = ["docker", "compose", "-p", project]
    # The demo stack's compose file is not named compose.yaml at the repo root.
    # The scratch `flagsmith-local` project keeps discovering its own file.
    if project == "mlflow-flagsmith-demo":
        command.extend(["-f", "demo/docker-compose.yml", "--env-file", "demo/.env"])
    completed = subprocess.run(  # noqa: S603
        [
            *command,
            "exec",
            "-T",
            "postgres",
            "psql",
            "-U",
            "postgres",
            "-d",
            "flagsmith",
            "-t",
            "-A",
            "-F",
            "\x1f",
            *bindings,
        ],
        input=query,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "psql failed")
    return completed.stdout


def _max_task_id() -> int:
    raw = _psql("SELECT COALESCE(MAX(id), 0) FROM task_processor_task").strip()
    return int(raw or "0")


def _payloads_after(flag: str, after_id: int) -> list[dict[str, Any]]:
    """FLAG_UPDATED bodies for ``flag`` queued after ``after_id``, oldest task id first.

    One admin write enqueues several tasks. The trigger is delayed about a second and
    builds the body when it runs, so this waits until the set of new rows has stayed
    still for two seconds. The feature name is filtered in Python; ``after_id`` is an int.
    """
    query = (
        "SELECT id, serialized_args FROM task_processor_task "
        "WHERE id > :after_id "
        "AND task_identifier LIKE '%call_webhook_with_failure_mail_after_retries%' "
        "ORDER BY id"
    )
    deadline = time.monotonic() + 20
    last: list[tuple[int, dict[str, Any]]] = []
    stable_for = 0.0
    last_poll = time.monotonic()
    last_error = ""
    while time.monotonic() < deadline:
        try:
            current = _flag_rows(_psql(query, after_id=after_id), flag)
        except RuntimeError as err:
            last_error = str(err)
            current = []
        now = time.monotonic()
        if current and [(task_id, payload["event_type"]) for task_id, payload in current] == [
            (task_id, payload["event_type"]) for task_id, payload in last
        ]:
            stable_for += now - last_poll
            if stable_for >= 2:
                return [payload for _task_id, payload in current]
        else:
            stable_for = 0.0
            last = current
        last_poll = now
        time.sleep(0.4)
    if last:
        return [payload for _task_id, payload in last]
    pytest.fail(f"Flagsmith did not queue a FLAG_UPDATED payload for {flag}. {last_error}")


def _flag_rows(raw: str, flag: str) -> list[tuple[int, dict[str, Any]]]:
    found: list[tuple[int, dict[str, Any]]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or "\x1f" not in line:
            continue
        task_id_text, args_text = line.split("\x1f", 1)
        args = json.loads(args_text)
        payload = args[1] if isinstance(args, list) and len(args) > 1 else None
        if not isinstance(payload, dict) or payload.get("event_type") != "FLAG_UPDATED":
            continue
        state = (payload.get("data") or {}).get("new_state") or {}
        if (state.get("feature") or {}).get("name") != flag:
            continue
        found.append((int(task_id_text), payload))
    return found


def _post(port: int, payload: dict[str, Any]) -> dict[str, Any]:
    body = json.dumps(payload, sort_keys=True).encode()
    signature = hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    response = requests.post(
        f"http://127.0.0.1:{port}/webhooks/flagsmith",
        data=body,
        headers={"Content-Type": "application/json", "X-Flagsmith-Signature": signature},
        timeout=10,
    )
    assert response.status_code == 200, response.text
    body_json: dict[str, Any] = response.json()
    return body_json


def _deliver_new(port: int, flag: str, after_id: int) -> list[dict[str, Any]]:
    """Post every FLAG_UPDATED queued for ``flag`` since ``after_id`` and return them."""
    payloads = _payloads_after(flag, after_id)
    for payload in payloads:
        _post(port, payload)
    return payloads


def test_flag_change_is_tagged_on_the_registered_model(
    sandbox: Sandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("DO_NOT_TRACK", "true")
    flag = f"sentiment-routing-{sandbox.suffix}"
    model = f"sentiment-classifier-{sandbox.suffix}"
    uri = make_registry(tmp_path, model)
    registry = MlflowClient(tracking_uri=uri, registry_uri=uri)

    admin = FlagsmithAdminClient(
        sandbox.api_url + "/",
        AdminCredential("api-key", SecretStr(sandbox.master_key)),
        timeout_seconds=20,
    )
    port = _free_port()
    settings = AuditSettings(
        flag_key=flag,
        model_name=model,
        webhook_secret=SecretStr(SECRET),
        environment="it-env",
    )
    app = FastAPI()
    app.include_router(
        create_webhook_router(
            WebhookHandler(
                settings,
                MlflowAuditStore(registry),
                FlagsmithExperimentLookup(admin, sandbox.environment_key),
                FlagsmithFlagStateLookup(admin, sandbox.environment_key),
            ),
            settings,
        )
    )
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=server.run, name="webhook-integration", daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started

        feature = admin.create_feature(sandbox.project_id, flag, "champion")
        challenger = admin.create_option(sandbox.project_id, feature.id, "challenger", "challenger")
        social = admin.create_option(sandbox.project_id, feature.id, "social", "social")
        state = admin.get_environment_state(sandbox.environment_key, feature.id)
        assert state is not None and state.allocations

        private_url = f"http://{PRIVATE_HOST}:{port}/webhooks/flagsmith"
        with pytest.raises(FlagsmithAdminError) as blocked:
            admin.create_environment_webhook(sandbox.environment_key, private_url, SECRET)
        assert blocked.value.status_code == 400
        assert "internal" in str(blocked.value).lower() or "private" in str(blocked.value).lower()

        sink = "http://mlflow-flagsmith.invalid/webhooks/flagsmith"
        admin.create_environment_webhook(sandbox.environment_key, sink, SECRET)
        before_weights = _max_task_id()
        admin.update_environment_state(
            sandbox.environment_key,
            state,
            enabled=True,
            percentages={challenger.id: 20, social.id: 10},
        )
        weight_payloads = _deliver_new(port, flag, before_weights)

        registered = registry.get_registered_model(model)
        watermark = f"flagsmith.last_change_at.{sandbox.environment_id}.{feature.id}"
        split = json.loads(registered.tags["flagsmith.split"])
        assert split == {"challenger": 20, "champion": 70, "social": 10}
        assert registered.tags["flagsmith.enabled"] == "true"
        assert registered.tags["flagsmith.environment"] == "it-env"
        assert registered.tags[watermark]
        actor = registered.tags["flagsmith.changed_by"]
        assert "@" not in actor
        champion = registry.get_model_version_by_alias(model, "champion")
        assert champion.tags["flagsmith.allocation_pct"] == "70"
        assert champion.tags["flagsmith.flag_key"] == flag

        before_experiment = _max_task_id()
        created = admin.create_experiment(
            sandbox.environment_key,
            NewExperiment(
                feature_id=feature.id,
                name=f"{flag}-experiment",
                hypothesis="cohort split",
                control_value="champion",
                rollout_percentage=40,
                allocations={challenger.id: 50, social.id: 10},
            ),
        )
        admin.start_experiment(sandbox.environment_key, created.id)
        _deliver_new(port, flag, before_experiment)
        registered = registry.get_registered_model(model)
        assert json.loads(registered.tags["flagsmith.split"]) == {
            "challenger": 0,
            "champion": 100,
            "social": 0,
        }
        assert registered.tags["flagsmith.experiment.id"] == str(created.id)
        assert registered.tags["flagsmith.experiment.status"] == "running"
        assert registered.tags["flagsmith.experiment.rollout_pct"] == "40"
        cohort = json.loads(registered.tags["flagsmith.experiment.split"])
        assert cohort == {"challenger": 50, "champion": 40, "social": 10}
        assert (
            registry.get_model_version_by_alias(model, "challenger").tags[
                "flagsmith.experiment.allocation_pct"
            ]
            == "50"
        )
        assert (
            registry.get_model_version_by_alias(model, "champion").tags["flagsmith.allocation_pct"]
            == "100"
        )

        before_complete = _max_task_id()
        admin.complete_experiment(sandbox.environment_key, created.id, "variant", social.id)
        _deliver_new(port, flag, before_complete)
        registered = registry.get_registered_model(model)
        assert json.loads(registered.tags["flagsmith.split"])["social"] == 100
        assert registered.tags["flagsmith.experiment.status"] == "completed"
        assert registered.tags["flagsmith.experiment.ended_at"]
        assert json.loads(registered.tags["flagsmith.experiment.split"])["challenger"] == 50
        social_version = registry.get_model_version_by_alias(model, "social")
        assert social_version.tags["flagsmith.allocation_pct"] == "100"
        assert (
            registry.get_model_version_by_alias(model, "champion").tags[
                "flagsmith.experiment.allocation_pct"
            ]
            == "0"
        )

        before_replay = {key: value for key, value in registered.tags.items()}
        replay = _post(port, weight_payloads[0])
        assert replay["outcome"] in {"duplicate", "stale", "ignored"}
        replayed = registry.get_registered_model(model)
        assert replayed.tags == before_replay
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        admin.close()
