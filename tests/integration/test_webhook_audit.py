"""Flag-change webhook against a throwaway Flagsmith organisation.

Flagsmith 2.295.2 refuses to store a webhook URL that resolves to a private address, and
``host.docker.internal`` does (see ``docs/flagsmith-webhooks.md``). The container can open
a TCP connection to the host; it cannot be *configured* to deliver there. This test
asserts that rejection, then posts the real ``FLAG_UPDATED`` body Flagsmith queued for a
non-resolving URL at the in-process receiver and checks the MLflow tags.

Run with ``RUN_INTEGRATION=1`` after sourcing ``.flagsmith-local/integration.env``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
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

from mlflow_flagsmith.adapters.flagsmith_admin import AdminCredential, FlagsmithAdminClient
from mlflow_flagsmith.adapters.mlflow_tags import MlflowAuditStore
from mlflow_flagsmith.audit_apply import WebhookHandler
from mlflow_flagsmith.config import AuditSettings
from mlflow_flagsmith.errors import FlagsmithAdminError
from mlflow_flagsmith.webhook import create_webhook_router
from tests.integration.flagsmith_sandbox import Sandbox, make_registry, make_sandbox

pytestmark = [pytest.mark.integration, pytest.mark.timeout(60)]

SECRET = "whsec-integration"  # noqa: S105  (throwaway webhook secret, not a server credential)


@pytest.fixture
def sandbox() -> Iterator[Sandbox]:
    yield from make_sandbox()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("0.0.0.0", 0))  # noqa: S104  (the probe URL uses this port; delivery is SSRF-blocked)
        return int(sock.getsockname()[1])


def _wait_for_payload(flag: str) -> dict[str, Any]:
    """Return the newest queued FLAG_UPDATED body for ``flag``.

    The audit log that triggers the webhook is delayed about a second
    (``core/signals.py``), so this polls.
    """
    # Fixed SQL: the feature name is filtered in Python, not interpolated.
    query = (
        "SELECT serialized_args FROM task_processor_task "
        "WHERE task_identifier LIKE '%call_webhook_with_failure_mail_after_retries%' "
        "ORDER BY id DESC LIMIT 40"
    )
    deadline = time.monotonic() + 15
    last_error = ""
    while time.monotonic() < deadline:
        completed = subprocess.run(  # noqa: S603
            [  # noqa: S607
                "docker",
                "compose",
                "-p",
                "flagsmith-local",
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
                "-c",
                query,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if completed.returncode != 0:
            last_error = completed.stderr.strip()
        else:
            for line in completed.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                args = json.loads(line)
                payload = args[1] if isinstance(args, list) and len(args) > 1 else None
                if not isinstance(payload, dict) or payload.get("event_type") != "FLAG_UPDATED":
                    continue
                state = (payload.get("data") or {}).get("new_state") or {}
                if (state.get("feature") or {}).get("name") != flag:
                    continue
                if state.get("feature_segment") is not None or state.get("identity") is not None:
                    continue
                allocations = state.get("multivariate_feature_state_values") or []
                if any(float(item.get("percentage_allocation") or 0) == 20 for item in allocations):
                    return payload
        time.sleep(0.5)
    pytest.fail(f"Flagsmith did not queue a FLAG_UPDATED payload for {flag}. {last_error}")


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
        create_webhook_router(WebhookHandler(settings, MlflowAuditStore(registry)), settings)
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

        host_url = f"http://host.docker.internal:{port}/webhooks/flagsmith"
        with pytest.raises(FlagsmithAdminError) as blocked:
            admin.create_environment_webhook(sandbox.environment_key, host_url, SECRET)
        assert blocked.value.status_code == 400
        assert "internal" in str(blocked.value).lower() or "private" in str(blocked.value).lower()

        sink = "http://mlflow-flagsmith.invalid/webhooks/flagsmith"
        admin.create_environment_webhook(sandbox.environment_key, sink, SECRET)
        admin.update_environment_state(
            sandbox.environment_key,
            state,
            enabled=True,
            percentages={challenger.id: 20, social.id: 10},
        )

        payload = _wait_for_payload(flag)
        body = json.dumps(payload, sort_keys=True).encode()
        signature = hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
        response = requests.post(
            f"http://127.0.0.1:{port}/webhooks/flagsmith",
            data=body,
            headers={"Content-Type": "application/json", "X-Flagsmith-Signature": signature},
            timeout=10,
        )
        assert response.status_code == 200, response.text
        assert response.json()["outcome"] == "applied"

        registered = registry.get_registered_model(model)
        split = json.loads(registered.tags["flagsmith.split"])
        assert split["champion"] == 70
        assert split["challenger"] == 20
        assert split["social"] == 10
        assert registered.tags["flagsmith.enabled"] == "true"
        assert registered.tags["flagsmith.environment"] == "it-env"
        actor = registered.tags["flagsmith.changed_by"]
        assert "@" not in actor
        champion = registry.get_model_version_by_alias(model, "champion")
        assert champion.tags["flagsmith.allocation_pct"] == "70"
        assert champion.tags["flagsmith.flag_key"] == flag
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        admin.close()
