"""HTTP behaviour of the webhook router, via FastAPI's TestClient."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from mlflow_flagsmith.adapters.webhook_http import _content_length_error, create_webhook_router
from mlflow_flagsmith.audit_apply import WebhookHandler, WebhookOutcome
from mlflow_flagsmith.config import AuditSettings
from mlflow_flagsmith.errors import RegistryReadError
from tests.unit.test_audit import SECRET, _flag_body, _sign
from tests.unit.test_audit_apply import MODEL, FakeStore


def _settings(**overrides: object) -> AuditSettings:
    values: dict[str, object] = {
        "flag_key": "sentiment-routing",
        "model_name": MODEL,
        "webhook_secret": SecretStr(SECRET),
        "max_body_bytes": 2048,
        "webhook_path": "/webhooks/flagsmith",
    }
    values.update(overrides)
    return AuditSettings(**values)  # type: ignore[arg-type]


def _client(store: FakeStore | None = None, **overrides: object) -> TestClient:
    settings = _settings(**overrides)
    app = FastAPI()
    app.include_router(
        create_webhook_router(WebhookHandler(settings, store or FakeStore()), settings)
    )
    return TestClient(app, raise_server_exceptions=False)


def test_accepted_ignored_and_duplicate_are_200() -> None:
    store = FakeStore()
    client = _client(store)
    body = _flag_body()
    accepted = client.post(
        "/webhooks/flagsmith", content=body, headers={"X-Flagsmith-Signature": _sign(body)}
    )
    assert accepted.status_code == 200
    assert accepted.json()["outcome"] == "applied"
    again = client.post(
        "/webhooks/flagsmith", content=body, headers={"X-Flagsmith-Signature": _sign(body)}
    )
    assert again.status_code == 200
    assert again.json()["outcome"] == "duplicate"
    other = _flag_body(name="other-flag")
    ignored = client.post(
        "/webhooks/flagsmith", content=other, headers={"X-Flagsmith-Signature": _sign(other)}
    )
    assert ignored.status_code == 200
    assert ignored.json()["outcome"] == "ignored"
    assert ignored.json()["reason"] == "other_flag"


def test_bad_signature_is_401_and_malformed_is_400() -> None:
    client = _client()
    body = _flag_body()
    missing = client.post("/webhooks/flagsmith", content=body)
    assert missing.status_code == 401
    assert missing.json()["detail"] == "invalid signature"
    wrong = client.post(
        "/webhooks/flagsmith", content=body, headers={"X-Flagsmith-Signature": "00" * 32}
    )
    assert wrong.status_code == 401
    malformed = client.post(
        "/webhooks/flagsmith",
        content=b"not-json",
        headers={"X-Flagsmith-Signature": _sign(b"not-json")},
    )
    assert malformed.status_code == 400
    assert "operator@" not in malformed.text


def test_body_limit() -> None:
    client = _client(max_body_bytes=32)
    payload = b'{"event_type":"FLAG_UPDATED","data":{}}'
    assert len(payload) > 32
    response = client.post(
        "/webhooks/flagsmith",
        content=payload,
        headers={"X-Flagsmith-Signature": _sign(payload)},
    )
    assert response.status_code == 413


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("10", None),
        ("nope", ("invalid content-length", 400)),
        ("100", ("request body too large", 413)),
    ],
)
def test_content_length_header(header: str | None, expected: tuple[str, int] | None) -> None:
    settings = _settings(max_body_bytes=32)
    assert _content_length_error(header, settings) == expected


def test_flag_state_lookup_failure_is_500() -> None:
    from mlflow_flagsmith.errors import FlagsmithAdminError
    from tests.unit.test_audit_apply import FakeFlagState

    store = FakeStore()
    settings = _settings()
    handler = WebhookHandler(
        settings, store, None, FakeFlagState(error=FlagsmithAdminError("admin down"))
    )
    app = FastAPI()
    app.include_router(create_webhook_router(handler, settings))
    client = TestClient(app, raise_server_exceptions=False)
    body = _flag_body()
    accepted = client.post(
        "/webhooks/flagsmith", content=body, headers={"X-Flagsmith-Signature": _sign(body)}
    )
    assert accepted.status_code == 200
    changed = json.loads(body)
    changed["data"]["new_state"]["multivariate_feature_state_values"][0][
        "percentage_allocation"
    ] = 50
    encoded = json.dumps(changed).encode()
    failed = client.post(
        "/webhooks/flagsmith", content=encoded, headers={"X-Flagsmith-Signature": _sign(encoded)}
    )
    assert failed.status_code == 500
    assert store.version_tags["2"]["flagsmith.allocation_pct"] == "20"


def test_registry_failure_is_500() -> None:
    class Broken(FakeStore):
        def get_registered_model_tag(self, model_name: str, key: str) -> str | None:
            raise RegistryReadError("registry down")

    client = _client(Broken())
    body = _flag_body()
    response = client.post(
        "/webhooks/flagsmith", content=body, headers={"X-Flagsmith-Signature": _sign(body)}
    )
    assert response.status_code == 500


def test_path_is_configurable() -> None:
    client = _client(webhook_path="/hooks/flag")
    body = _flag_body()
    response = client.post(
        "/hooks/flag", content=body, headers={"X-Flagsmith-Signature": _sign(body)}
    )
    assert response.status_code == 200
    assert client.post("/webhooks/flagsmith", content=body).status_code == 404


def test_router_import_fails_without_fastapi(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def guarded(name: str, *args: object, **kwargs: object) -> object:
        if name == "fastapi" or name.startswith("fastapi."):
            raise ImportError("fastapi is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(ImportError, match="serve"):
        create_webhook_router(WebhookHandler(_settings(), FakeStore()), _settings())


def test_create_webhook_router_reexport() -> None:
    from mlflow_flagsmith.webhook import create_webhook_router as exported

    router = exported(WebhookHandler(_settings(), FakeStore()), _settings())
    assert any(getattr(route, "path", None) == "/webhooks/flagsmith" for route in router.routes)


def test_handler_runs_off_the_event_loop() -> None:
    """MLflow and Admin API calls block; on the loop they would stall predictions."""
    loops: list[bool] = []

    class RecordingHandler(WebhookHandler):
        def handle(self, body: bytes, signature: str | None) -> WebhookOutcome:
            try:
                asyncio.get_running_loop()
                loops.append(True)
            except RuntimeError:
                loops.append(False)
            return super().handle(body, signature)

    settings = _settings()
    app = FastAPI()
    app.include_router(create_webhook_router(RecordingHandler(settings, FakeStore()), settings))
    body = _flag_body()
    response = TestClient(app).post(
        "/webhooks/flagsmith", content=body, headers={"X-Flagsmith-Signature": _sign(body)}
    )
    assert response.status_code == 200
    assert loops == [False]
