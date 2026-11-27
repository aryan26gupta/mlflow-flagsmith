"""HTTP serving: routing, errors, backpressure, metrics and lifespan."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator
from typing import Any

import anyio
import pytest
import structlog
from fastapi import APIRouter
from prometheus_client import REGISTRY
from prometheus_client.parser import text_string_to_metric_families
from starlette.testclient import TestClient

from mlflow_flagsmith.config import ServeSettings
from mlflow_flagsmith.conversions import ConversionStats
from mlflow_flagsmith.errors import (
    InvalidConversionError,
    InvalidIdentityError,
    PredictionError,
    RuntimeStartupError,
)
from mlflow_flagsmith.routing import FallbackReason, RouteSource
from mlflow_flagsmith.runtime import RuntimeStats
from mlflow_flagsmith.serving import create_app
from mlflow_flagsmith.serving._require import require_serve_extra
from mlflow_flagsmith.serving.middleware import BodySizeLimitMiddleware
from mlflow_flagsmith.serving.serialize import to_jsonable
from tests.fakes import FakeServingRuntime

ALIASES = ["champion", "challenger", "social"]
PREDICT = {
    "identifier": "user-secret-42",
    "inputs": ["super-secret-input"],
    "traits": {"plan": "pro"},
}


def _settings(**overrides: Any) -> ServeSettings:
    values: dict[str, Any] = {"aliases": list(ALIASES), "max_in_flight": 4, "max_inputs": 8}
    values.update(overrides)
    return ServeSettings(**values)


@pytest.fixture
def runtime() -> FakeServingRuntime:
    return FakeServingRuntime()


@pytest.fixture
def client(runtime: FakeServingRuntime) -> Iterator[TestClient]:
    with TestClient(create_app(runtime, settings=_settings())) as test_client:
        yield test_client


def test_core_import_does_not_load_serving() -> None:
    code = (
        "import mlflow_flagsmith, sys; raise SystemExit('mlflow_flagsmith.serving' in sys.modules)"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_missing_serve_extra_names_the_install(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = __import__

    def _blocked(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "fastapi":
            raise ImportError("simulated")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _blocked)
    with pytest.raises(ImportError, match=r"mlflow-flagsmith\[serve\]"):
        require_serve_extra()


def test_predict_happy_path(client: TestClient, runtime: FakeServingRuntime) -> None:
    response = client.post("/v1/predict", json=PREDICT, headers={"X-Request-ID": "req-1"})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "positive"
    assert body["alias"] == "champion"
    assert body["model_version"] == "3"
    assert body["source"] == "flag"
    assert body["fallback_reason"] is None
    assert body["in_experiment"] is True
    assert body["exposure_recorded"] is True
    assert body["request_id"] == "req-1"
    assert response.headers["x-request-id"] == "req-1"
    assert runtime.predictions[0][0] == "user-secret-42"
    assert runtime.predictions[0][1] == ["super-secret-input"]
    assert runtime.predictions[0][2] == {"plan": "pro"}


def test_request_id_is_generated_and_invalid_ones_are_replaced(client: TestClient) -> None:
    generated = client.post("/v1/predict", json=PREDICT)
    assert generated.status_code == 200
    request_id = generated.headers["x-request-id"]
    assert request_id == generated.json()["request_id"]
    assert len(request_id) >= 32

    rejected = client.post("/v1/predict", json=PREDICT, headers={"X-Request-ID": "bad id!"})
    assert rejected.status_code == 200
    assert rejected.headers["x-request-id"] != "bad id!"
    assert "bad id!" not in rejected.text

    too_long = "a" * 200
    replaced = client.post("/v1/predict", json=PREDICT, headers={"X-Request-ID": too_long})
    assert too_long not in replaced.headers["x-request-id"]
    assert too_long not in replaced.text


@pytest.mark.parametrize(
    ("payload", "fragment"),
    [
        ({"identifier": 9876543210123, "inputs": ["hi"]}, "9876543210123"),
        ({"identifier": "user-secret-42", "inputs": ["hi"], "nope": 1}, "user-secret-42"),
        (
            {"identifier": "user-secret-42", "traits": {"plan": {"nested": "secret-trait"}}},
            "secret-trait",
        ),
    ],
)
def test_validation_errors_do_not_echo_values(
    client: TestClient, payload: dict[str, Any], fragment: str
) -> None:
    response = client.post("/v1/predict", json=payload)
    assert response.status_code == 422
    assert fragment not in response.text
    assert "input" not in response.json()["detail"][0]


def test_invalid_json_does_not_echo_the_body(client: TestClient) -> None:
    raw = b'{"identifier": "user-secret-42", '
    response = client.post("/v1/predict", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert "user-secret-42" not in response.text
    assert response.json()["detail"][0]["msg"] == "request body is not valid JSON"


def test_blank_identifier_is_422_without_the_value(client: TestClient) -> None:
    response = client.post("/v1/predict", json={"identifier": "   ", "inputs": ["hi"]})
    assert response.status_code == 422
    assert response.json()["detail"] == "invalid identifier"


def test_input_limit(client: TestClient) -> None:
    too_many = ["row"] * 9
    response = client.post("/v1/predict", json={"identifier": "user-1", "inputs": too_many})
    assert response.status_code == 422
    assert response.json()["detail"] == "inputs exceed the configured maximum length"
    assert "row" not in response.text

    framed = {"text": ["a", "b", "c", "d", "e", "f", "g", "h", "i"]}
    response = client.post("/v1/predict", json={"identifier": "user-1", "inputs": framed})
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("error", "status", "present", "absent"),
    [
        (
            PredictionError("exploded SECRET-INPUT", alias="challenger", model_version="9"),
            500,
            ("challenger", "9"),
            ("SECRET-INPUT", "exploded"),
        ),
        (
            InvalidIdentityError("identifier is 'user-secret-42'"),
            422,
            ("invalid identifier",),
            ("user-secret-42",),
        ),
        (
            RuntimeError("boom SECRET-INPUT"),
            500,
            ("internal error",),
            ("SECRET-INPUT", "boom", "Traceback"),
        ),
    ],
)
def test_error_mapping(
    runtime: FakeServingRuntime,
    error: Exception,
    status: int,
    present: tuple[str, ...],
    absent: tuple[str, ...],
) -> None:
    runtime.error = error
    with TestClient(create_app(runtime, settings=_settings())) as client:
        response = client.post("/v1/predict", json=PREDICT)
    assert response.status_code == status
    for needle in present:
        assert needle in response.text
    for needle in absent:
        assert needle not in response.text


def test_not_ready_is_503(runtime: FakeServingRuntime) -> None:
    runtime.fail_start = None
    # start() flips ready; force it back by closing the tracker-equivalent flag.
    with TestClient(create_app(runtime, settings=_settings())) as client:
        runtime.close()
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
        assert client.get("/readyz").json()["status"] == "not_ready"
        predict = client.post("/v1/predict", json=PREDICT)
        assert predict.status_code == 503
        assert "not ready" in predict.json()["detail"]


def test_unknown_route_is_404(client: TestClient) -> None:
    assert client.get("/no-such-route").status_code == 404


def test_feedback_outcomes(runtime: FakeServingRuntime) -> None:
    app = create_app(runtime, settings=_settings())
    with TestClient(app) as client:
        ok = client.post(
            "/v1/feedback", json={"identifier": "user-1", "event": "thumbs_up", "value": 1}
        )
        assert ok.status_code == 202 and ok.json() == {"accepted": True}

        runtime.conversion_result = False
        declined = client.post(
            "/v1/feedback",
            json={
                "identifier": "user-1",
                "event": "thumbs_up",
                "value": False,
                "metadata": {"plan": "pro"},
            },
        )
        assert declined.status_code == 202 and declined.json() == {"accepted": False}

        runtime.conversion_result = True
        runtime.close()
        closed = client.post("/v1/feedback", json={"identifier": "user-1", "event": "thumbs_up"})
        assert closed.status_code == 202 and closed.json() == {"accepted": False}

        runtime.conversion_error = InvalidConversionError("event must not be empty")
        runtime._closed = False  # re-open the fake so the error is raised rather than dropped
        invalid = client.post(
            "/v1/feedback", json={"identifier": "user-secret-42", "event": "thumbs_up"}
        )
        assert invalid.status_code == 422
        assert invalid.json()["detail"] == "event must not be empty"
        assert "user-secret-42" not in invalid.text

        runtime.conversion_error = InvalidIdentityError("identifier is user-secret-42")
        identity = client.post(
            "/v1/feedback", json={"identifier": "user-secret-42", "event": "thumbs_up"}
        )
        assert identity.status_code == 422
        assert identity.json()["detail"] == "invalid identifier"
        assert "user-secret-42" not in identity.text


def test_logs_omit_identifier_inputs_and_traits(runtime: FakeServingRuntime) -> None:
    app = create_app(runtime, settings=_settings())
    with structlog.testing.capture_logs() as logs, TestClient(app) as client:
        client.post(
            "/v1/predict",
            json={
                "identifier": "user-secret-42",
                "inputs": ["super-secret-input"],
                "traits": {"plan": "super-secret-trait"},
            },
            headers={"X-Request-ID": "req-9"},
        )
    rendered = json.dumps(logs)
    assert "user-secret-42" not in rendered
    assert "super-secret-input" not in rendered
    assert "super-secret-trait" not in rendered
    access = [event for event in logs if event.get("event") == "http_request"]
    assert access and access[-1]["request_id"] == "req-9"
    assert access[-1]["method"] == "POST"
    assert access[-1]["route"] == "/v1/predict"
    assert access[-1]["status_code"] == 200
    assert access[-1]["alias"] == "champion"
    assert access[-1]["source"] == "flag"
    assert access[-1]["fallback_reason"] == "none"
    assert len(access[-1]["identity_hash"]) == 12


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("plain", "plain"),
        (True, True),
        (None, None),
        ({"label": "pos"}, {"label": "pos"}),
        ([1, 2], [1, 2]),
    ],
)
def test_json_native_values_pass_through(value: Any, expected: Any) -> None:
    assert to_jsonable(value) == expected


def test_serialises_pandas_and_numpy(runtime: FakeServingRuntime) -> None:
    numpy = pytest.importorskip("numpy")
    pandas = pytest.importorskip("pandas")
    app = create_app(runtime, settings=_settings())
    cases: list[tuple[Any, Any]] = [
        (pandas.DataFrame({"label": ["pos"], "score": [0.5]}), [{"label": "pos", "score": 0.5}]),
        (pandas.Series([1, 2], name="scores"), [1, 2]),
        (numpy.array([1, 2, 3]), [1, 2, 3]),
        (numpy.float64(1.5), 1.5),
        (numpy.int64(7), 7),
        (numpy.bool_(True), True),
    ]
    with TestClient(app) as client:
        for value, expected in cases:
            runtime.prediction = value
            body = client.post("/v1/predict", json=PREDICT).json()
            assert body["prediction"] == expected


def test_unknown_prediction_type_is_generic_500(runtime: FakeServingRuntime) -> None:
    class SecretBox:
        def __repr__(self) -> str:
            return "SECRET-PREDICTION"

    runtime.prediction = SecretBox()
    app = create_app(runtime, settings=_settings())
    with structlog.testing.capture_logs() as logs, TestClient(app) as client:
        response = client.post("/v1/predict", json=PREDICT)
    assert response.status_code == 500
    assert response.json()["detail"] == "prediction could not be serialized"
    assert "SECRET-PREDICTION" not in response.text
    assert "SecretBox" not in response.text
    typed = [event for event in logs if event.get("event") == "prediction_not_serialisable"]
    assert typed and typed[0]["value_type"] == "SecretBox"


def test_non_finite_float_is_not_serialised() -> None:
    with pytest.raises(Exception, match="serialized"):
        to_jsonable(float("nan"))


def test_body_limit_and_chunked_overflow(runtime: FakeServingRuntime) -> None:
    app = create_app(runtime, settings=_settings(max_body_bytes=32))
    with TestClient(app) as client:
        response = client.post(
            "/v1/predict",
            content=b"x" * 64,
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 413
        assert response.json()["detail"] == "request body too large"
        metrics = client.get("/metrics").text
        assert 'reason="too_large"' in metrics

    anyio.run(_chunked_overflow, runtime, backend="asyncio")


async def _chunked_overflow(runtime: FakeServingRuntime) -> None:
    """A body without Content-Length is refused once the streamed byte count crosses the cap."""
    app = create_app(runtime, settings=_settings(max_body_bytes=8))
    scope = {
        "type": "http",
        "asgi": {"spec_version": "2.3", "version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/predict",
        "raw_path": b"/v1/predict",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 123),
        "server": ("test", 80),
    }
    chunks = [
        {"type": "http.request", "body": b"abcdefghij", "more_body": False},
    ]

    async def receive() -> dict[str, Any]:
        if chunks:
            return chunks.pop(0)
        return {"type": "http.disconnect"}

    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    async with app.router.lifespan_context(app):
        await app(scope, receive, send)
    assert sent[0]["status"] == 413


def test_middleware_rejects_declared_length_before_the_app() -> None:
    called = {"app": 0, "reject": 0}

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        del scope, receive, send
        called["app"] += 1

    middleware = BodySizeLimitMiddleware(
        app, max_bytes=4, on_too_large=lambda: called.__setitem__("reject", 1)
    )
    scope = {
        "type": "http",
        "method": "POST",
        "headers": [(b"content-length", b"10")],
        "asgi": {"version": "3.0"},
    }
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    anyio.run(middleware, scope, receive, send)
    assert called == {"app": 0, "reject": 1}
    assert sent[0]["status"] == 413


def test_middleware_rejects_a_chunked_body_over_the_cap() -> None:
    called = {"app": 0}

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        del scope, receive, send
        called["app"] += 1

    hits = {"reject": 0}
    middleware = BodySizeLimitMiddleware(
        app, max_bytes=4, on_too_large=lambda: hits.__setitem__("reject", hits["reject"] + 1)
    )

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"12345", "more_body": False}

    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {"type": "http", "method": "POST", "headers": [], "asgi": {"version": "3.0"}}
    anyio.run(middleware, scope, receive, send)
    assert called["app"] == 0
    assert hits["reject"] == 1
    assert sent[0]["status"] == 413


def test_backpressure_rejects_without_queueing() -> None:
    block = threading.Event()
    entered = threading.Event()
    runtime = FakeServingRuntime(block=block, entered=entered, entered_target=2)
    app = create_app(runtime, settings=_settings(max_in_flight=2, retry_after_seconds=3))
    errors: list[BaseException] = []
    codes: list[int] = []

    def _one() -> None:
        try:
            codes.append(client.post("/v1/predict", json=PREDICT).status_code)
        except BaseException as err:  # surface the worker failure instead of hiding it
            errors.append(err)

    # One client so every request shares the lifespan and the in-flight gate.
    with TestClient(app) as client:
        workers = [threading.Thread(target=_one) for _ in range(2)]
        try:
            for worker in workers:
                worker.start()
            assert entered.wait(timeout=5), "predict calls did not fill max_in_flight"
            rejected = client.post("/v1/predict", json=PREDICT)
            assert rejected.status_code == 503
            assert rejected.headers["retry-after"] == "3"
            assert rejected.json()["detail"] == "server is at capacity"
        finally:
            block.set()
            for worker in workers:
                worker.join(timeout=5)
    assert errors == []
    assert sorted(codes) == [200, 200]
    assert not any(worker.is_alive() for worker in workers)


def test_metrics_after_requests_and_collector_is_monotonic(runtime: FakeServingRuntime) -> None:
    runtime.fallback_reason = FallbackReason.UNKNOWN_ALIAS
    runtime.source = RouteSource.FALLBACK
    runtime.alias = "not-a-configured-alias"
    runtime.exposure_recorded = False
    app = create_app(runtime, settings=_settings())
    with TestClient(app) as client:
        assert client.post("/v1/predict", json=PREDICT).status_code == 200
        runtime.prediction = object()
        assert client.post("/v1/predict", json=PREDICT).status_code == 500
        client.post("/v1/feedback", json={"identifier": "user-1", "event": "thumbs_up"})
        runtime.conversion_result = False
        client.post("/v1/feedback", json={"identifier": "user-1", "event": "thumbs_up"})
        runtime.stats = RuntimeStats(ConversionStats(accepted=2, failed=1, dropped=4), 3, 1)

        first = _samples(client.get("/metrics").text)
        again = _samples(client.get("/metrics").text)
        assert first["mlflow_flagsmith_conversions_accepted_total"] == 2
        assert again["mlflow_flagsmith_conversions_accepted_total"] == 2  # scrape does not add
        assert first["mlflow_flagsmith_conversions_failed_total"] == 1
        assert first["mlflow_flagsmith_conversions_dropped_total"] == 4
        assert first["mlflow_flagsmith_refresh_successes_total"] == 3
        assert first["mlflow_flagsmith_refresh_failures_total"] == 1
        assert first["mlflow_flagsmith_ready"] == 1

        runtime.stats = RuntimeStats(ConversionStats(accepted=5, failed=1, dropped=4), 4, 1)
        moved = _samples(client.get("/metrics").text)
        assert moved["mlflow_flagsmith_conversions_accepted_total"] == 5
        assert moved["mlflow_flagsmith_refresh_successes_total"] == 4

        text = client.get("/metrics").text
        assert 'alias="other"' in text
        assert 'source="fallback"' in text
        assert 'fallback_reason="unknown_alias"' in text
        assert "mlflow_flagsmith_prediction_latency_seconds" in text
        assert 'result="accepted"' in text
        assert 'result="not_accepted"' in text
        app.state.shutting_down = True
        assert _samples(client.get("/metrics").text)["mlflow_flagsmith_ready"] == 0

    global_names = {metric.name for metric in REGISTRY.collect()}
    assert "mlflow_flagsmith_predictions_total" not in global_names


def test_two_apps_do_not_share_a_registry() -> None:
    first = create_app(FakeServingRuntime(), settings=_settings())
    second = create_app(FakeServingRuntime(), settings=_settings())
    with TestClient(first) as client, TestClient(second) as other:
        client.post("/v1/predict", json=PREDICT)
        assert "mlflow_flagsmith_predictions_total" in client.get("/metrics").text
        other_text = other.get("/metrics").text
        assert (
            "mlflow_flagsmith_predictions_total" not in other_text
            or _counter_total(other_text, "mlflow_flagsmith_predictions_total") == 0
        )


def test_lifespan_closes_exactly_once_and_factory_runs_once() -> None:
    runtime = FakeServingRuntime()
    calls: list[FakeServingRuntime] = []

    def factory() -> FakeServingRuntime:
        calls.append(runtime)
        return runtime

    app = create_app(factory, settings=_settings())
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").status_code == 200
        assert runtime.close_calls == 0
    assert calls == [runtime]
    assert runtime.start_calls == 1
    assert runtime.close_calls == 1
    after = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    assert before == after


def test_startup_failure_is_logged_and_closed(runtime: FakeServingRuntime) -> None:
    runtime.fail_start = RuntimeStartupError("initial model refresh failed")
    app = create_app(runtime, settings=_settings())
    with (
        structlog.testing.capture_logs() as logs,
        pytest.raises(RuntimeStartupError),
        TestClient(app),
    ):
        pass
    assert runtime.close_calls == 1
    assert any(event.get("event") == "serve_start_failed" for event in logs)


def test_instance_runtime_is_not_reconstructed(runtime: FakeServingRuntime) -> None:
    with TestClient(create_app(runtime, settings=_settings())):
        pass
    assert runtime.start_calls == 1
    assert runtime.close_calls == 1


def test_extra_routers_are_mounted(runtime: FakeServingRuntime) -> None:
    extra = APIRouter()

    @extra.get("/hooks/flagsmith")
    def hook() -> dict[str, bool]:
        return {"ok": True}

    app = create_app(runtime, settings=_settings(), extra_routers=(extra,))
    with TestClient(app) as client:
        response = client.get("/hooks/flagsmith")
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert response.headers["x-request-id"]


def test_shutting_down_keeps_liveness_and_drops_readiness(runtime: FakeServingRuntime) -> None:
    app = create_app(runtime, settings=_settings())
    with TestClient(app) as client:
        app.state.shutting_down = True
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
        assert client.post("/v1/predict", json=PREDICT).status_code == 503


def test_create_app_rejects_a_non_runtime() -> None:
    with pytest.raises(TypeError):
        create_app(object(), settings=_settings())  # type: ignore[arg-type]


def _samples(text: str) -> dict[str, float]:
    """Sum of each family's unlabelled or labelled samples, ignoring histogram buckets."""
    totals: dict[str, float] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name.endswith(("_bucket", "_created", "_sum")):
                continue
            if sample.name.endswith("_count") and family.type == "histogram":
                totals[sample.name] = totals.get(sample.name, 0) + sample.value
                continue
            totals[sample.name] = totals.get(sample.name, 0) + sample.value
    return totals


def _counter_total(text: str, name: str) -> float:
    return _samples(text).get(name, 0)
