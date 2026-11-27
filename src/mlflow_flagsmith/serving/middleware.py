"""Request-id, access log, and body-size middleware.

The server does not install signal handlers. Uvicorn owns SIGTERM and SIGINT; its
graceful shutdown runs the FastAPI lifespan, which is what calls ``runtime.close``.
"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Callable, MutableMapping
from typing import Any

import structlog
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_REQUEST_ID_HEADER = "X-Request-ID"

# Methods that carry a body we are willing to measure. GET/HEAD/OPTIONS are skipped
# unless the client explicitly sends Content-Length (which we still enforce).
_BODY_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def resolve_request_id(header: str | None) -> tuple[str, bool]:
    """Return ``(request_id, replaced)``.

    A missing header is generated and not "replaced". A header that fails the length
    or charset check is discarded (never logged) and replaced with a new UUID4.
    """
    if header is not None and _REQUEST_ID_RE.fullmatch(header):
        return header, False
    return str(uuid.uuid4()), header is not None


class RequestContextMiddleware:
    """Bind a request id, then emit one access log line after the response.

    Pure ASGI, not ``BaseHTTPMiddleware``: that wrapper runs the app in a task group
    and re-raises after an exception handler has already produced a response, which
    turns a handled 500 into a leaked traceback.

    The access line carries method, route template, status, duration and request id.
    Predict requests add the routing outcome and an identity hash when the endpoint
    stashed them on ``scope["state"]["predict_access"]``. Raw identifiers, inputs
    and traits are never read here.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        request = Request(scope, receive)
        request_id, replaced = resolve_request_id(request.headers.get("x-request-id"))
        request.state.request_id = request_id
        log = request.app.state.log
        if replaced:
            log.info("request_id_replaced", reason="invalid", request_id=request_id)
        structlog.contextvars.bind_contextvars(request_id=request_id)
        started = time.perf_counter()
        status = 500
        response_started = False

        async def send_with_id(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = int(message["status"])
                MutableHeaders(scope=message)[_REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self._app(scope, receive, send_with_id)
        except Exception as exc:
            # Starlette's server-error middleware re-raises after responding so that
            # test clients can see the traceback. Catching here keeps that text off
            # the wire and still returns a generic 500 with the request id attached.
            # ``error_type`` only: the message may contain model inputs.
            if response_started:
                raise
            log.error("unhandled_error", error_type=type(exc).__name__)
            response = JSONResponse({"detail": "internal error"}, status_code=500)
            await response(scope, receive, send_with_id)
        finally:
            duration_ms = (time.perf_counter() - started) * 1000
            route = scope.get("route")
            template = getattr(route, "path", request.url.path)
            fields: dict[str, Any] = {
                "method": request.method,
                "route": template,
                "status_code": status,
                "duration_ms": round(duration_ms, 3),
                "request_id": request_id,
            }
            extra = getattr(request.state, "predict_access", None)
            if template == "/v1/predict" and isinstance(extra, dict):
                fields.update(extra)
            log.info("http_request", **fields)
            structlog.contextvars.unbind_contextvars("request_id")


class BodySizeLimitMiddleware:
    """Reject bodies larger than ``max_bytes`` with HTTP 413 before the app runs.

    ``Content-Length`` is checked first, so a declared oversized body is never read.
    Chunked bodies are buffered only up to the cap; crossing it responds 413 and
    drops the bytes. The application then receives a replay of a body that fit.
    Raising into FastAPI instead would be reported as a generic parse error.
    """

    def __init__(self, app: ASGIApp, *, max_bytes: int, on_too_large: Callable[[], None]) -> None:
        self._app = app
        self._max_bytes = max_bytes
        self._on_too_large = on_too_large

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        method = str(scope.get("method", "GET")).upper()
        length_header = headers.get("content-length")
        if method not in _BODY_METHODS and length_header is None:
            await self._app(scope, receive, send)
            return
        if length_header is not None:
            size = _parse_length(length_header)
            if size is None or size > self._max_bytes:
                await self._reject(scope, receive, send)
                return
        body = await _read_bounded(receive, self._max_bytes)
        if body is None:
            await self._reject(scope, receive, send)
            return
        await self._app(scope, _replay(body), send)

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        self._on_too_large()
        response = JSONResponse({"detail": "request body too large"}, status_code=413)
        await response(scope, receive, send)


def _parse_length(value: str) -> int | None:
    try:
        parsed = int(value)
    except ValueError:
        return None
    if parsed < 0:
        return None
    return parsed


async def _read_bounded(receive: Receive, max_bytes: int) -> bytes | None:
    """Read the request body, or ``None`` once it exceeds ``max_bytes``.

    The oversized bytes are not returned, so they are not logged or parsed.
    """
    chunks: list[bytes] = []
    size = 0
    while True:
        message = await receive()
        if message["type"] != "http.request":
            break
        chunk = bytes(message.get("body", b""))
        size += len(chunk)
        if size > max_bytes:
            return None
        if chunk:
            chunks.append(chunk)
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def _replay(body: bytes) -> Receive:
    sent = False

    async def receive() -> Message:
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return receive


def predict_log_fields(fields: MappingLike) -> dict[str, Any]:
    """Copy only the access-log keys a predict handler is allowed to set."""
    allowed = ("alias", "source", "fallback_reason", "identity_hash")
    return {key: fields[key] for key in allowed if key in fields}


MappingLike = MutableMapping[str, Any]
