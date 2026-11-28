"""FastAPI adapter for the Flagsmith webhook. FastAPI is imported lazily.

The core package imports without the ``serve`` extra. ``mlflow-flagsmith serve`` mounts
the router this module builds; this module does not create an application.

Annotations are evaluated immediately (no ``from __future__ import annotations``).
With postponed annotations FastAPI treats the ``Request`` parameter as a query field
and answers 422.
"""

from typing import Any

from mlflow_flagsmith.audit import SIGNATURE_HEADER
from mlflow_flagsmith.audit_apply import WebhookHandler, WebhookOutcome
from mlflow_flagsmith.config import AuditSettings
from mlflow_flagsmith.errors import WebhookPayloadError, WebhookSignatureError


def create_webhook_router(handler: WebhookHandler, settings: AuditSettings) -> Any:
    """Return an ``APIRouter`` with ``POST {settings.webhook_path}``.

    Accepted, ignored, stale and duplicate deliveries answer 200 so Flagsmith does not
    retry them. A bad signature is 401, a malformed body is 400, and a body over
    ``max_body_bytes`` is 413. Registry failures propagate and FastAPI renders them as
    500, which is what makes Flagsmith retry.

    The router carries the full path. Include it on the application without an extra
    prefix.

    ``handler.handle`` writes MLflow tags and may call the Flagsmith Admin API, both
    blocking, so it runs in the threadpool. On the event loop it would stall every
    other request the app is serving, including predictions.

    Raises:
        ImportError: fastapi is not installed.
    """
    try:
        from fastapi import APIRouter, Request
        from fastapi.responses import JSONResponse
        from starlette.concurrency import run_in_threadpool
    except ImportError as err:
        raise ImportError(
            "fastapi is required to receive Flagsmith webhooks; install the 'serve' extra"
        ) from err

    router = APIRouter()

    async def flagsmith_webhook(request: Request) -> JSONResponse:
        length_error = _content_length_error(request.headers.get("content-length"), settings)
        if length_error is not None:
            detail, status = length_error
            return JSONResponse({"detail": detail}, status_code=status)
        body = await request.body()
        if len(body) > settings.max_body_bytes:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        signature = request.headers.get(SIGNATURE_HEADER)
        try:
            outcome = await run_in_threadpool(handler.handle, body, signature)
        except WebhookSignatureError:
            return JSONResponse({"detail": "invalid signature"}, status_code=401)
        except WebhookPayloadError as err:
            return JSONResponse({"detail": str(err)}, status_code=400)
        return JSONResponse(_body(outcome))

    router.add_api_route(
        settings.webhook_path,
        flagsmith_webhook,
        methods=["POST"],
        name="flagsmith_webhook",
    )
    return router


def _content_length_error(header: str | None, settings: AuditSettings) -> tuple[str, int] | None:
    if header is None:
        return None
    try:
        declared = int(header)
    except ValueError:
        return ("invalid content-length", 400)
    if declared > settings.max_body_bytes:
        return ("request body too large", 413)
    return None


def _body(outcome: WebhookOutcome) -> dict[str, str | None]:
    return {"outcome": outcome.outcome, "reason": outcome.reason, "change_id": outcome.change_id}
