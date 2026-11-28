"""Public webhook entry points; `mlflow-flagsmith serve` mounts the router.

``create_webhook_router`` imports FastAPI only when called, so importing this module
does not require the ``serve`` extra.
"""

from __future__ import annotations

from typing import Any

from mlflow_flagsmith.audit_apply import WebhookHandler, WebhookOutcome
from mlflow_flagsmith.config import AuditSettings

__all__ = ["WebhookHandler", "WebhookOutcome", "create_webhook_router"]


def create_webhook_router(handler: WebhookHandler, settings: AuditSettings) -> Any:
    """Build the ``POST`` webhook router. See :mod:`mlflow_flagsmith.adapters.webhook_http`."""
    from mlflow_flagsmith.adapters.webhook_http import create_webhook_router as build

    return build(handler, settings)
