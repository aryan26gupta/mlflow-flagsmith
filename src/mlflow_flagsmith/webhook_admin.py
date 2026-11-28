"""Create or update the Flagsmith environment webhook that feeds the audit trail.

Dry-run by default, matching the other mutating commands. The webhook secret is never
included in the plan text or JSON.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import ClassVar, TextIO
from urllib.parse import urlparse

import structlog

from mlflow_flagsmith.admin_models import EnvironmentWebhook
from mlflow_flagsmith.config import AdminSettings, AuditSettings
from mlflow_flagsmith.errors import ConfigurationError
from mlflow_flagsmith.planning import (
    ApplyResult,
    Change,
    Plan,
    execute_plan,
    exit_code,
    render_json,
    render_text,
)
from mlflow_flagsmith.ports import FlagsmithAdminPort


@dataclass(frozen=True)
class RegisterWebhook(Change):
    """Create or update the single webhook pointed at ``url``."""

    kind: ClassVar[str] = "register_webhook"
    action: str
    webhook_id: int | None
    url: str
    secret_changes: bool

    def describe(self) -> str:
        if self.action == "create":
            secret = "with a signing secret" if self.secret_changes else "without a signing secret"
            return f"create environment webhook {self.url} ({secret})"
        secret = ", signing secret changes" if self.secret_changes else ""
        return f"update webhook {self.webhook_id} at {self.url}{secret}"


def plan_register(
    existing: tuple[EnvironmentWebhook, ...],
    *,
    url: str,
    secret: str,
) -> Plan:
    """Plan a create, an update, or a no-op for ``url``.

    The secret is compared and then dropped; it is not copied onto the plan.
    """
    matches = [hook for hook in existing if hook.url == url]
    notes: tuple[str, ...] = ()
    if len(matches) > 1:
        notes = ("more than one webhook uses this URL; the lowest id is the one updated",)
        matches.sort(key=lambda hook: hook.id)
    if not matches:
        return Plan(
            changes=(RegisterWebhook("create", None, url, bool(secret)),),
            notes=notes,
        )
    current = matches[0]
    secret_changes = current.secret != secret
    if not secret_changes and current.enabled:
        return Plan(notes=notes)
    return Plan(
        changes=(RegisterWebhook("update", current.id, url, secret_changes),),
        notes=notes,
    )


class WebhookRegistrar:
    """Applies a :class:`RegisterWebhook` plan through the admin port."""

    def __init__(
        self,
        admin: FlagsmithAdminPort,
        environment_key: str,
        secret: str,
        *,
        logger: structlog.stdlib.BoundLogger | None = None,
    ) -> None:
        self._admin = admin
        self._environment_key = environment_key
        self._secret = secret
        self._log = logger or structlog.get_logger(__name__)

    def apply(self, plan: Plan) -> ApplyResult:
        def apply_change(change: Change) -> None:
            if not isinstance(change, RegisterWebhook):
                raise ConfigurationError(f"unexpected change {change.kind}")
            if change.action == "create":
                self._admin.create_environment_webhook(
                    self._environment_key, change.url, self._secret, enabled=True
                )
                return
            if change.webhook_id is None:
                raise ConfigurationError("update is missing a webhook id")
            self._admin.update_environment_webhook(
                self._environment_key,
                change.webhook_id,
                change.url,
                self._secret,
                enabled=True,
            )

        return execute_plan(plan, apply_change, self._log)


def register_webhook_command(
    args: argparse.Namespace,
    settings: AdminSettings,
    admin: FlagsmithAdminPort,
    out: TextIO,
) -> int:
    """Dry-run or apply ``webhook register``. Returns a process exit code."""
    url = _require_url(str(args.url))
    secret, allow_unsigned = _secret(settings, force_unsigned=bool(args.allow_unsigned))
    if args.apply and not secret and not allow_unsigned:
        raise ConfigurationError(
            "MLFLOW_FLAGSMITH_WEBHOOK_SECRET is not set; "
            "pass --allow-unsigned to register an unsigned webhook"
        )
    existing = admin.list_environment_webhooks(settings.environment_key)
    plan = plan_register(existing, url=url, secret=secret)
    if not secret and not allow_unsigned:
        plan = Plan(
            changes=plan.changes,
            notes=(
                *plan.notes,
                "no webhook secret is set; --apply will refuse until "
                "MLFLOW_FLAGSMITH_WEBHOOK_SECRET is set or --allow-unsigned is passed",
            ),
            drift=plan.drift,
            blockers=plan.blockers,
        )
    result = None
    if args.apply and plan.changes and not plan.is_blocked:
        result = WebhookRegistrar(admin, settings.environment_key, secret).apply(plan)
    title = f"webhook register {url}"
    if args.output == "json":
        print(render_json("webhook register", plan, result, apply=bool(args.apply)), file=out)
    else:
        print(render_text(title, plan, result, apply=bool(args.apply)), file=out)
    return exit_code(plan, apply=bool(args.apply), result=result)


def _require_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError("--url must be an http(s) URL")
    return url.strip()


def _secret(settings: AdminSettings, *, force_unsigned: bool) -> tuple[str, bool]:
    """Read the webhook secret from ``MLFLOW_FLAGSMITH_WEBHOOK_SECRET``.

    ``model_name`` and ``flag_key`` are required by :class:`AuditSettings` but unused
    here, so a placeholder fills them when the operator has not configured a model.
    """
    model_name = settings.model_name or "model"
    flag_key = settings.flag_key or "flag"
    if force_unsigned:
        loaded = AuditSettings(
            model_name=model_name,
            flag_key=flag_key,
            default_alias=settings.default_alias,
            allow_unsigned=True,
        )
    else:
        loaded = AuditSettings(
            model_name=model_name,
            flag_key=flag_key,
            default_alias=settings.default_alias,
        )
    return loaded.webhook_secret_text() or "", loaded.allow_unsigned
