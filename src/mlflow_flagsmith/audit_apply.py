"""Apply a verified Flagsmith webhook to MLflow model tags.

Ordering and the audit record are decided by :mod:`mlflow_flagsmith.audit`. This module
talks to the registry port. It logs the actor hash only, never the raw operator identity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

import structlog

from mlflow_flagsmith.audit import (
    TAG_ACTIVE_VERSIONS,
    TAG_ALIAS,
    TAG_ALIAS_REMOVED_AT,
    TAG_ALLOCATION_PCT,
    TAG_CHANGE_ID,
    TAG_CHANGED_BY,
    TAG_ENABLED,
    TAG_ENVIRONMENT,
    TAG_FLAG_KEY,
    TAG_LAST_CHANGE_AT,
    TAG_SOURCE,
    TAG_SPLIT,
    AliasAllocation,
    AuditRecord,
    Ignore,
    OutcomeName,
    decide,
    delivery_disposition,
    format_pct,
    parse_timestamp,
    parse_webhook,
    split_json,
    verify_signature,
)
from mlflow_flagsmith.config import AuditSettings
from mlflow_flagsmith.errors import RegistryReadError, WebhookPayloadError
from mlflow_flagsmith.ports import ModelAuditStore


@dataclass(frozen=True)
class WebhookOutcome:
    """Result of handling one delivery. ``reason`` is a stable code when ignored."""

    outcome: OutcomeName
    reason: str | None = None
    change_id: str | None = None


class WebhookHandler:
    """Verify, parse, order and apply one Flagsmith webhook delivery."""

    def __init__(
        self,
        settings: AuditSettings,
        store: ModelAuditStore,
        *,
        logger: structlog.stdlib.BoundLogger | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._log = logger or structlog.get_logger(__name__)

    def handle(self, body: bytes, signature: str | None) -> WebhookOutcome:
        """Handle one raw delivery.

        Raises:
            WebhookSignatureError: the signature is missing or wrong.
            WebhookPayloadError: the body is not a Flagsmith payload.
            RegistryReadError: MLflow could not be read or updated. Callers should
                surface this as a retryable failure.
        """
        unsigned = verify_signature(
            body,
            signature,
            self._settings.webhook_secret_text(),
            allow_unsigned=self._settings.allow_unsigned,
        )
        if unsigned:
            self._log.warning("webhook.unsigned", allow_unsigned=True)
        event = parse_webhook(body)
        decision = decide(
            event,
            flag_key=self._settings.flag_key,
            environment=self._settings.environment,
            default_alias=self._settings.default_alias,
            record_actor_raw=self._settings.audit_record_actor_raw,
        )
        if isinstance(decision, Ignore):
            self._log.info(
                "webhook.ignored", reason=decision.reason, flag_key=self._settings.flag_key
            )
            return WebhookOutcome("ignored", reason=decision.reason)
        outcome = self._apply_if_current(decision)
        self._log.info(
            "webhook.handled",
            outcome=outcome.outcome,
            change_id=decision.change_id,
            flag_key=decision.flag_key,
            actor=decision.actor_hash,
            source=decision.source,
        )
        return outcome

    def _apply_if_current(self, record: AuditRecord) -> WebhookOutcome:
        model = self._settings.model_name
        stored_id = self._store.get_registered_model_tag(model, TAG_CHANGE_ID)
        stored_at = _stored_time(
            self._store.get_registered_model_tag(model, TAG_LAST_CHANGE_AT), self._log
        )
        disposition = delivery_disposition(record, stored_change_id=stored_id, stored_at=stored_at)
        if disposition != "apply":
            return WebhookOutcome(disposition, change_id=record.change_id)
        _write_record(record, self._store, model, self._log)
        return WebhookOutcome("applied", change_id=record.change_id)


def _stored_time(value: str | None, log: structlog.stdlib.BoundLogger) -> datetime | None:
    if not value:
        return None
    try:
        return parse_timestamp(value)
    except WebhookPayloadError:
        log.warning("webhook.stored_timestamp_unreadable")
        return None


def _write_record(
    record: AuditRecord,
    store: ModelAuditStore,
    model_name: str,
    log: structlog.stdlib.BoundLogger,
) -> None:
    by_version: dict[str, list[AliasAllocation]] = {}
    for allocation in record.allocations:
        version = store.resolve_alias(model_name, allocation.alias)
        if version is None:
            log.warning("audit.alias_unresolved", alias=allocation.alias, model=model_name)
            continue
        by_version.setdefault(version, []).append(allocation)

    common = _common_tags(record)
    for version, allocations in by_version.items():
        store.set_model_version_tags(
            model_name, version, {**common, **_live_version_tags(allocations)}
        )
        store.delete_model_version_tag(model_name, version, TAG_ALIAS_REMOVED_AT)

    previous = _active_versions(
        store.get_registered_model_tag(model_name, TAG_ACTIVE_VERSIONS), log
    )
    for version in previous:
        if version in by_version:
            continue
        try:
            store.set_model_version_tags(
                model_name,
                version,
                {
                    **common,
                    TAG_ALIAS: "",
                    TAG_ALLOCATION_PCT: "0",
                    TAG_ALIAS_REMOVED_AT: record.timestamp,
                },
            )
        except RegistryReadError:
            log.warning("audit.removed_version_missing", version=version, model=model_name)

    store.set_registered_model_tags(
        model_name,
        {
            **common,
            TAG_SPLIT: split_json(record.allocations),
            TAG_ACTIVE_VERSIONS: json.dumps(sorted(by_version), separators=(",", ":")),
        },
    )


def _common_tags(record: AuditRecord) -> dict[str, str]:
    return {
        TAG_FLAG_KEY: record.flag_key,
        TAG_ENVIRONMENT: record.environment_label,
        TAG_ENABLED: "true" if record.enabled else "false",
        TAG_LAST_CHANGE_AT: record.timestamp,
        TAG_CHANGE_ID: record.change_id,
        TAG_CHANGED_BY: record.actor,
        TAG_SOURCE: record.source,
    }


def _live_version_tags(
    allocations: tuple[AliasAllocation, ...] | list[AliasAllocation],
) -> dict[str, str]:
    names = sorted({item.alias for item in allocations})
    percentage = sum(item.percentage for item in allocations)
    return {TAG_ALIAS: ",".join(names), TAG_ALLOCATION_PCT: format_pct(percentage)}


def _active_versions(raw: str | None, log: structlog.stdlib.BoundLogger) -> tuple[str, ...]:
    if not raw:
        return ()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("audit.active_versions_unreadable")
        return ()
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        log.warning("audit.active_versions_unreadable")
        return ()
    return tuple(parsed)
