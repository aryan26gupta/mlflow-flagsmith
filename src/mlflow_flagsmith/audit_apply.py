"""Apply a verified Flagsmith webhook to MLflow model tags.

Ordering and the audit record are decided by :mod:`mlflow_flagsmith.audit`. This module
talks to the registry port. It logs the actor hash only, never the raw operator identity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import structlog

from mlflow_flagsmith.admin_models import ExperimentCohort
from mlflow_flagsmith.audit import (
    INVALID_ALIAS,
    OPEN_EXPERIMENT_STATUSES,
    TAG_ACTIVE_VERSIONS,
    TAG_ALIAS,
    TAG_ALIAS_REMOVED_AT,
    TAG_ALLOCATION_PCT,
    TAG_CHANGE_ID,
    TAG_CHANGED_BY,
    TAG_ENABLED,
    TAG_ENVIRONMENT,
    TAG_EXPERIMENT_ACTIVE_VERSIONS,
    TAG_EXPERIMENT_ALLOCATION,
    TAG_EXPERIMENT_CHANGE_ID,
    TAG_EXPERIMENT_ENDED_AT,
    TAG_EXPERIMENT_ID,
    TAG_EXPERIMENT_LAST_CHANGE_AT,
    TAG_EXPERIMENT_ROLLOUT,
    TAG_EXPERIMENT_SPLIT,
    TAG_EXPERIMENT_STATUS,
    TAG_FLAG_KEY,
    TAG_LAST_CHANGE_AT,
    TAG_SOURCE,
    TAG_SPLIT,
    AliasAllocation,
    AuditRecord,
    ExperimentRecord,
    Ignore,
    OutcomeName,
    allocations_from_values,
    decide,
    delivery_disposition,
    experiment_last_change_tag,
    format_pct,
    last_change_tag,
    parse_timestamp,
    parse_webhook,
    split_json,
    verify_signature,
    with_live_state,
)
from mlflow_flagsmith.config import AuditSettings
from mlflow_flagsmith.errors import RegistryReadError, WebhookPayloadError
from mlflow_flagsmith.ports import ExperimentLookup, FlagStateLookup, ModelAuditStore

EQUAL_TIMESTAMP_NO_LOOKUP = "equal_timestamp_no_lookup"
"""Outcome reason when a tied timestamp cannot be resolved because no admin lookup is configured."""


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
        experiments: ExperimentLookup | None = None,
        flag_states: FlagStateLookup | None = None,
        *,
        logger: structlog.stdlib.BoundLogger | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._experiments = experiments
        self._flag_states = flag_states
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
        if isinstance(decision, ExperimentRecord):
            outcome = self._apply_segment_experiment(decision)
        else:
            outcome = self._apply_if_current(decision)
        self._log.info(
            "webhook.handled",
            outcome=outcome.outcome,
            change_id=decision.change_id,
            flag_key=decision.flag_key,
            actor=decision.actor_hash,
            source=decision.source,
            created=isinstance(decision, AuditRecord) and decision.created,
        )
        return outcome

    def _apply_if_current(self, record: AuditRecord) -> WebhookOutcome:
        model = self._settings.model_name
        disposition = delivery_disposition(
            record,
            stored_change_id=self._store.get_registered_model_tag(model, TAG_CHANGE_ID),
            stored_at=_stored_time(
                self._store.get_registered_model_tag(model, last_change_tag(record.watermark_key)),
                self._log,
            ),
        )
        if disposition == "stale":
            return WebhookOutcome("stale", change_id=record.change_id)
        if disposition == "equal":
            return self._apply_live_default(record)
        # Look up before writing the default high-water mark. A failure here is retryable
        # and must not leave the default change recorded without the cohort.
        experiment_outcome = self._sync_experiment_from_lookup(record)
        if disposition == "apply":
            _write_record(record, self._store, model, self._log)
            return WebhookOutcome("applied", change_id=record.change_id)
        if experiment_outcome == "applied":
            return WebhookOutcome("applied", change_id=record.change_id)
        return WebhookOutcome(disposition, change_id=record.change_id)

    def _apply_live_default(self, record: AuditRecord) -> WebhookOutcome:
        """Apply the current environment default for a timestamp that did not move.

        The payload body may be a late intermediate state. The admin API is the source
        of the split. A lookup that is not configured cannot tell those apart, so the
        delivery is ignored and Flagsmith does not retry it.
        """
        if self._flag_states is None:
            self._log.warning(
                "webhook.equal_timestamp_no_lookup",
                flag_key=record.flag_key,
                reason=EQUAL_TIMESTAMP_NO_LOOKUP,
            )
            return WebhookOutcome(
                "ignored", reason=EQUAL_TIMESTAMP_NO_LOOKUP, change_id=record.change_id
            )
        live = self._flag_states.environment_default(record.flag_key)
        allocations = allocations_from_values(
            control_value=live.control_value,
            variant_values=live.variants,
            default_alias=self._settings.default_alias,
        )
        refreshed = with_live_state(record, enabled=live.enabled, allocations=allocations)
        # Same order as a normal apply: cohort lookup failure must not advance the default.
        # It also runs when the default is unchanged: starting an experiment keeps the
        # default at 100% control and only moves the experiment status.
        experiment_outcome = self._sync_experiment_from_lookup(refreshed)
        if _recorded_matches(self._store, self._settings.model_name, live.enabled, allocations):
            outcome: OutcomeName = "applied" if experiment_outcome == "applied" else "duplicate"
            return WebhookOutcome(outcome, change_id=record.change_id)
        _write_record(refreshed, self._store, self._settings.model_name, self._log)
        return WebhookOutcome("applied", change_id=refreshed.change_id)

    def _apply_segment_experiment(self, record: ExperimentRecord) -> WebhookOutcome:
        """Record a cohort that arrived on the webhook itself.

        Ordering uses the experiment namespace only. The environment-default tags stay
        as they were: this state is not what identities outside the cohort receive.
        """
        model = self._settings.model_name
        stored_at = _stored_time(
            self._store.get_registered_model_tag(
                model, experiment_last_change_tag(record.watermark_key)
            ),
            self._log,
        )
        if stored_at is not None and record.changed_at < stored_at:
            return WebhookOutcome("stale", change_id=record.change_id)
        cohort = self._matching_cohort(record.experiment_id, record.flag_key)
        closing = record.closing or (cohort is not None and cohort.status == "completed")
        if closing:
            outcome = _mark_experiment_completed(
                record, cohort, self._store, model, self._log, allocations=record.allocations
            )
        else:
            status = cohort.status if cohort is not None else "running"
            rollout = cohort.rollout_percentage if cohort is not None else None
            outcome = _write_experiment(
                record,
                self._store,
                model,
                self._log,
                experiment_id=record.experiment_id,
                status=status,
                rollout_percentage=rollout,
                allocations=record.allocations,
                ended_at="",
            )
        return WebhookOutcome(outcome, change_id=record.change_id)

    def _sync_experiment_from_lookup(self, record: AuditRecord) -> OutcomeName | None:
        """Record the cohort the admin API currently has for this flag.

        Returns the experiment-namespace disposition, or ``None`` when there is nothing
        to record. Raises ``FlagsmithAdminError`` when the lookup cannot be completed.
        """
        if self._experiments is None:
            self._log.warning("webhook.experiment_lookup_unavailable", flag_key=record.flag_key)
            return None
        cohorts = self._experiments.experiments_for_feature(record.flag_key)
        active = [cohort for cohort in cohorts if cohort.status in OPEN_EXPERIMENT_STATUSES]
        if active:
            cohort = max(active, key=lambda item: item.experiment_id)
            allocations = allocations_from_values(
                control_value=cohort.control_value,
                variant_values=cohort.variants,
                default_alias=self._settings.default_alias,
            )
            return _write_experiment(
                record,
                self._store,
                self._settings.model_name,
                self._log,
                experiment_id=cohort.experiment_id,
                status=cohort.status,
                rollout_percentage=cohort.rollout_percentage,
                allocations=allocations,
                ended_at="",
            )
        if not _experiment_is_open(self._store, self._settings.model_name):
            return None
        completed = [cohort for cohort in cohorts if cohort.status == "completed"]
        latest = max(completed, key=lambda item: item.experiment_id) if completed else None
        return _mark_experiment_completed(
            record, latest, self._store, self._settings.model_name, self._log, allocations=None
        )

    def _matching_cohort(self, experiment_id: int, feature_name: str) -> ExperimentCohort | None:
        if self._experiments is None:
            self._log.warning("webhook.experiment_lookup_unavailable", flag_key=feature_name)
            return None
        cohorts = self._experiments.experiments_for_feature(feature_name)
        return next((item for item in cohorts if item.experiment_id == experiment_id), None)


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

    _warn_invalid(record.allocations, log)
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
            # Ordering reads this keyed tag. ``flagsmith.last_change_at`` stays the
            # human-readable time of the last apply, including on model versions.
            last_change_tag(record.watermark_key): record.timestamp,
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


def _write_experiment(
    record: AuditRecord | ExperimentRecord,
    store: ModelAuditStore,
    model_name: str,
    log: structlog.stdlib.BoundLogger,
    *,
    experiment_id: int,
    status: str,
    rollout_percentage: float | None,
    allocations: tuple[AliasAllocation, ...],
    ended_at: str,
) -> OutcomeName:
    change_id = f"experiment:{experiment_id}:{status}:{record.change_id}"
    disposition = _experiment_disposition(store, model_name, record, change_id, log)
    if disposition != "apply":
        return disposition
    _warn_invalid(allocations, log)
    by_version = _versions_for(allocations, store, model_name, log)
    for version, grouped in by_version.items():
        percentage = sum(item.percentage for item in grouped)
        store.set_model_version_tags(
            model_name, version, {TAG_EXPERIMENT_ALLOCATION: format_pct(percentage)}
        )
    previous = _active_versions(
        store.get_registered_model_tag(model_name, TAG_EXPERIMENT_ACTIVE_VERSIONS), log
    )
    for version in previous:
        if version in by_version:
            continue
        try:
            store.set_model_version_tags(model_name, version, {TAG_EXPERIMENT_ALLOCATION: "0"})
        except RegistryReadError:
            log.warning("audit.experiment_version_missing", version=version, model=model_name)
    store.set_registered_model_tags(
        model_name,
        {
            TAG_EXPERIMENT_ID: str(experiment_id),
            TAG_EXPERIMENT_STATUS: status,
            TAG_EXPERIMENT_SPLIT: split_json(allocations),
            TAG_EXPERIMENT_ROLLOUT: format_pct(rollout_percentage)
            if rollout_percentage is not None
            else "",
            TAG_EXPERIMENT_LAST_CHANGE_AT: record.timestamp,
            experiment_last_change_tag(record.watermark_key): record.timestamp,
            TAG_EXPERIMENT_CHANGE_ID: change_id,
            TAG_EXPERIMENT_ENDED_AT: ended_at,
            TAG_EXPERIMENT_ACTIVE_VERSIONS: json.dumps(sorted(by_version), separators=(",", ":")),
        },
    )
    return "applied"


def _mark_experiment_completed(
    record: AuditRecord | ExperimentRecord,
    cohort: ExperimentCohort | None,
    store: ModelAuditStore,
    model_name: str,
    log: structlog.stdlib.BoundLogger,
    *,
    allocations: tuple[AliasAllocation, ...] | None,
) -> OutcomeName:
    stored_id = store.get_registered_model_tag(model_name, TAG_EXPERIMENT_ID)
    experiment_id = cohort.experiment_id if cohort is not None else _optional_int(stored_id)
    if experiment_id is None:
        return "duplicate"
    change_id = f"experiment:{experiment_id}:completed:{record.change_id}"
    disposition = _experiment_disposition(store, model_name, record, change_id, log)
    if disposition != "apply":
        return disposition
    previous = _active_versions(
        store.get_registered_model_tag(model_name, TAG_EXPERIMENT_ACTIVE_VERSIONS), log
    )
    for version in previous:
        try:
            store.set_model_version_tags(model_name, version, {TAG_EXPERIMENT_ALLOCATION: "0"})
        except RegistryReadError:
            log.warning("audit.experiment_version_missing", version=version, model=model_name)
    tags: dict[str, str] = {
        TAG_EXPERIMENT_ID: str(experiment_id),
        TAG_EXPERIMENT_STATUS: "completed",
        TAG_EXPERIMENT_ENDED_AT: record.timestamp,
        TAG_EXPERIMENT_LAST_CHANGE_AT: record.timestamp,
        experiment_last_change_tag(record.watermark_key): record.timestamp,
        TAG_EXPERIMENT_CHANGE_ID: change_id,
        TAG_EXPERIMENT_ACTIVE_VERSIONS: "[]",
    }
    if allocations is not None:
        tags[TAG_EXPERIMENT_SPLIT] = split_json(allocations)
    store.set_registered_model_tags(model_name, tags)
    return "applied"


def _experiment_disposition(
    store: ModelAuditStore,
    model_name: str,
    record: AuditRecord | ExperimentRecord,
    change_id: str,
    log: structlog.stdlib.BoundLogger,
) -> Literal["apply", "stale", "duplicate"]:
    stored_id = store.get_registered_model_tag(model_name, TAG_EXPERIMENT_CHANGE_ID)
    stored_at = _stored_time(
        store.get_registered_model_tag(
            model_name, experiment_last_change_tag(record.watermark_key)
        ),
        log,
    )
    if stored_id == change_id:
        return "duplicate"
    if stored_at is not None and record.changed_at < stored_at:
        return "stale"
    return "apply"


def _recorded_matches(
    store: ModelAuditStore,
    model_name: str,
    enabled: bool,
    allocations: tuple[AliasAllocation, ...],
) -> bool:
    """True when the registered model already shows this environment default."""
    stored_split = store.get_registered_model_tag(model_name, TAG_SPLIT)
    stored_enabled = store.get_registered_model_tag(model_name, TAG_ENABLED)
    if stored_split is None or stored_enabled is None:
        return False
    enabled_text = "true" if enabled else "false"
    return stored_split == split_json(allocations) and stored_enabled == enabled_text


def _experiment_is_open(store: ModelAuditStore, model_name: str) -> bool:
    status = store.get_registered_model_tag(model_name, TAG_EXPERIMENT_STATUS)
    return status in OPEN_EXPERIMENT_STATUSES


def _versions_for(
    allocations: tuple[AliasAllocation, ...],
    store: ModelAuditStore,
    model_name: str,
    log: structlog.stdlib.BoundLogger,
) -> dict[str, list[AliasAllocation]]:
    by_version: dict[str, list[AliasAllocation]] = {}
    for allocation in allocations:
        version = store.resolve_alias(model_name, allocation.alias)
        if version is None:
            log.warning("audit.alias_unresolved", alias=allocation.alias, model=model_name)
            continue
        by_version.setdefault(version, []).append(allocation)
    return by_version


def _warn_invalid(
    allocations: tuple[AliasAllocation, ...], log: structlog.stdlib.BoundLogger
) -> None:
    count = sum(1 for item in allocations if item.alias == INVALID_ALIAS)
    if count:
        log.warning("audit.invalid_flag_value", count=count)


def _optional_int(value: str | None) -> int | None:
    if value is None or not value.isdigit():
        return None
    return int(value)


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
