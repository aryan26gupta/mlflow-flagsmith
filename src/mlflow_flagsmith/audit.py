"""Pure flag-change audit: signature, payload, allocation record, delivery order.

No I/O. The wire format was verified against Flagsmith 2.295.2; see
``docs/flagsmith-webhooks.md``. Operator identities stay out of log messages: this module
does not log, and ``repr`` of a parsed event redacts ``changed_by``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Literal

from mlflow_flagsmith.errors import WebhookPayloadError, WebhookSignatureError
from mlflow_flagsmith.identity import identity_hash
from mlflow_flagsmith.sync import alias_of_value

SIGNATURE_HEADER = "X-Flagsmith-Signature"

TAG_PREFIX = "flagsmith."
TAG_FLAG_KEY = "flagsmith.flag_key"
TAG_ENVIRONMENT = "flagsmith.environment"
TAG_ALIAS = "flagsmith.alias"
TAG_ALLOCATION_PCT = "flagsmith.allocation_pct"
TAG_ENABLED = "flagsmith.enabled"
TAG_LAST_CHANGE_AT = "flagsmith.last_change_at"
TAG_CHANGE_ID = "flagsmith.change_id"
TAG_CHANGED_BY = "flagsmith.changed_by"
TAG_SOURCE = "flagsmith.source"
TAG_ALIAS_REMOVED_AT = "flagsmith.alias_removed_at"
TAG_SPLIT = "flagsmith.split"
TAG_ACTIVE_VERSIONS = "flagsmith.active_versions"
TAG_EXPERIMENT_ALLOCATION = "flagsmith.experiment.allocation_pct"
TAG_EXPERIMENT_ID = "flagsmith.experiment.id"
TAG_EXPERIMENT_STATUS = "flagsmith.experiment.status"
TAG_EXPERIMENT_SPLIT = "flagsmith.experiment.split"
TAG_EXPERIMENT_ROLLOUT = "flagsmith.experiment.rollout_pct"
TAG_EXPERIMENT_LAST_CHANGE_AT = "flagsmith.experiment.last_change_at"
TAG_EXPERIMENT_CHANGE_ID = "flagsmith.experiment.change_id"
TAG_EXPERIMENT_ENDED_AT = "flagsmith.experiment.ended_at"
TAG_EXPERIMENT_ACTIVE_VERSIONS = "flagsmith.experiment.active_versions"

INVALID_ALIAS = "invalid"
"""Stored in place of a flag value the router cannot parse. Never a raw JSON blob."""

OPEN_EXPERIMENT_STATUSES = frozenset({"created", "running", "paused"})
_EXPERIMENT_SEGMENT = re.compile(r"^experiment-(\d+)-rollout$")
TAG_MODEL_NAME = "flagsmith.model_name"
TAG_DEFAULT_ALIAS = "flagsmith.default_alias"
TAG_ALIASES = "flagsmith.aliases"
TAG_ENVIRONMENT_NAME = "flagsmith.environment_name"

FLAG_UPDATED = "FLAG_UPDATED"
FLAG_DELETED = "FLAG_DELETED"
AUDIT_LOG_CREATED = "AUDIT_LOG_CREATED"
NEW_VERSION_PUBLISHED = "NEW_VERSION_PUBLISHED"
_FLAG_EVENTS = frozenset({FLAG_UPDATED, FLAG_DELETED})

OutcomeName = Literal["applied", "ignored", "stale", "duplicate"]
Disposition = Literal["apply", "stale", "duplicate", "equal"]

_IGNORE_OTHER_FLAG = "other_flag"
_IGNORE_OTHER_ENVIRONMENT = "other_environment"
_IGNORE_NOT_DEFAULT = "not_environment_default"
_IGNORE_AUDIT_LOG = "audit_log"
_IGNORE_SUMMARY = "summary_event"
_IGNORE_UNKNOWN = "unknown_event"


def verify_signature(
    body: bytes,
    header: str | None,
    secret: str | None,
    *,
    allow_unsigned: bool,
) -> bool:
    """Check ``X-Flagsmith-Signature`` against ``body``.

    Returns True when the delivery was accepted *because* unsigned deliveries are allowed
    (the caller logs that warning). A configured secret always wins: a missing or wrong
    signature is rejected even when ``allow_unsigned`` is set. Comparison is constant-time
    and covers the raw body bytes, which is what Flagsmith signs.

    Raises:
        WebhookSignatureError: the signature is missing, unverifiable, or wrong.
    """
    if secret:
        provided = (header or "").strip().lower()
        if not provided:
            raise WebhookSignatureError("webhook signature is missing")
        expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, provided):
            raise WebhookSignatureError("webhook signature is invalid")
        return False
    if header is not None and header.strip():
        raise WebhookSignatureError("webhook signature cannot be verified without a secret")
    if not allow_unsigned:
        raise WebhookSignatureError("unsigned webhooks are rejected")
    return True


@dataclass(frozen=True)
class VariantAllocation:
    """One multivariate option inside a flag state."""

    option_id: int | None
    value: str | None
    percentage: float


@dataclass(frozen=True, repr=False)
class FlagState:
    """The ``new_state`` / ``previous_state`` object of a flag webhook."""

    feature_name: str | None
    feature_id: int | None
    environment_id: int | None
    environment_name: str | None
    enabled: bool
    control_value: str | None
    allocations: tuple[VariantAllocation, ...]
    identity_set: bool
    segment_set: bool
    segment_name: str | None
    experiment_id: int | None

    def __repr__(self) -> str:
        return (
            f"FlagState(feature_name={self.feature_name!r}, enabled={self.enabled}, "
            f"environment_name={self.environment_name!r})"
        )


@dataclass(frozen=True, repr=False)
class FlagChangeEvent:
    """A ``FLAG_UPDATED`` or ``FLAG_DELETED`` delivery."""

    event_type: str
    changed_by: str
    timestamp_raw: str
    changed_at: datetime
    new_state: FlagState | None
    previous_state: FlagState | None

    def __repr__(self) -> str:
        feature = self.new_state.feature_name if self.new_state else None
        return (
            f"FlagChangeEvent(event_type={self.event_type!r}, feature={feature!r}, "
            "changed_by='***')"
        )


@dataclass(frozen=True, repr=False)
class AuditLogEvent:
    """An organisation ``AUDIT_LOG_CREATED`` delivery. The author email is not stored."""

    log_id: int | None
    created_raw: str
    message: str
    related_object_type: str | None
    related_object_id: int | None
    environment_id: int | None
    environment_name: str | None
    has_author: bool

    def __repr__(self) -> str:
        return (
            f"AuditLogEvent(log_id={self.log_id}, "
            f"related_object_type={self.related_object_type!r}, has_author={self.has_author})"
        )


@dataclass(frozen=True, repr=False)
class VersionPublishedEvent:
    """A ``NEW_VERSION_PUBLISHED`` summary. The publisher email is not stored."""

    feature_name: str | None
    feature_id: int | None
    version_id: str | None

    def __repr__(self) -> str:
        return (
            f"VersionPublishedEvent(feature_name={self.feature_name!r}, "
            f"version_id={self.version_id!r})"
        )


@dataclass(frozen=True)
class UnknownEvent:
    """An event type this receiver does not act on."""

    event_type: str


ParsedEvent = FlagChangeEvent | AuditLogEvent | VersionPublishedEvent | UnknownEvent


@dataclass(frozen=True)
class AliasAllocation:
    """One alias's share of the environment-default split. Control includes the remainder."""

    alias: str
    percentage: float
    is_control: bool


@dataclass(frozen=True, repr=False)
class AuditRecord:
    """What to write to MLflow for one accepted flag change.

    ``created`` is true when this ``FLAG_UPDATED`` had no ``previous_state``: Flagsmith
    sends that shape for a brand-new feature, and ``timestamp`` is then the feature's
    creation time. ``watermark_key`` is the per-flag ordering identity.
    """

    flag_key: str
    enabled: bool
    changed_at: datetime
    timestamp: str
    change_id: str
    source: str
    actor: str
    actor_hash: str
    environment_label: str
    allocations: tuple[AliasAllocation, ...]
    environment_id: int | None
    feature_id: int | None
    watermark_key: str
    created: bool

    def __repr__(self) -> str:
        return (
            f"AuditRecord(flag_key={self.flag_key!r}, change_id={self.change_id!r}, "
            f"enabled={self.enabled}, actor='***')"
        )


@dataclass(frozen=True)
class Ignore:
    """The delivery parsed, and this receiver deliberately did not apply it."""

    reason: str


@dataclass(frozen=True, repr=False)
class ExperimentRecord:
    """A cohort split from an experiment rollout segment, when the payload carries one.

    Flagsmith 2.295.2 does not put this segment on the environment webhook. The handler
    records the cohort from the admin API instead, and uses this record only if a
    delivery does include ``feature_segment.segment.name == experiment-{id}-rollout``.
    """

    experiment_id: int
    closing: bool
    flag_key: str
    enabled: bool
    changed_at: datetime
    timestamp: str
    change_id: str
    source: str
    actor: str
    actor_hash: str
    environment_label: str
    allocations: tuple[AliasAllocation, ...]
    watermark_key: str

    def __repr__(self) -> str:
        return (
            f"ExperimentRecord(experiment_id={self.experiment_id}, closing={self.closing}, "
            f"change_id={self.change_id!r}, actor='***')"
        )


Decision = AuditRecord | ExperimentRecord | Ignore


def parse_webhook(body: bytes) -> ParsedEvent:
    """Parse a raw webhook body into a typed event.

    Raises:
        WebhookPayloadError: the body is not the JSON object Flagsmith sends.
    """
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise WebhookPayloadError("webhook body is not UTF-8 JSON") from err
    if not isinstance(payload, dict):
        raise WebhookPayloadError("webhook body must be a JSON object")
    event_type = payload.get("event_type")
    data = payload.get("data")
    if not isinstance(event_type, str) or not event_type:
        raise WebhookPayloadError("webhook event_type must be a string")
    if not isinstance(data, dict):
        raise WebhookPayloadError("webhook data must be an object")
    if event_type in _FLAG_EVENTS:
        return _parse_flag_event(event_type, data)
    if event_type == AUDIT_LOG_CREATED:
        return _parse_audit_log(data)
    if event_type == NEW_VERSION_PUBLISHED:
        return _parse_version(data)
    return UnknownEvent(event_type)


def decide(
    event: ParsedEvent,
    *,
    flag_key: str,
    environment: str | None,
    default_alias: str,
    record_actor_raw: bool,
) -> Decision:
    """Turn a parsed event into an audit record, or a reason to ignore it."""
    if isinstance(event, UnknownEvent):
        return Ignore(_IGNORE_UNKNOWN)
    if isinstance(event, AuditLogEvent):
        if not _label_matches(environment, event.environment_name, event.environment_id):
            return Ignore(_IGNORE_OTHER_ENVIRONMENT)
        return Ignore(_IGNORE_AUDIT_LOG)
    if isinstance(event, VersionPublishedEvent):
        if event.feature_name != flag_key:
            return Ignore(_IGNORE_OTHER_FLAG)
        return Ignore(_IGNORE_SUMMARY)
    return _decide_flag(
        event,
        flag_key=flag_key,
        environment=environment,
        default_alias=default_alias,
        record_actor_raw=record_actor_raw,
    )


def watermark_key(
    *,
    environment_id: int | None,
    feature_id: int | None,
    environment_name: str | None,
    feature_name: str,
) -> str:
    """Identity of one flag in one environment, used as the suffix of the ordering tag.

    Numeric ids are used when the payload has them. A missing id falls back to the
    name, which is the only identity available then. Dots and digits are valid in an
    MLflow tag key.
    """
    environment = str(environment_id) if environment_id is not None else (environment_name or "")
    feature = str(feature_id) if feature_id is not None else feature_name
    return f"{environment}.{feature}"


def last_change_tag(key: str) -> str:
    """Registered-model tag that stores the ordering watermark for one flag."""
    return f"{TAG_LAST_CHANGE_AT}.{key}"


def experiment_last_change_tag(key: str) -> str:
    """Registered-model tag that stores the experiment ordering watermark for one flag."""
    return f"{TAG_EXPERIMENT_LAST_CHANGE_AT}.{key}"


def delivery_disposition(
    record: AuditRecord,
    *,
    stored_change_id: str | None,
    stored_at: datetime | None,
) -> Disposition:
    """Decide whether this delivery may write.

    An equal ``change_id`` is a retry of the event already recorded (``duplicate``).
    An older timestamp than the keyed watermark is ``stale``. A newer timestamp, or no
    watermark, is applied from the payload. An equal timestamp is not ordered by
    arrival: Flagsmith stamps ``data.timestamp`` from the environment feature-state
    history row, and a weight-only edit does not advance that row, so the caller
    re-reads the live environment default (``equal``). ``FLAG_DELETED`` keeps the
    previous rule and is applied on a tie, from its own body.
    """
    if stored_change_id and stored_change_id == record.change_id:
        return "duplicate"
    if stored_at is not None and record.changed_at < stored_at:
        return "stale"
    if stored_at is not None and record.changed_at == stored_at and record.source != FLAG_DELETED:
        return "equal"
    return "apply"


def with_live_state(
    record: AuditRecord,
    *,
    enabled: bool,
    allocations: tuple[AliasAllocation, ...],
) -> AuditRecord:
    """Replace the payload split with the live environment default.

    The change id is recomputed so it fingerprints the split that will be stored.
    The timestamp is unchanged, because a weight-only edit does not move it.
    """
    feature_part = record.feature_id if record.feature_id is not None else record.flag_key
    env_part = record.environment_id if record.environment_id is not None else ""
    change_id = _change_id(
        record.source, env_part, feature_part, record.timestamp, allocations=allocations
    )
    return replace(record, enabled=enabled, change_id=change_id, allocations=allocations)


def experiment_id_from_segment_name(name: str) -> int | None:
    """Return the id in ``experiment-{id}-rollout``, the system segment Flagsmith creates."""
    match = _EXPERIMENT_SEGMENT.fullmatch(name)
    if match is None:
        return None
    return int(match.group(1))


def route_alias(value: str | None, *, fallback: str | None) -> str:
    """Map a flag value to the alias the router would serve.

    A missing value uses ``fallback`` (the control default). A value
    ``parse_flag_value`` rejects becomes :data:`INVALID_ALIAS`, so a JSON blob is never
    stored as an alias name.
    """
    if value is None or not value.strip():
        return fallback if fallback is not None else INVALID_ALIAS
    parsed = alias_of_value(value)
    return parsed if parsed is not None else INVALID_ALIAS


def allocations_from_values(
    *,
    control_value: str | None,
    variant_values: Sequence[tuple[str | None, float]],
    default_alias: str,
) -> tuple[AliasAllocation, ...]:
    """Build alias allocations from raw flag values, using :func:`route_alias`."""
    buckets: dict[str, float] = {}
    for value, percentage in variant_values:
        name = route_alias(value, fallback=None)
        buckets[name] = buckets.get(name, 0.0) + percentage
    control_name = route_alias(control_value, fallback=default_alias)
    percentages = split_percentages(
        control_value=control_name,
        variant_percentages=buckets,
        default_alias=default_alias,
    )
    return tuple(
        AliasAllocation(alias, percentage, alias == control_name)
        for alias, percentage in sorted(percentages.items())
    )


def split_percentages(
    *,
    control_value: str | None,
    variant_percentages: Mapping[str, float],
    default_alias: str,
) -> dict[str, float]:
    """Map alias to percentage. The control alias receives ``100 - sum(variants)``."""
    buckets: dict[str, float] = {}
    variant_total = 0.0
    for name, percentage in variant_percentages.items():
        share = _round_pct(percentage)
        buckets[name] = _round_pct(buckets.get(name, 0.0) + share)
        variant_total += share
    control_name = control_value if control_value else default_alias
    buckets[control_name] = _round_pct(buckets.get(control_name, 0.0) + _remainder(variant_total))
    return buckets


def format_timestamp(moment: datetime) -> str:
    """Format ``moment`` as UTC ``YYYY-MM-DDTHH:MM:SS.ffffffZ``."""
    utc = moment.astimezone(timezone.utc) if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
    return utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_timestamp(value: str) -> datetime:
    """Parse a Flagsmith webhook timestamp into an aware UTC datetime."""
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as err:
        raise WebhookPayloadError("webhook timestamp is not ISO8601") from err
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def format_pct(value: float) -> str:
    """Render a percentage the way it is stored in a tag."""
    rounded = _round_pct(value)
    if rounded == int(rounded):
        return str(int(rounded))
    text = f"{rounded:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def json_number(value: float) -> int | float:
    """A JSON number with no float noise for whole percentages."""
    rounded = _round_pct(value)
    if rounded == int(rounded):
        return int(rounded)
    return rounded


def split_json(allocations: tuple[AliasAllocation, ...]) -> str:
    """Stable JSON object of alias to percentage for the registered-model tag."""
    payload = {item.alias: json_number(item.percentage) for item in allocations}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _decide_flag(
    event: FlagChangeEvent,
    *,
    flag_key: str,
    environment: str | None,
    default_alias: str,
    record_actor_raw: bool,
) -> Decision:
    state = event.previous_state if event.event_type == FLAG_DELETED else event.new_state
    if state is None or not state.feature_name:
        raise WebhookPayloadError(f"{event.event_type} is missing a feature name")
    if state.feature_name != flag_key:
        return Ignore(_IGNORE_OTHER_FLAG)
    if not _label_matches(environment, state.environment_name, state.environment_id):
        return Ignore(_IGNORE_OTHER_ENVIRONMENT)
    if state.identity_set:
        return Ignore(_IGNORE_NOT_DEFAULT)
    deleted = event.event_type == FLAG_DELETED
    allocations = _allocations(state, default_alias=default_alias, zero=deleted)
    actor_hash = identity_hash(event.changed_by) if event.changed_by else ""
    actor = event.changed_by if record_actor_raw and event.changed_by else actor_hash
    feature_id = state.feature_id if state.feature_id is not None else state.feature_name
    env_id = state.environment_id if state.environment_id is not None else ""
    label = state.environment_name or (
        str(state.environment_id) if state.environment_id is not None else ""
    )
    key = watermark_key(
        environment_id=state.environment_id,
        feature_id=state.feature_id,
        environment_name=state.environment_name,
        feature_name=state.feature_name or flag_key,
    )
    if state.experiment_id is not None:
        return ExperimentRecord(
            experiment_id=state.experiment_id,
            closing=deleted,
            flag_key=flag_key,
            enabled=False if deleted else state.enabled,
            changed_at=event.changed_at,
            timestamp=format_timestamp(event.changed_at),
            change_id=_change_id(
                event.event_type,
                env_id,
                feature_id,
                f"experiment-{state.experiment_id}",
                event.timestamp_raw,
                allocations=allocations,
            ),
            source=event.event_type,
            actor=actor,
            actor_hash=actor_hash,
            environment_label=label,
            allocations=allocations,
            watermark_key=key,
        )
    if state.segment_set:
        return Ignore(_IGNORE_NOT_DEFAULT)
    return AuditRecord(
        flag_key=flag_key,
        enabled=False if deleted else state.enabled,
        changed_at=event.changed_at,
        timestamp=format_timestamp(event.changed_at),
        change_id=_change_id(
            event.event_type, env_id, feature_id, event.timestamp_raw, allocations=allocations
        ),
        source=event.event_type,
        actor=actor,
        actor_hash=actor_hash,
        environment_label=label,
        allocations=allocations,
        environment_id=state.environment_id,
        feature_id=state.feature_id,
        watermark_key=key,
        created=event.event_type == FLAG_UPDATED and event.previous_state is None,
    )


def _change_id(*parts: object, allocations: tuple[AliasAllocation, ...]) -> str:
    """Identity of one flag state.

    The trailing fingerprint is the split. Flagsmith's task reads the latest history
    when it runs, so two different states can share a timestamp. A retry of the same
    body keeps the same id; a different split does not.
    """
    fingerprint = hashlib.sha256(split_json(allocations).encode()).hexdigest()[:12]
    body = ":".join(str(part) for part in parts)
    return f"{body}:{fingerprint}"


def _allocations(
    state: FlagState, *, default_alias: str, zero: bool
) -> tuple[AliasAllocation, ...]:
    control_name = route_alias(state.control_value, fallback=default_alias)
    buckets = _variant_buckets(state)
    if zero:
        buckets.setdefault(control_name, 0.0)
        return tuple(
            AliasAllocation(alias, 0.0, alias == control_name) for alias in sorted(buckets)
        )
    percentages = split_percentages(
        control_value=control_name,
        variant_percentages=buckets,
        default_alias=default_alias,
    )
    return tuple(
        AliasAllocation(alias, percentage, alias == control_name)
        for alias, percentage in sorted(percentages.items())
    )


def _variant_buckets(state: FlagState) -> dict[str, float]:
    buckets: dict[str, float] = {}
    for allocation in state.allocations:
        name = route_alias(allocation.value, fallback=None)
        buckets[name] = buckets.get(name, 0.0) + allocation.percentage
    return buckets


def _label_matches(wanted: str | None, name: str | None, identifier: int | None) -> bool:
    if wanted is None:
        return True
    if name is not None and name == wanted:
        return True
    return identifier is not None and str(identifier) == wanted


def _parse_flag_event(event_type: str, data: Mapping[str, object]) -> FlagChangeEvent:
    changed_by = data.get("changed_by", "")
    if not isinstance(changed_by, str):
        raise WebhookPayloadError("changed_by must be a string")
    timestamp_raw = data.get("timestamp")
    if not isinstance(timestamp_raw, str) or not timestamp_raw.strip():
        raise WebhookPayloadError(f"{event_type} is missing a timestamp")
    new_state = _optional_state(data.get("new_state"), label="new_state")
    previous_state = _optional_state(data.get("previous_state"), label="previous_state")
    if event_type == FLAG_UPDATED and new_state is None:
        raise WebhookPayloadError("FLAG_UPDATED is missing new_state")
    if event_type == FLAG_DELETED and previous_state is None and new_state is None:
        raise WebhookPayloadError("FLAG_DELETED is missing previous_state")
    return FlagChangeEvent(
        event_type=event_type,
        changed_by=changed_by,
        timestamp_raw=timestamp_raw,
        changed_at=parse_timestamp(timestamp_raw),
        new_state=new_state,
        previous_state=previous_state,
    )


def _optional_state(value: object, *, label: str) -> FlagState | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise WebhookPayloadError(f"{label} must be an object")
    return _parse_state(value, label=label)


def _parse_state(value: Mapping[str, object], *, label: str) -> FlagState:
    feature = value.get("feature")
    if not isinstance(feature, dict):
        raise WebhookPayloadError(f"{label}.feature must be an object")
    environment = value.get("environment")
    if environment is None:
        environment = {}
    if not isinstance(environment, dict):
        raise WebhookPayloadError(f"{label}.environment must be an object")
    enabled = value.get("enabled")
    if not isinstance(enabled, bool):
        raise WebhookPayloadError(f"{label}.enabled must be a boolean")
    return FlagState(
        feature_name=_optional_str(feature.get("name"), f"{label}.feature.name"),
        feature_id=_optional_int(feature.get("id"), f"{label}.feature.id"),
        environment_id=_optional_int(environment.get("id"), f"{label}.environment.id"),
        environment_name=_optional_str(environment.get("name"), f"{label}.environment.name"),
        enabled=enabled,
        control_value=_scalar_str(value.get("feature_state_value"), f"{label}.feature_state_value"),
        allocations=_parse_variants(value.get("multivariate_feature_state_values"), label=label),
        identity_set=value.get("identity") is not None
        or _present_text(value.get("identity_identifier")),
        segment_set=value.get("feature_segment") is not None,
        segment_name=_segment_name(value.get("feature_segment"), label),
        experiment_id=_experiment_id(value.get("feature_segment"), label),
    )


def _segment_name(value: object, label: str) -> str | None:
    segment = _segment_object(value, label)
    if segment is None:
        return None
    return _optional_str(segment.get("name"), f"{label}.feature_segment.segment.name")


def _experiment_id(value: object, label: str) -> int | None:
    name = _segment_name(value, label)
    if name is None:
        return None
    return experiment_id_from_segment_name(name)


def _segment_object(value: object, label: str) -> Mapping[str, object] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise WebhookPayloadError(f"{label}.feature_segment must be an object")
    segment = value.get("segment")
    if segment is None:
        return {}
    if not isinstance(segment, dict):
        raise WebhookPayloadError(f"{label}.feature_segment.segment must be an object")
    return segment


def _parse_variants(value: object, *, label: str) -> tuple[VariantAllocation, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise WebhookPayloadError(f"{label}.multivariate_feature_state_values must be a list")
    parsed: list[VariantAllocation] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise WebhookPayloadError(f"{label} variant {index} must be an object")
        option = item.get("multivariate_feature_option")
        if option is None:
            option = {}
        if not isinstance(option, dict):
            raise WebhookPayloadError(f"{label} variant {index} option must be an object")
        parsed.append(
            VariantAllocation(
                option_id=_optional_int(option.get("id"), f"{label} variant {index} option id"),
                value=_scalar_str(option.get("value"), f"{label} variant {index} value"),
                percentage=_percentage(
                    item.get("percentage_allocation"), f"{label} variant {index} percentage"
                ),
            )
        )
    return tuple(parsed)


def _parse_audit_log(data: Mapping[str, object]) -> AuditLogEvent:
    environment = data.get("environment")
    if environment is None:
        environment = {}
    if not isinstance(environment, dict):
        raise WebhookPayloadError("audit log environment must be an object")
    author = data.get("author")
    message = data.get("log", "")
    if not isinstance(message, str):
        raise WebhookPayloadError("audit log message must be a string")
    created = data.get("created_date", "")
    if not isinstance(created, str):
        raise WebhookPayloadError("audit log created_date must be a string")
    related = data.get("related_object_type")
    return AuditLogEvent(
        log_id=_optional_int(data.get("id"), "audit log id"),
        created_raw=created,
        message=message,
        related_object_type=related if isinstance(related, str) else None,
        related_object_id=_optional_int(data.get("related_object_id"), "audit log related id"),
        environment_id=_optional_int(environment.get("id"), "audit log environment id"),
        environment_name=_optional_str(environment.get("name"), "audit log environment name"),
        has_author=isinstance(author, dict) and bool(author.get("email") or author.get("id")),
    )


def _parse_version(data: Mapping[str, object]) -> VersionPublishedEvent:
    feature = data.get("feature")
    if feature is None:
        feature = {}
    if not isinstance(feature, dict):
        raise WebhookPayloadError("version feature must be an object")
    version_id = data.get("uuid")
    return VersionPublishedEvent(
        feature_name=_optional_str(feature.get("name"), "version feature name"),
        feature_id=_optional_int(feature.get("id"), "version feature id"),
        version_id=version_id
        if isinstance(version_id, str)
        else (str(version_id) if version_id is not None else None),
    )


def _optional_str(value: object, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise WebhookPayloadError(f"{label} must be a string")
    return value


def _optional_int(value: object, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise WebhookPayloadError(f"{label} must be an integer")
    return value


def _scalar_str(value: object, label: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    raise WebhookPayloadError(f"{label} must be a scalar")


def _percentage(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WebhookPayloadError(f"{label} must be a number")
    return float(value)


def _present_text(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _remainder(variant_total: float) -> float:
    remainder = 100.0 - variant_total
    if abs(remainder) < 1e-6:
        return 0.0
    return max(0.0, remainder)


def _round_pct(value: float) -> float:
    return round(value, 6)


# Imported by tests that assert the ignore codes stay stable.
IGNORE_OTHER_FLAG = _IGNORE_OTHER_FLAG
IGNORE_OTHER_ENVIRONMENT = _IGNORE_OTHER_ENVIRONMENT
IGNORE_NOT_DEFAULT = _IGNORE_NOT_DEFAULT
IGNORE_AUDIT_LOG = _IGNORE_AUDIT_LOG
IGNORE_SUMMARY = _IGNORE_SUMMARY
IGNORE_UNKNOWN = _IGNORE_UNKNOWN
