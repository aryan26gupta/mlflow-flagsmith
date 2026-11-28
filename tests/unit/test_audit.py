"""Table-driven tests for signature checks, payload parsing and audit records."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from mlflow_flagsmith.audit import (
    FLAG_DELETED,
    FLAG_UPDATED,
    INVALID_ALIAS,
    AuditRecord,
    ExperimentRecord,
    FlagChangeEvent,
    Ignore,
    decide,
    delivery_disposition,
    format_pct,
    last_change_tag,
    parse_webhook,
    split_percentages,
    verify_signature,
    watermark_key,
)
from mlflow_flagsmith.errors import WebhookPayloadError, WebhookSignatureError
from mlflow_flagsmith.identity import identity_hash

SECRET = "whsec-test"  # noqa: S105  (fake webhook secret)
EMAIL = "operator@example.com"
TS = "2021-06-18T07:50:26.595298Z"
FLAG = "sentiment-routing"


def _sign(body: bytes, secret: str = SECRET, algorithm: str = "sha256") -> str:
    digest = hashlib.sha256 if algorithm == "sha256" else hashlib.sha1
    return hmac.new(secret.encode(), body, digest).hexdigest()


def _state(
    *,
    name: str = FLAG,
    enabled: bool = True,
    control: str | None = "champion",
    variants: dict[str, float] | None = None,
    identity: int | None = None,
    segment: dict[str, Any] | None = None,
    env_name: str = "production",
    env_id: int | None = 7,
    feature_id: int | None = 4,
) -> dict[str, Any]:
    feature: dict[str, Any] = {
        "name": name,
        "created_date": TS,
        "default_enabled": False,
        "description": None,
        "initial_value": "champion",
        "project": {"id": 1, "name": "p"},
        "type": "MULTIVARIATE",
    }
    if feature_id is not None:
        feature["id"] = feature_id
    environment: dict[str, Any] = {"name": env_name}
    if env_id is not None:
        environment["id"] = env_id
    return {
        "feature": feature,
        "environment": environment,
        "identity": identity,
        "identity_identifier": None,
        "feature_segment": segment,
        "enabled": enabled,
        "feature_state_value": control,
        "multivariate_feature_state_values": [
            {
                "id": index + 1,
                "multivariate_feature_option": {"id": 10 + index, "value": key},
                "percentage_allocation": pct,
            }
            for index, (key, pct) in enumerate(
                (variants or {"challenger": 20, "social": 10}).items()
            )
        ],
    }


def _body(event_type: str, data: dict[str, Any]) -> bytes:
    return json.dumps({"event_type": event_type, "data": data}).encode()


def _flag_body(**state_kwargs: Any) -> bytes:
    data = {
        "changed_by": EMAIL,
        "timestamp": TS,
        "new_state": _state(**state_kwargs),
        "previous_state": _state(enabled=False),
    }
    return _body(FLAG_UPDATED, data)


def _record(body: bytes | None = None, **decide_kwargs: Any) -> AuditRecord:
    event = parse_webhook(body or _flag_body())
    decision = decide(
        event,
        flag_key=FLAG,
        environment=None,
        default_alias="champion",
        record_actor_raw=False,
        **decide_kwargs,
    )
    assert isinstance(decision, AuditRecord)
    return decision


@pytest.mark.parametrize(
    ("header", "secret", "allow_unsigned", "unsigned"),
    [
        ("valid", SECRET, False, False),
        ("VALID_UPPER", SECRET, False, False),
        ("valid", SECRET, True, False),
    ],
)
def test_valid_signatures(header: str, secret: str, allow_unsigned: bool, unsigned: bool) -> None:
    body = _flag_body()
    signature = _sign(body, secret)
    if header == "VALID_UPPER":
        signature = signature.upper()
    assert verify_signature(body, signature, secret, allow_unsigned=allow_unsigned) is unsigned


@pytest.mark.parametrize(
    ("header_kind", "secret", "allow_unsigned", "match"),
    [
        ("missing", SECRET, False, "missing"),
        ("missing", SECRET, True, "missing"),
        ("wrong", SECRET, False, "invalid"),
        ("sha1", SECRET, False, "invalid"),
        ("prefixed", SECRET, False, "invalid"),
        ("base64", SECRET, False, "invalid"),
        ("present", None, True, "cannot be verified"),
        ("present", None, False, "cannot be verified"),
        ("missing", None, False, "rejected"),
    ],
)
def test_rejected_signatures(
    header_kind: str, secret: str | None, allow_unsigned: bool, match: str
) -> None:
    body = b'{"event_type":"FLAG_UPDATED","data":{}}'
    header: str | None
    if header_kind == "missing":
        header = None
    elif header_kind == "wrong":
        header = _sign(body, "other-secret")
    elif header_kind == "sha1":
        header = _sign(body, secret or "", algorithm="sha1")
    elif header_kind == "prefixed":
        header = "sha256=" + _sign(body, secret or "")
    elif header_kind == "base64":
        header = "dG90YWxseS1ub3QtaGV4"
    else:
        header = _sign(body, secret or SECRET)
    with pytest.raises(WebhookSignatureError, match=match):
        verify_signature(body, header, secret, allow_unsigned=allow_unsigned)


def test_unsigned_is_allowed_only_when_configured() -> None:
    body = b"{}"
    assert verify_signature(body, None, None, allow_unsigned=True) is True
    assert verify_signature(body, "   ", None, allow_unsigned=True) is True


def test_signature_covers_the_raw_body_not_a_reencoding() -> None:
    body = b'{"b":1,"a":2}'
    reencoded = json.dumps(json.loads(body), sort_keys=True).encode()
    signature = _sign(body)
    assert verify_signature(body, signature, SECRET, allow_unsigned=False) is False
    with pytest.raises(WebhookSignatureError):
        verify_signature(reencoded, signature, SECRET, allow_unsigned=False)


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (b"\xff", "UTF-8"),
        (b"not-json", "JSON"),
        (b"[1, 2]", "object"),
        (b"{}", "event_type"),
        (b'{"event_type": 1, "data": {}}', "event_type"),
        (b'{"event_type": "FLAG_UPDATED", "data": []}', "data"),
        (
            b'{"event_type": "FLAG_UPDATED", "data": {"changed_by": 1, "timestamp": "t"}}',
            "changed_by",
        ),
        (
            b'{"event_type": "FLAG_UPDATED", "data": {"changed_by": "", "timestamp": ""}}',
            "timestamp",
        ),
        (
            json.dumps(
                {
                    "event_type": FLAG_UPDATED,
                    "data": {"changed_by": "", "timestamp": TS, "new_state": None},
                }
            ).encode(),
            "new_state",
        ),
        (
            json.dumps(
                {
                    "event_type": FLAG_UPDATED,
                    "data": {
                        "changed_by": "",
                        "timestamp": "not-a-date",
                        "new_state": _state(),
                    },
                }
            ).encode(),
            "timestamp",
        ),
        (
            json.dumps(
                {
                    "event_type": FLAG_UPDATED,
                    "data": {
                        "changed_by": "",
                        "timestamp": TS,
                        "new_state": {**_state(), "enabled": "yes"},
                    },
                }
            ).encode(),
            "enabled",
        ),
    ],
)
def test_malformed_payloads(body: bytes, match: str) -> None:
    with pytest.raises(WebhookPayloadError, match=match):
        parse_webhook(body)


def test_flag_updated_multivariate_split_and_actor_hash() -> None:
    record = _record()
    assert record.enabled is True
    assert record.source == FLAG_UPDATED
    assert record.actor == identity_hash(EMAIL)
    assert record.actor_hash == record.actor
    assert EMAIL not in repr(record)
    by_alias = {item.alias: item.percentage for item in record.allocations}
    assert by_alias == {"challenger": 20, "champion": 70, "social": 10}
    control = next(item for item in record.allocations if item.is_control)
    assert control.alias == "champion"
    assert record.environment_label == "production"
    assert record.change_id.startswith(f"{FLAG_UPDATED}:7:4:{TS}:")
    assert len(record.change_id.rsplit(":", 1)[-1]) == 12
    assert record.changed_at == datetime(2021, 6, 18, 7, 50, 26, 595298, tzinfo=timezone.utc)


def test_disabled_flag_keeps_allocations() -> None:
    record = _record(_flag_body(enabled=False))
    assert record.enabled is False
    assert {item.alias: item.percentage for item in record.allocations}["champion"] == 70


def test_control_remainder_clamps_at_zero_and_blank_control_uses_default() -> None:
    assert split_percentages(
        control_value="champion",
        variant_percentages={"challenger": 80, "social": 30},
        default_alias="champion",
    ) == {"challenger": 80, "social": 30, "champion": 0}
    assert split_percentages(
        control_value=None, variant_percentages={"challenger": 25}, default_alias="champion"
    ) == {"challenger": 25, "champion": 75}


def test_raw_actor_is_opt_in_and_absent_from_repr() -> None:
    event = parse_webhook(_flag_body())
    raw = decide(
        event, flag_key=FLAG, environment=None, default_alias="champion", record_actor_raw=True
    )
    assert isinstance(raw, AuditRecord)
    assert raw.actor == EMAIL
    assert raw.actor_hash == identity_hash(EMAIL)
    assert EMAIL not in repr(event)
    assert isinstance(event, FlagChangeEvent)


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"name": "other-flag"}, "other_flag"),
        ({"env_name": "staging"}, "other_environment"),
        ({"identity": 9}, "not_environment_default"),
        ({"segment": {"segment": {"id": 1, "name": "rollout"}}}, "not_environment_default"),
    ],
)
def test_ignored_flag_events(kwargs: dict[str, Any], reason: str) -> None:
    environment = "production" if kwargs.get("env_name") else None
    event = parse_webhook(_flag_body(**kwargs))
    decision = decide(
        event,
        flag_key=FLAG,
        environment=environment,
        default_alias="champion",
        record_actor_raw=False,
    )
    assert isinstance(decision, Ignore)
    assert decision.reason == reason


@pytest.mark.parametrize(
    ("control", "variants", "expected"),
    [
        (
            "champion",
            {"challenger": 20, "social": 10},
            {"champion": 70, "challenger": 20, "social": 10},
        ),
        (
            '{"alias": "champion"}',
            {'{"alias": "social", "min_confidence": 0.2}': 10, "challenger": 20},
            {"champion": 70, "challenger": 20, "social": 10},
        ),
        ("champion", {"{": 15}, {"champion": 85, INVALID_ALIAS: 15}),
        ("champion", {"[1, 2]": 15}, {"champion": 85, INVALID_ALIAS: 15}),
        ('{"nope": true}', {"challenger": 20}, {INVALID_ALIAS: 80, "challenger": 20}),
        ("", {"challenger": 25}, {"champion": 75, "challenger": 25}),
    ],
)
def test_flag_values_use_the_router_parser(
    control: str, variants: dict[str, float], expected: dict[str, float]
) -> None:
    record = _record(_flag_body(control=control or None, variants=variants))
    assert {item.alias: item.percentage for item in record.allocations} == expected
    assert INVALID_ALIAS == "invalid"
    raw = json.dumps(variants)
    assert record.change_id.count("{") == 0
    assert raw not in record.change_id


def test_experiment_segment_is_recorded_and_other_segments_stay_ignored() -> None:
    body = _flag_body(
        segment={
            "segment": {"id": 3, "name": "experiment-9-rollout", "description": ""},
            "priority": 1,
        }
    )
    decision = decide(
        parse_webhook(body),
        flag_key=FLAG,
        environment=None,
        default_alias="champion",
        record_actor_raw=False,
    )
    assert isinstance(decision, ExperimentRecord)
    assert decision.experiment_id == 9 and decision.closing is False
    assert {item.alias: item.percentage for item in decision.allocations}["challenger"] == 20
    other = decide(
        parse_webhook(_flag_body(segment={"segment": {"id": 1, "name": "beta-users"}})),
        flag_key=FLAG,
        environment=None,
        default_alias="champion",
        record_actor_raw=False,
    )
    assert isinstance(other, Ignore) and other.reason == "not_environment_default"


def test_environment_filter_accepts_name_or_numeric_id() -> None:
    event = parse_webhook(_flag_body())
    for environment in ("production", "7"):
        decision = decide(
            event,
            flag_key=FLAG,
            environment=environment,
            default_alias="champion",
            record_actor_raw=False,
        )
        assert isinstance(decision, AuditRecord)
    ignored = decide(
        event,
        flag_key=FLAG,
        environment="ser.client-key",
        default_alias="champion",
        record_actor_raw=False,
    )
    assert isinstance(ignored, Ignore)
    assert ignored.reason == "other_environment"


def test_flag_deleted_zeros_allocations() -> None:
    body = _body(
        FLAG_DELETED,
        {"changed_by": "", "timestamp": TS, "new_state": None, "previous_state": _state()},
    )
    record = _record(body)
    assert record.enabled is False
    assert record.source == FLAG_DELETED
    assert record.actor == ""
    assert {item.percentage for item in record.allocations} == {0.0}


def test_audit_log_and_version_events_are_ignored() -> None:
    audit = _body(
        "AUDIT_LOG_CREATED",
        {
            "id": 3,
            "created_date": TS,
            "log": "Experiment 'sentiment-routing-experiment' running",
            "author": {"id": 1, "email": EMAIL, "first_name": "A", "last_name": "B"},
            "environment": {"id": 7, "name": "production"},
            "project": {"id": 1, "name": "p"},
            "related_object_id": 8,
            "related_object_type": "EXPERIMENT",
        },
    )
    version = _body(
        "NEW_VERSION_PUBLISHED",
        {
            "uuid": "abc",
            "feature": {"id": 4, "name": FLAG},
            "published_by": {"id": 1, "email": EMAIL},
            "feature_states": [],
        },
    )
    unknown = _body("SOMETHING_ELSE", {"feature": FLAG})
    other_version = _body(
        "NEW_VERSION_PUBLISHED",
        {"uuid": "abc", "feature": {"id": 9, "name": "other"}, "published_by": None},
    )
    cases = [
        (audit, "audit_log"),
        (version, "summary_event"),
        (unknown, "unknown_event"),
        (other_version, "other_flag"),
    ]
    for body, reason in cases:
        event = parse_webhook(body)
        assert EMAIL not in repr(event)
        decision = decide(
            event, flag_key=FLAG, environment=None, default_alias="champion", record_actor_raw=False
        )
        assert isinstance(decision, Ignore)
        assert decision.reason == reason


def test_audit_log_environment_filter() -> None:
    body = _body(
        "AUDIT_LOG_CREATED",
        {
            "id": 1,
            "created_date": TS,
            "log": "x",
            "author": None,
            "environment": {"id": 2, "name": "dev"},
        },
    )
    decision = decide(
        parse_webhook(body),
        flag_key=FLAG,
        environment="production",
        default_alias="champion",
        record_actor_raw=False,
    )
    assert isinstance(decision, Ignore)
    assert decision.reason == "other_environment"


def test_watermark_key_prefers_ids() -> None:
    assert (
        watermark_key(
            environment_id=7,
            feature_id=4,
            environment_name="production",
            feature_name=FLAG,
        )
        == "7.4"
    )
    assert (
        watermark_key(
            environment_id=None,
            feature_id=None,
            environment_name="production",
            feature_name=FLAG,
        )
        == f"production.{FLAG}"
    )
    assert (
        watermark_key(
            environment_id=7,
            feature_id=None,
            environment_name="production",
            feature_name=FLAG,
        )
        == f"7.{FLAG}"
    )
    assert last_change_tag("7.4") == "flagsmith.last_change_at.7.4"


@pytest.mark.parametrize(
    ("stored_offset_s", "same_change_id", "source", "expected"),
    [
        (0, True, FLAG_UPDATED, "duplicate"),
        (60, False, FLAG_UPDATED, "stale"),
        (0, False, FLAG_UPDATED, "equal"),
        (0, False, FLAG_DELETED, "apply"),
        (-60, False, FLAG_UPDATED, "apply"),
    ],
)
def test_delivery_order(
    stored_offset_s: int, same_change_id: bool, source: str, expected: str
) -> None:
    record = _record()
    if source == FLAG_DELETED:
        record = AuditRecord(
            flag_key=record.flag_key,
            enabled=False,
            changed_at=record.changed_at,
            timestamp=record.timestamp,
            change_id="deleted",
            source=FLAG_DELETED,
            actor=record.actor,
            actor_hash=record.actor_hash,
            environment_label=record.environment_label,
            allocations=record.allocations,
            environment_id=record.environment_id,
            feature_id=record.feature_id,
            watermark_key=record.watermark_key,
            created=False,
        )
    stored_at = record.changed_at + timedelta(seconds=stored_offset_s)
    stored_id = record.change_id if same_change_id else "other"
    assert delivery_disposition(record, stored_change_id=stored_id, stored_at=stored_at) == expected


def test_delivery_with_no_watermark_is_applied() -> None:
    assert delivery_disposition(_record(), stored_change_id=None, stored_at=None) == "apply"


def test_format_pct() -> None:
    assert format_pct(20) == "20"
    assert format_pct(20.5) == "20.5"
    assert format_pct(100.0000004) == "100"
