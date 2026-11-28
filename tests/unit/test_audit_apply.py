"""Applying an audit record: ordering, actor hashing, and alias removal."""

from __future__ import annotations

import json
from collections.abc import Mapping

import pytest
from pydantic import SecretStr
from structlog.testing import capture_logs

from mlflow_flagsmith.admin_models import EnvironmentDefault, ExperimentCohort
from mlflow_flagsmith.audit import (
    FLAG_DELETED,
    TAG_ACTIVE_VERSIONS,
    TAG_ALIAS_REMOVED_AT,
    TAG_CHANGED_BY,
    last_change_tag,
)
from mlflow_flagsmith.audit_apply import EQUAL_TIMESTAMP_NO_LOOKUP, WebhookHandler
from mlflow_flagsmith.config import AuditSettings
from mlflow_flagsmith.errors import FlagsmithAdminError, RegistryReadError, WebhookSignatureError
from tests.unit.test_audit import EMAIL, FLAG, SECRET, TS, _body, _flag_body, _sign, _state

MODEL = "sentiment-classifier"


class FakeStore:
    def __init__(self, aliases: Mapping[str, str] | None = None) -> None:
        self.aliases = dict(aliases or {"champion": "1", "challenger": "2", "social": "3"})
        self.model_tags: dict[str, str] = {}
        self.version_tags: dict[str, dict[str, str]] = {}
        self.deleted: list[tuple[str, str]] = []
        self.fail_versions: set[str] = set()

    def get_registered_model_tag(self, model_name: str, key: str) -> str | None:
        assert model_name == MODEL
        return self.model_tags.get(key)

    def set_registered_model_tags(self, model_name: str, tags: Mapping[str, str]) -> None:
        self.model_tags.update(tags)

    def set_model_version_tags(
        self, model_name: str, version: str, tags: Mapping[str, str]
    ) -> None:
        if version in self.fail_versions:
            raise RegistryReadError(f"missing version {version}")
        self.version_tags.setdefault(version, {}).update(tags)

    def delete_model_version_tag(self, model_name: str, version: str, key: str) -> None:
        self.deleted.append((version, key))
        self.version_tags.get(version, {}).pop(key, None)

    def resolve_alias(self, model_name: str, alias: str) -> str | None:
        return self.aliases.get(alias)


def _settings(**overrides: object) -> AuditSettings:
    values: dict[str, object] = {
        "flag_key": "sentiment-routing",
        "model_name": MODEL,
        "webhook_secret": SecretStr(SECRET),
        "default_alias": "champion",
    }
    values.update(overrides)
    return AuditSettings(**values)  # type: ignore[arg-type]


def _handle(store: FakeStore, body: bytes, settings: AuditSettings | None = None) -> str:
    handler = WebhookHandler(settings or _settings(), store)
    return handler.handle(body, _sign(body)).outcome


def test_apply_writes_version_and_model_tags_and_hashes_the_actor() -> None:
    store = FakeStore()
    body = _flag_body()
    with capture_logs() as logs:
        outcome = WebhookHandler(_settings(), store).handle(body, _sign(body))
    assert outcome.outcome == "applied"
    assert store.version_tags["1"]["flagsmith.alias"] == "champion"
    assert store.version_tags["1"]["flagsmith.allocation_pct"] == "70"
    assert store.version_tags["2"]["flagsmith.allocation_pct"] == "20"
    assert (
        store.version_tags["1"][TAG_CHANGED_BY] == store.version_tags["1"]["flagsmith.changed_by"]
    )
    assert EMAIL not in store.version_tags["1"][TAG_CHANGED_BY]
    assert EMAIL not in json.dumps(logs)
    split = json.loads(store.model_tags["flagsmith.split"])
    assert split == {"challenger": 20, "champion": 70, "social": 10}
    assert json.loads(store.model_tags[TAG_ACTIVE_VERSIONS]) == ["1", "2", "3"]
    assert store.model_tags["flagsmith.enabled"] == "true"
    assert ("1", TAG_ALIAS_REMOVED_AT) in store.deleted


def test_raw_actor_is_stored_and_still_not_logged() -> None:
    store = FakeStore()
    body = _flag_body()
    settings = _settings(audit_record_actor_raw=True)
    with capture_logs() as logs:
        assert _handle(store, body, settings) == "applied"
    assert store.model_tags[TAG_CHANGED_BY] == EMAIL
    assert EMAIL not in json.dumps(logs)


def test_duplicate_and_stale_do_not_overwrite() -> None:
    store = FakeStore()
    body = _flag_body()
    assert _handle(store, body) == "applied"
    first_change = store.model_tags["flagsmith.change_id"]
    assert _handle(store, body) == "duplicate"
    assert store.model_tags["flagsmith.change_id"] == first_change

    older = json.loads(body)
    older["data"]["timestamp"] = "2020-01-01T00:00:00.000000Z"
    older_body = json.dumps(older).encode()
    assert (
        WebhookHandler(_settings(), store).handle(older_body, _sign(older_body)).outcome == "stale"
    )
    assert store.model_tags["flagsmith.change_id"] == first_change


def test_alias_moved_marks_the_previous_version_removed() -> None:
    store = FakeStore()
    assert _handle(store, _flag_body()) == "applied"
    store.aliases["challenger"] = "9"
    moved = json.loads(_flag_body())
    moved["data"]["timestamp"] = "2021-06-18T08:00:00.000000Z"
    body = json.dumps(moved).encode()
    assert WebhookHandler(_settings(), store).handle(body, _sign(body)).outcome == "applied"
    assert store.version_tags["9"]["flagsmith.alias"] == "challenger"
    assert store.version_tags["2"]["flagsmith.allocation_pct"] == "0"
    assert store.version_tags["2"][TAG_ALIAS_REMOVED_AT].startswith("2021-06-18T08:00:00")
    assert "2" not in json.loads(store.model_tags[TAG_ACTIVE_VERSIONS])
    assert "9" in json.loads(store.model_tags[TAG_ACTIVE_VERSIONS])


def test_missing_removed_version_does_not_block_the_newer_event() -> None:
    store = FakeStore()
    assert _handle(store, _flag_body()) == "applied"
    store.fail_versions.add("2")
    store.aliases.pop("challenger")
    moved = json.loads(_flag_body(variants={"social": 10}))
    moved["data"]["timestamp"] = "2021-06-18T08:00:00.000000Z"
    body = json.dumps(moved).encode()
    assert WebhookHandler(_settings(), store).handle(body, _sign(body)).outcome == "applied"
    assert store.model_tags["flagsmith.last_change_at"].startswith("2021-06-18T08:00:00")
    assert store.model_tags[last_change_tag("7.4")].startswith("2021-06-18T08:00:00")


def test_unreadable_stored_timestamp_does_not_block() -> None:
    store = FakeStore()
    store.model_tags[last_change_tag("7.4")] = "not-a-timestamp"
    assert _handle(store, _flag_body()) == "applied"


def test_corrupt_active_versions_is_treated_as_empty() -> None:
    store = FakeStore()
    store.model_tags[TAG_ACTIVE_VERSIONS] = "not-json"
    assert _handle(store, _flag_body()) == "applied"
    store.model_tags[TAG_ACTIVE_VERSIONS] = "[1]"
    body = json.loads(_flag_body())
    body["data"]["timestamp"] = "2021-06-19T00:00:00.000000Z"
    encoded = json.dumps(body).encode()
    assert WebhookHandler(_settings(), store).handle(encoded, _sign(encoded)).outcome == "applied"


def test_unsigned_warning_and_rejection() -> None:
    store = FakeStore()
    body = _flag_body()
    with pytest.raises(WebhookSignatureError):
        WebhookHandler(_settings(webhook_secret=None), store).handle(body, None)
    with capture_logs() as logs:
        outcome = WebhookHandler(_settings(webhook_secret=None, allow_unsigned=True), store).handle(
            body, None
        )
    assert outcome.outcome == "applied"
    assert any(entry["event"] == "webhook.unsigned" for entry in logs)


def test_ignored_other_flag_does_not_touch_the_registry() -> None:
    store = FakeStore()
    body = _flag_body(name="other")
    outcome = WebhookHandler(_settings(), store).handle(body, _sign(body))
    assert outcome.outcome == "ignored"
    assert outcome.reason == "other_flag"
    assert store.model_tags == {}


class FakeLookup:
    def __init__(
        self, cohorts: tuple[ExperimentCohort, ...] = (), error: Exception | None = None
    ) -> None:
        self.cohorts = cohorts
        self.error = error
        self.calls = 0

    def experiments_for_feature(self, feature_name: str) -> tuple[ExperimentCohort, ...]:
        assert feature_name == "sentiment-routing"
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.cohorts


def _cohort(**overrides: object) -> ExperimentCohort:
    values: dict[str, object] = {
        "experiment_id": 9,
        "name": "sentiment-routing-experiment",
        "feature_name": "sentiment-routing",
        "status": "running",
        "rollout_percentage": 40.0,
        "control_value": "champion",
        "variants": (("challenger", 50.0), ('{"alias": "social"}', 10.0)),
        "ended_at": None,
    }
    values.update(overrides)
    return ExperimentCohort(**values)  # type: ignore[arg-type]


def test_active_experiment_is_tagged_beside_the_control_default() -> None:
    store = FakeStore()
    lookup = FakeLookup((_cohort(),))
    body = _flag_body(variants={"challenger": 0, "social": 0})
    with capture_logs() as logs:
        outcome = WebhookHandler(_settings(), store, lookup).handle(body, _sign(body))
    assert outcome.outcome == "applied"
    assert json.loads(store.model_tags["flagsmith.split"]) == {
        "challenger": 0,
        "champion": 100,
        "social": 0,
    }
    assert json.loads(store.model_tags["flagsmith.experiment.split"]) == {
        "challenger": 50,
        "champion": 40,
        "social": 10,
    }
    assert store.model_tags["flagsmith.experiment.status"] == "running"
    assert store.model_tags["flagsmith.experiment.id"] == "9"
    assert store.model_tags["flagsmith.experiment.rollout_pct"] == "40"
    assert store.model_tags["flagsmith.experiment.ended_at"] == ""
    assert store.version_tags["1"]["flagsmith.allocation_pct"] == "100"
    assert store.version_tags["1"]["flagsmith.experiment.allocation_pct"] == "40"
    assert store.version_tags["2"]["flagsmith.experiment.allocation_pct"] == "50"
    assert '{"alias"' not in json.dumps(store.model_tags)
    assert '{"alias"' not in json.dumps(logs)


def test_lookup_failure_writes_nothing_so_the_delivery_can_retry() -> None:
    store = FakeStore()
    lookup = FakeLookup(error=FlagsmithAdminError("timed out"))
    body = _flag_body()
    with pytest.raises(FlagsmithAdminError):
        WebhookHandler(_settings(), store, lookup).handle(body, _sign(body))
    assert store.model_tags == {}
    assert store.version_tags == {}


def test_duplicate_default_still_records_a_missing_experiment() -> None:
    store = FakeStore()
    body = _flag_body(variants={"challenger": 0, "social": 0})
    assert WebhookHandler(_settings(), store).handle(body, _sign(body)).outcome == "applied"
    assert "flagsmith.experiment.status" not in store.model_tags
    outcome = WebhookHandler(_settings(), store, FakeLookup((_cohort(),))).handle(body, _sign(body))
    assert outcome.outcome == "applied"
    assert store.model_tags["flagsmith.experiment.status"] == "running"
    assert store.version_tags["1"]["flagsmith.allocation_pct"] == "100"


def test_completing_an_experiment_marks_the_cohort_and_rewrites_the_default() -> None:
    store = FakeStore()
    body = _flag_body(variants={"challenger": 0, "social": 0})
    handler = WebhookHandler(_settings(), store, FakeLookup((_cohort(),)))
    assert handler.handle(body, _sign(body)).outcome == "applied"
    completed = _cohort(status="completed", rollout_percentage=None, variants=(), ended_at="t")
    later = json.loads(_flag_body(variants={"challenger": 0, "social": 100}))
    later["data"]["timestamp"] = "2021-06-18T09:00:00.000000Z"
    encoded = json.dumps(later).encode()
    outcome = WebhookHandler(_settings(), store, FakeLookup((completed,))).handle(
        encoded, _sign(encoded)
    )
    assert outcome.outcome == "applied"
    assert store.model_tags["flagsmith.experiment.status"] == "completed"
    assert store.model_tags["flagsmith.experiment.ended_at"].startswith("2021-06-18T09:00:00")
    assert json.loads(store.model_tags["flagsmith.experiment.split"])["challenger"] == 50
    assert store.version_tags["1"]["flagsmith.experiment.allocation_pct"] == "0"
    assert store.version_tags["3"]["flagsmith.allocation_pct"] == "100"
    assert json.loads(store.model_tags["flagsmith.split"])["social"] == 100


def test_stale_delivery_does_not_consult_the_experiment_lookup() -> None:
    store = FakeStore()
    store.model_tags[last_change_tag("7.4")] = "2022-01-01T00:00:00.000000Z"
    lookup = FakeLookup(error=FlagsmithAdminError("should not be called"))
    body = _flag_body()
    outcome = WebhookHandler(_settings(), store, lookup).handle(body, _sign(body))
    assert outcome.outcome == "stale"
    assert lookup.calls == 0


def test_experiment_segment_payload_records_the_cohort_only() -> None:
    store = FakeStore()
    body = _flag_body(
        segment={
            "segment": {"id": 3, "name": "experiment-9-rollout", "description": ""},
            "priority": 2,
        },
        variants={"challenger": 50, "social": 10},
    )
    outcome = WebhookHandler(_settings(), store, FakeLookup((_cohort(),))).handle(body, _sign(body))
    assert outcome.outcome == "applied"
    assert "flagsmith.split" not in store.model_tags
    assert store.model_tags["flagsmith.experiment.rollout_pct"] == "40"
    assert json.loads(store.model_tags["flagsmith.experiment.split"])["social"] == 10


def test_unparsable_value_is_marked_invalid_and_not_logged() -> None:
    store = FakeStore()
    body = _flag_body(variants={"{": 15, "challenger": 20})
    with capture_logs() as logs:
        assert _handle(store, body) == "applied"
    split = json.loads(store.model_tags["flagsmith.split"])
    assert split["invalid"] == 15
    assert split["challenger"] == 20
    assert "{" not in split
    rendered = json.dumps(logs)
    assert "audit.invalid_flag_value" in rendered
    assert rendered.count("{") == rendered.count("}")


def test_unresolved_alias_still_records_the_split() -> None:
    store = FakeStore(aliases={"champion": "1"})
    assert _handle(store, _flag_body()) == "applied"
    assert "challenger" in store.model_tags["flagsmith.split"]
    assert "2" not in store.version_tags


class FakeFlagState:
    def __init__(
        self,
        *,
        enabled: bool = True,
        control: str | None = "champion",
        variants: tuple[tuple[str | None, float], ...] = (("challenger", 5.0), ("social", 5.0)),
        error: Exception | None = None,
    ) -> None:
        self.enabled = enabled
        self.control = control
        self.variants = variants
        self.error = error
        self.calls = 0

    def environment_default(self, feature_name: str) -> EnvironmentDefault:
        assert feature_name == FLAG
        self.calls += 1
        if self.error is not None:
            raise self.error
        return EnvironmentDefault(
            enabled=self.enabled, control_value=self.control, variants=self.variants
        )


def _retimed(body: bytes, timestamp: str, **state_kwargs: object) -> bytes:
    payload = json.loads(body)
    payload["data"]["timestamp"] = timestamp
    if state_kwargs:
        payload["data"]["new_state"] = _state(**state_kwargs)  # type: ignore[arg-type]
    return json.dumps(payload).encode()


def test_equal_timestamp_applies_the_lookup_not_the_payload() -> None:
    store = FakeStore()
    assert _handle(store, _flag_body()) == "applied"
    assert json.loads(store.model_tags["flagsmith.split"])["challenger"] == 20
    # Same timestamp, a different split in the body. The live default is 5/5.
    body = _retimed(_flag_body(), TS, variants={"challenger": 50, "social": 10})
    lookup = FakeFlagState(variants=(("challenger", 5.0), ('{"alias": "social"}', 5.0)))
    with capture_logs() as logs:
        outcome = WebhookHandler(_settings(), store, None, lookup).handle(body, _sign(body))
    assert outcome.outcome == "applied"
    assert lookup.calls == 1
    assert json.loads(store.model_tags["flagsmith.split"]) == {
        "challenger": 5,
        "champion": 90,
        "social": 5,
    }
    assert "50" not in store.model_tags["flagsmith.split"]
    assert '{"alias"' not in json.dumps(store.model_tags)
    assert '{"alias"' not in json.dumps(logs)
    assert store.version_tags["2"]["flagsmith.allocation_pct"] == "5"


def test_equal_timestamp_with_the_same_split_is_a_duplicate() -> None:
    store = FakeStore()
    assert _handle(store, _flag_body()) == "applied"
    first = dict(store.model_tags)
    body = _retimed(_flag_body(), TS, variants={"challenger": 50, "social": 10})
    lookup = FakeFlagState(variants=(("challenger", 20.0), ("social", 10.0)))
    outcome = WebhookHandler(_settings(), store, None, lookup).handle(body, _sign(body))
    assert outcome.outcome == "duplicate"
    assert lookup.calls == 1
    assert store.model_tags == first


def test_equal_timestamp_without_a_lookup_is_ignored() -> None:
    store = FakeStore()
    assert _handle(store, _flag_body()) == "applied"
    first = dict(store.model_tags)
    body = _retimed(_flag_body(), TS, variants={"challenger": 50, "social": 10})
    with capture_logs() as logs:
        outcome = WebhookHandler(_settings(), store).handle(body, _sign(body))
    assert outcome.outcome == "ignored"
    assert outcome.reason == EQUAL_TIMESTAMP_NO_LOOKUP
    assert store.model_tags == first
    assert any(
        entry["event"] == "webhook.equal_timestamp_no_lookup" and entry["log_level"] == "warning"
        for entry in logs
    )


def test_flag_creation_is_the_baseline_and_an_older_creation_is_stale() -> None:
    store = FakeStore()
    created_body = _body(
        "FLAG_UPDATED",
        {"changed_by": EMAIL, "timestamp": TS, "new_state": _state(variants={"challenger": 0})},
    )
    with capture_logs() as logs:
        outcome = WebhookHandler(_settings(), store).handle(created_body, _sign(created_body))
    assert outcome.outcome == "applied"
    assert any(entry.get("created") is True for entry in logs)
    assert store.model_tags[last_change_tag("7.4")].startswith("2021-06-18T07:50:26")
    newer = _retimed(_flag_body(), "2021-06-18T08:00:00.000000Z")
    assert WebhookHandler(_settings(), store).handle(newer, _sign(newer)).outcome == "applied"
    split = store.model_tags["flagsmith.split"]
    older_create = _body(
        "FLAG_UPDATED",
        {
            "changed_by": EMAIL,
            "timestamp": "2021-06-18T07:00:00.000000Z",
            "new_state": _state(variants={"challenger": 0}),
        },
    )
    with capture_logs() as logs:
        stale = WebhookHandler(_settings(), store).handle(older_create, _sign(older_create))
    assert stale.outcome == "stale"
    assert any(entry.get("created") is True for entry in logs)
    assert store.model_tags["flagsmith.split"] == split
    assert store.model_tags[last_change_tag("7.4")].startswith("2021-06-18T08:00:00")


def test_watermarks_are_independent_per_flag_and_environment() -> None:
    store = FakeStore()
    assert _handle(store, _flag_body()) == "applied"
    other = _body(
        "FLAG_UPDATED",
        {
            "changed_by": EMAIL,
            "timestamp": "2021-06-18T09:00:00.000000Z",
            "new_state": _state(name="other-routing", feature_id=8),
            "previous_state": _state(name="other-routing", feature_id=8, enabled=False),
        },
    )
    assert (
        WebhookHandler(_settings(flag_key="other-routing"), store)
        .handle(other, _sign(other))
        .outcome
        == "applied"
    )
    other_env = _body(
        "FLAG_UPDATED",
        {
            "changed_by": EMAIL,
            "timestamp": "2021-06-18T10:00:00.000000Z",
            "new_state": _state(env_id=9, env_name="staging"),
            "previous_state": _state(env_id=9, env_name="staging", enabled=False),
        },
    )
    assert (
        WebhookHandler(_settings(), store).handle(other_env, _sign(other_env)).outcome == "applied"
    )
    assert store.model_tags[last_change_tag("7.4")].startswith("2021-06-18T07:50:26")
    assert store.model_tags[last_change_tag("7.8")].startswith("2021-06-18T09:00:00")
    assert store.model_tags[last_change_tag("9.4")].startswith("2021-06-18T10:00:00")
    older = _retimed(_flag_body(), "2020-01-01T00:00:00.000000Z")
    assert WebhookHandler(_settings(), store).handle(older, _sign(older)).outcome == "stale"
    assert store.model_tags[last_change_tag("7.8")].startswith("2021-06-18T09:00:00")
    assert store.model_tags[last_change_tag("9.4")].startswith("2021-06-18T10:00:00")


def test_names_are_the_watermark_when_ids_are_absent() -> None:
    store = FakeStore()
    body = _flag_body(feature_id=None, env_id=None)
    assert _handle(store, body) == "applied"
    assert last_change_tag(f"production.{FLAG}") in store.model_tags


def test_equal_timestamp_lookup_failure_writes_nothing() -> None:
    store = FakeStore()
    assert _handle(store, _flag_body()) == "applied"
    first = dict(store.model_tags)
    body = _retimed(_flag_body(), TS, variants={"challenger": 50, "social": 10})
    lookup = FakeFlagState(error=FlagsmithAdminError("timed out"))
    with pytest.raises(FlagsmithAdminError, match="timed out"):
        WebhookHandler(_settings(), store, None, lookup).handle(body, _sign(body))
    assert store.model_tags == first


def test_deleted_flag_on_an_equal_timestamp_still_applies_the_body() -> None:
    store = FakeStore()
    assert _handle(store, _flag_body()) == "applied"
    deleted = _body(
        FLAG_DELETED,
        {"changed_by": "", "timestamp": TS, "new_state": None, "previous_state": _state()},
    )
    lookup = FakeFlagState(error=FlagsmithAdminError("should not be called"))
    outcome = WebhookHandler(_settings(), store, None, lookup).handle(deleted, _sign(deleted))
    assert outcome.outcome == "applied"
    assert lookup.calls == 0
    assert store.model_tags["flagsmith.enabled"] == "false"
    assert json.loads(store.model_tags["flagsmith.split"])["champion"] == 0


def test_equal_timestamp_reread_still_records_the_live_cohort() -> None:
    store = FakeStore()
    assert _handle(store, _flag_body()) == "applied"
    body = _retimed(_flag_body(), TS, variants={"challenger": 50, "social": 10})
    outcome = WebhookHandler(
        _settings(),
        store,
        FakeLookup((_cohort(),)),
        FakeFlagState(variants=(("challenger", 0.0), ("social", 0.0))),
    ).handle(body, _sign(body))
    assert outcome.outcome == "applied"
    split = json.loads(store.model_tags["flagsmith.split"])
    assert split == {"challenger": 0, "champion": 100, "social": 0}
    assert store.model_tags["flagsmith.experiment.status"] == "running"
    assert store.model_tags["flagsmith.experiment.rollout_pct"] == "40"
    assert store.model_tags["flagsmith.experiment.last_change_at.7.4"].startswith(
        "2021-06-18T07:50:26"
    )


def test_equal_timestamp_with_an_unchanged_default_still_moves_the_experiment_status() -> None:
    """Starting an experiment keeps the default at 100% control; only the status moves."""
    store = FakeStore()
    control_only = FakeFlagState(variants=(("challenger", 0.0), ("social", 0.0)))
    body = _flag_body(variants={"challenger": 0, "social": 0})
    created = WebhookHandler(
        _settings(), store, FakeLookup((_cohort(status="created"),)), control_only
    ).handle(body, _sign(body))
    assert created.outcome == "applied"
    assert store.model_tags["flagsmith.experiment.status"] == "created"
    default_tags = {
        key: value for key, value in store.model_tags.items() if "experiment" not in key
    }

    # Same timestamp, different body (a late intermediate state), so the live default is read.
    tied = _retimed(_flag_body(), TS, variants={"challenger": 20, "social": 10})
    started = WebhookHandler(
        _settings(), store, FakeLookup((_cohort(status="running"),)), control_only
    ).handle(tied, _sign(tied))
    assert started.outcome == "applied"
    assert store.model_tags["flagsmith.experiment.status"] == "running"
    assert {
        key: value for key, value in store.model_tags.items() if "experiment" not in key
    } == default_tags

    repeat = WebhookHandler(
        _settings(), store, FakeLookup((_cohort(status="running"),)), control_only
    ).handle(tied, _sign(tied))
    assert repeat.outcome == "duplicate"
