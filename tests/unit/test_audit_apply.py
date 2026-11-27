"""Applying an audit record: ordering, actor hashing, and alias removal."""

from __future__ import annotations

import json
from collections.abc import Mapping

import pytest
from pydantic import SecretStr
from structlog.testing import capture_logs

from mlflow_flagsmith.admin_models import ExperimentCohort
from mlflow_flagsmith.audit import TAG_ACTIVE_VERSIONS, TAG_ALIAS_REMOVED_AT, TAG_CHANGED_BY
from mlflow_flagsmith.audit_apply import WebhookHandler
from mlflow_flagsmith.config import AuditSettings
from mlflow_flagsmith.errors import FlagsmithAdminError, RegistryReadError, WebhookSignatureError
from tests.unit.test_audit import EMAIL, SECRET, _flag_body, _sign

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


def test_unreadable_stored_timestamp_does_not_block() -> None:
    store = FakeStore()
    store.model_tags["flagsmith.last_change_at"] = "not-a-timestamp"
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
    store.model_tags["flagsmith.last_change_at"] = "2022-01-01T00:00:00.000000Z"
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
