"""Applying an audit record: ordering, actor hashing, and alias removal."""

from __future__ import annotations

import json
from collections.abc import Mapping

import pytest
from pydantic import SecretStr
from structlog.testing import capture_logs

from mlflow_flagsmith.audit import TAG_ACTIVE_VERSIONS, TAG_ALIAS_REMOVED_AT, TAG_CHANGED_BY
from mlflow_flagsmith.audit_apply import WebhookHandler
from mlflow_flagsmith.config import AuditSettings
from mlflow_flagsmith.errors import RegistryReadError, WebhookSignatureError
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


def test_unresolved_alias_still_records_the_split() -> None:
    store = FakeStore(aliases={"champion": "1"})
    assert _handle(store, _flag_body()) == "applied"
    assert "challenger" in store.model_tags["flagsmith.split"]
    assert "2" not in store.version_tags
