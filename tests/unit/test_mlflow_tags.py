"""Model-tag writes against a fake MLflow client and a real sqlite registry."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from pydantic import SecretStr

from mlflow_flagsmith.adapters.mlflow_tags import MlflowAuditStore
from mlflow_flagsmith.audit import TAG_ALIAS_REMOVED_AT, TAG_ALLOCATION_PCT, TAG_SPLIT
from mlflow_flagsmith.audit_apply import WebhookHandler
from mlflow_flagsmith.config import AuditSettings
from mlflow_flagsmith.errors import RegistryReadError
from tests.unit.test_audit import SECRET, _flag_body, _sign

MODEL = "sentiment-classifier"


def _missing(message: str = "gone") -> MlflowException:
    return MlflowException(message, error_code=RESOURCE_DOES_NOT_EXIST)


def test_resolve_and_delete_treat_missing_resources_as_absent() -> None:
    client = mock.Mock()
    client.get_model_version_by_alias.side_effect = _missing()
    client.delete_model_version_tag.side_effect = _missing()
    store = MlflowAuditStore(client)
    assert store.resolve_alias(MODEL, "challenger") is None
    store.delete_model_version_tag(MODEL, "1", TAG_ALIAS_REMOVED_AT)


def test_registry_errors_are_wrapped() -> None:
    client = mock.Mock()
    client.get_registered_model.side_effect = MlflowException("boom")
    client.get_model_version_by_alias.side_effect = MlflowException("boom")
    client.set_model_version_tag.side_effect = MlflowException("boom")
    client.delete_model_version_tag.side_effect = MlflowException("boom")
    store = MlflowAuditStore(client)
    with pytest.raises(RegistryReadError, match="cannot read"):
        store.get_registered_model_tag(MODEL, "flagsmith.flag_key")
    with pytest.raises(RegistryReadError, match="cannot resolve"):
        store.resolve_alias(MODEL, "champion")
    with pytest.raises(RegistryReadError, match="cannot set"):
        store.set_model_version_tags(MODEL, "1", {"flagsmith.enabled": "true"})
    with pytest.raises(RegistryReadError, match="cannot delete"):
        store.delete_model_version_tag(MODEL, "1", "flagsmith.enabled")


def test_sqlite_registry_records_the_split_and_a_removed_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("DO_NOT_TRACK", "true")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    client.create_registered_model(MODEL)
    versions: dict[str, str] = {}
    for alias in ("champion", "challenger", "social"):
        created = client.create_model_version(MODEL, source=f"file://{tmp_path / alias}")
        versions[alias] = created.version
        client.set_registered_model_alias(MODEL, alias, created.version)

    store = MlflowAuditStore(client)
    settings = AuditSettings(
        flag_key="sentiment-routing",
        model_name=MODEL,
        webhook_secret=SecretStr(SECRET),
    )
    body = _flag_body()
    assert WebhookHandler(settings, store).handle(body, _sign(body)).outcome == "applied"

    champion = client.get_model_version(MODEL, versions["champion"])
    assert champion.tags[TAG_ALLOCATION_PCT] == "70"
    assert champion.tags["flagsmith.alias"] == "champion"
    assert champion.tags["flagsmith.changed_by"] != "operator@example.com"
    model = client.get_registered_model(MODEL)
    assert '"champion":70' in model.tags[TAG_SPLIT]

    client.set_registered_model_alias(MODEL, "challenger", versions["social"])
    moved = body.replace(
        b"2021-06-18T07:50:26.595298Z",
        b"2021-06-18T09:00:00.000000Z",
    )
    assert WebhookHandler(settings, store).handle(moved, _sign(moved)).outcome == "applied"
    removed = client.get_model_version(MODEL, versions["challenger"])
    assert removed.tags[TAG_ALLOCATION_PCT] == "0"
    assert TAG_ALIAS_REMOVED_AT in removed.tags
    kept = client.get_model_version(MODEL, versions["social"])
    assert "challenger" in kept.tags["flagsmith.alias"]
    assert "social" in kept.tags["flagsmith.alias"]
