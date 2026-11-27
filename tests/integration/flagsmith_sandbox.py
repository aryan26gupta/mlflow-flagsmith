"""Throwaway Flagsmith + MLflow resources for the Phase 3 integration tests.

Each sandbox is a brand-new Flagsmith *organisation* (the local server's free plan allows
one project per organisation) containing one project and one environment, with its own
organisation master API key. Everything is deleted again by deleting the organisation.

Needs a Flagsmith with Experimentation enabled and a user token that may create
organisations: ``FLAGSMITH_LOCAL_ADMIN_TOKEN`` (and optionally ``FLAGSMITH_LOCAL_API_URL``,
default ``http://localhost:8000/api/v1``). The token is only used to bootstrap and tear
down; the commands under test authenticate with the organisation master key.
"""

from __future__ import annotations

import os
import uuid
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import requests
from mlflow import MlflowClient
from mlflow.pyfunc import PythonModel, save_model

DEFAULT_API_URL = "http://localhost:8000/api/v1"
TIMEOUT = 20
ALIASES = {"champion": 1, "challenger": 2, "social": 3}


@dataclass(frozen=True)
class Sandbox:
    api_url: str
    user_token: str
    master_key: str
    org_id: int
    project_id: int
    environment_key: str
    environment_id: int
    suffix: str

    @property
    def sdk_events_url(self) -> str:
        """The SDK ``events_api_url`` for Flagsmith database mode (API base ending ``/api/``)."""
        return self.api_url.removesuffix("/v1") + "/"


def _call(method: str, url: str, headers: dict[str, str], **kwargs: Any) -> requests.Response:
    return requests.request(method, url, headers=headers, timeout=TIMEOUT, **kwargs)


def _created(response: requests.Response) -> dict[str, Any]:
    response.raise_for_status()
    body: dict[str, Any] = response.json()
    return body


def api_url() -> str:
    return os.environ.get("FLAGSMITH_LOCAL_API_URL", DEFAULT_API_URL).rstrip("/")


def require_token() -> str:
    token = os.environ.get("FLAGSMITH_LOCAL_ADMIN_TOKEN")
    if not token:
        pytest.skip(
            "FLAGSMITH_LOCAL_ADMIN_TOKEN is not set (source .flagsmith-local/integration.env)"
        )
    return token


def make_sandbox() -> Iterator[Sandbox]:
    token = require_token()
    base = api_url()
    user = {"Authorization": f"Token {token}"}
    suffix = uuid.uuid4().hex[:8]
    name = f"it-{suffix}"
    org = _created(_call("POST", f"{base}/organisations/", user, json={"name": name}))
    org_id = int(org["id"])
    try:
        key = _created(
            _call(
                "POST",
                f"{base}/organisations/{org_id}/master-api-keys/",
                user,
                json={"name": "it", "is_admin": True},
            )
        )
        master = {"Authorization": f"Api-Key {key['key']}"}
        project = _created(
            _call("POST", f"{base}/projects/", master, json={"name": name, "organisation": org_id})
        )
        environment = _created(
            _call(
                "POST",
                f"{base}/environments/",
                master,
                json={"name": "it-env", "project": project["id"]},
            )
        )
        yield Sandbox(
            api_url=base,
            user_token=token,
            master_key=str(key["key"]),
            org_id=org_id,
            project_id=int(project["id"]),
            environment_key=str(environment["api_key"]),
            environment_id=int(environment["id"]),
            suffix=suffix,
        )
    finally:
        response = _call("DELETE", f"{base}/organisations/{org_id}/", user)
        if response.status_code != 204:
            warnings.warn(
                f"could not delete integration organisation {org_id} ({name}): "
                f"HTTP {response.status_code}",
                stacklevel=2,
            )


class _TinyModel(PythonModel):  # type: ignore[misc]
    def predict(self, context, model_input, params=None):  # type: ignore[no-untyped-def]
        return ["ok" for _ in model_input]


def make_registry(tmp_path: Path, model_name: str) -> str:
    """Create a sqlite MLflow registry with ``model_name`` and the demo aliases.

    Uses an explicit ``MlflowClient`` only (no global tracking-URI mutation). Returns the
    tracking/registry URI.
    """
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment_id = client.create_experiment("it", artifact_location=(tmp_path / "art").as_uri())
    client.create_registered_model(model_name)
    for version in ALIASES.values():
        run = client.create_run(experiment_id)
        local = tmp_path / f"model-{version}"
        save_model(path=str(local), python_model=_TinyModel(), pip_requirements=["mlflow"])
        client.log_artifacts(run.info.run_id, str(local), "model")
        client.create_model_version(
            model_name, source=f"{run.info.artifact_uri}/model", run_id=run.info.run_id
        )
    for alias, version in ALIASES.items():
        client.set_registered_model_alias(model_name, alias, str(version))
    return uri
