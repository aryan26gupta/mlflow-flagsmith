"""MLflow Model Registry implementation of :class:`ModelAuditStore`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from mlflow_flagsmith.errors import RegistryReadError

_MISSING = "RESOURCE_DOES_NOT_EXIST"


class MlflowAuditStore:
    """Reads and writes ``flagsmith.*`` tags through an ``MlflowClient``."""

    def __init__(self, client: MlflowClient | None = None) -> None:
        self._client = client or MlflowClient()

    def get_registered_model_tag(self, model_name: str, key: str) -> str | None:
        model = self._registered_model(model_name)
        tags = getattr(model, "tags", None) or {}
        value = tags.get(key)
        return None if value is None else str(value)

    def set_registered_model_tags(self, model_name: str, tags: Mapping[str, str]) -> None:
        for key, value in tags.items():
            self._write(
                f"set registered-model tag {key!r} on {model_name!r}",
                lambda key=key, value=value: self._client.set_registered_model_tag(
                    model_name, key, value
                ),
            )

    def set_model_version_tags(
        self, model_name: str, version: str, tags: Mapping[str, str]
    ) -> None:
        for key, value in tags.items():
            self._write(
                f"set model-version tag {key!r} on {model_name!r} version {version}",
                lambda key=key, value=value: self._client.set_model_version_tag(
                    model_name, version, key, value
                ),
            )

    def delete_model_version_tag(self, model_name: str, version: str, key: str) -> None:
        try:
            self._client.delete_model_version_tag(model_name, version, key)
        except MlflowException as err:
            if _is_missing(err):
                return
            raise RegistryReadError(
                f"cannot delete tag {key!r} on {model_name!r} version {version}: {err}"
            ) from err

    def resolve_alias(self, model_name: str, alias: str) -> str | None:
        try:
            found = self._client.get_model_version_by_alias(model_name, alias)
        except MlflowException as err:
            if _is_missing(err):
                return None
            raise RegistryReadError(
                f"cannot resolve alias {alias!r} of model {model_name!r}: {err}"
            ) from err
        return str(found.version)

    def _registered_model(self, model_name: str) -> Any:
        try:
            return self._client.get_registered_model(model_name)
        except MlflowException as err:
            raise RegistryReadError(f"cannot read registered model {model_name!r}: {err}") from err

    def _write(self, action: str, operation: Any) -> None:
        try:
            operation()
        except MlflowException as err:
            raise RegistryReadError(f"cannot {action}: {err}") from err


def _is_missing(err: MlflowException) -> bool:
    code = getattr(err, "error_code", None)
    return code == _MISSING or _MISSING in str(err)
