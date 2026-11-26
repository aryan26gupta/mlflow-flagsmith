from __future__ import annotations

from unittest import mock
from unittest.mock import create_autospec

import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from mlflow_flagsmith.adapters.mlflow_registry import MlflowModelRegistry
from mlflow_flagsmith.errors import AliasNotFoundError, ModelLoadError


def test_resolve_alias_returns_version_string() -> None:
    client = create_autospec(MlflowClient, instance=True)
    client.get_model_version_by_alias.return_value = mock.Mock(version=3)
    assert MlflowModelRegistry(client).resolve_alias("m", "champion") == "3"
    client.get_model_version_by_alias.assert_called_once_with("m", "champion")


def test_resolve_alias_wraps_mlflow_error() -> None:
    client = create_autospec(MlflowClient, instance=True)
    client.get_model_version_by_alias.side_effect = MlflowException("RESOURCE_DOES_NOT_EXIST")
    with pytest.raises(AliasNotFoundError, match="champion") as excinfo:
        MlflowModelRegistry(client).resolve_alias("m", "champion")
    assert isinstance(excinfo.value.__cause__, MlflowException)


def test_load_uses_models_uri() -> None:
    with mock.patch("mlflow.pyfunc.load_model") as load_model:
        model = MlflowModelRegistry(create_autospec(MlflowClient, instance=True)).load("m", "2")
    load_model.assert_called_once_with("models:/m/2")
    assert model is load_model.return_value


@pytest.mark.parametrize("error", [MlflowException("boom"), OSError("disk"), ValueError("bad")])
def test_load_wraps_errors(error: Exception) -> None:
    with (
        mock.patch("mlflow.pyfunc.load_model", side_effect=error),
        pytest.raises(ModelLoadError, match="models:/m/2") as excinfo,
    ):
        MlflowModelRegistry(create_autospec(MlflowClient, instance=True)).load("m", "2")
    assert excinfo.value.__cause__ is error


def test_default_client_is_created_lazily_from_mlflow() -> None:
    with mock.patch("mlflow_flagsmith.adapters.mlflow_registry.MlflowClient") as constructor:
        MlflowModelRegistry()
    constructor.assert_called_once_with()


def test_read_aliases_returns_alias_version_strings() -> None:
    from mlflow_flagsmith.adapters.mlflow_registry import MlflowAliasReader

    client = create_autospec(MlflowClient, instance=True)
    client.get_registered_model.return_value = mock.Mock(aliases={"champion": 1, "social": "3"})
    assert MlflowAliasReader(client).read_aliases("m") == {"champion": "1", "social": "3"}
    client.get_registered_model.assert_called_once_with("m")


def test_read_aliases_wraps_mlflow_error() -> None:
    from mlflow_flagsmith.adapters.mlflow_registry import MlflowAliasReader
    from mlflow_flagsmith.errors import RegistryReadError

    client = create_autospec(MlflowClient, instance=True)
    client.get_registered_model.side_effect = MlflowException("RESOURCE_DOES_NOT_EXIST")
    with pytest.raises(RegistryReadError, match="'m'"):
        MlflowAliasReader(client).read_aliases("m")
