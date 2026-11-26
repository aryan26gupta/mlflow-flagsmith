"""MLflow Model Registry implementation of the ``ModelRegistry`` port."""

from __future__ import annotations

import mlflow.pyfunc
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from mlflow_flagsmith.errors import AliasNotFoundError, ModelLoadError
from mlflow_flagsmith.ports import Predictor


class MlflowModelRegistry:
    """Resolves registered-model aliases and loads pyfunc models."""

    def __init__(self, client: MlflowClient | None = None) -> None:
        self._client = client or MlflowClient()

    def resolve_alias(self, model_name: str, alias: str) -> str:
        """Return the version ``alias`` of ``model_name`` points at."""
        try:
            return str(self._client.get_model_version_by_alias(model_name, alias).version)
        except MlflowException as err:
            raise AliasNotFoundError(
                f"cannot resolve alias {alias!r} of model {model_name!r}: {err}"
            ) from err

    def load(self, model_name: str, version: str) -> Predictor:
        """Load ``model_name`` at ``version`` as a pyfunc model."""
        uri = f"models:/{model_name}/{version}"
        try:
            model: Predictor = mlflow.pyfunc.load_model(uri)
        except Exception as err:
            raise ModelLoadError(f"cannot load {uri}: {err}") from err
        return model
