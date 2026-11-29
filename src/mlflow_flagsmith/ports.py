"""Interfaces the router depends on, so it can be tested without network or MLflow."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from mlflow_flagsmith.admin_models import (
    EnvironmentDefault,
    EnvironmentInfo,
    EnvironmentWebhook,
    Experiment,
    ExperimentCohort,
    ExperimentResults,
    Feature,
    FeatureEnvState,
    Metric,
    MvOption,
    NewExperiment,
    ServerInfo,
    WarehouseConnection,
)

TraitValue = str | int | float | bool | None

ConversionValue = str | int | float | bool
"""Value of a conversion event; matches what ``Flagsmith.track_event`` accepts."""

MetadataValue = str | int | float | bool
"""A scalar JSON value. Metadata is kept flat on purpose: it is stored as text in the
results warehouse, has a small size cap server-side, and nested structures would make
every sink (Flagsmith today, others later) decide how to flatten them."""


@dataclass(frozen=True)
class FlagDecision:
    """The outcome of evaluating a flag for one identity."""

    enabled: bool
    value: object
    variant_key: str | None
    in_experiment: bool
    experiment_id: int | None = None


class FlagEvaluator(Protocol):
    """Evaluates a feature flag for an identity."""

    def evaluate(
        self,
        flag_key: str,
        identifier: str,
        traits: Mapping[str, TraitValue] | None,
    ) -> FlagDecision:
        """Return the flag decision for ``identifier``."""
        ...


class ExposureRecorder(Protocol):
    """Records that an identity was actually served a variant of an experiment."""

    def record_exposure(
        self,
        flag_key: str,
        identifier: str,
        variant_key: str,
        experiment_id: int,
        traits: Mapping[str, TraitValue] | None,
    ) -> None:
        """Record one exposure."""
        ...


class FlagUsageRecorder(Protocol):
    """Counts flag evaluations for Flagsmith's usage analytics.

    Called on the request path, so implementations must not do I/O or raise.
    """

    def record(self, flag_key: str) -> None:
        """Count one evaluation of ``flag_key``."""
        ...


class ConversionRecorder(Protocol):
    """Records an outcome (conversion) event for an identity.

    Implementations may raise; ``ConversionTracker`` is responsible for keeping
    failures out of the serving path.
    """

    def record_conversion(
        self,
        event: str,
        identifier: str,
        value: ConversionValue | None,
        metadata: Mapping[str, MetadataValue] | None,
    ) -> None:
        """Record one conversion event."""
        ...


class Predictor(Protocol):
    """A loaded model."""

    def predict(self, data: Any) -> Any:
        """Run inference."""
        ...


class ModelRegistry(Protocol):
    """Resolves aliases to versions and loads model versions."""

    def resolve_alias(self, model_name: str, alias: str) -> str:
        """Return the version string the alias currently points at."""
        ...

    def load(self, model_name: str, version: str) -> Predictor:
        """Load a model version."""
        ...


class RegistryAliasReader(Protocol):
    """Reads the aliases of a registered model."""

    def read_aliases(self, model_name: str) -> Mapping[str, str]:
        """Return ``{alias: version}`` for every alias of ``model_name``."""
        ...


class FlagsmithAdminPort(Protocol):
    """The slice of the Flagsmith Admin API that Phase 3 commands use.

    Every method raises ``FlagsmithAdminError`` (or a subclass) on failure.
    ``environment_key`` is the client-side environment key used in admin URLs.
    """

    def close(self) -> None:
        """Release any underlying connection resources."""
        ...

    def get_server_info(self) -> ServerInfo:
        """Return the server's version and capabilities from ``<host>/version/``.

        Raises ``FlagsmithAdminError`` if the endpoint is unreachable or not understood.
        """
        ...

    def get_environment(self, environment_key: str) -> EnvironmentInfo:
        """Return the environment; raises ``FlagsmithNotFoundError`` if unknown."""
        ...

    def list_environments(self, project_id: int) -> tuple[EnvironmentInfo, ...]:
        """Return every environment of a project."""
        ...

    def find_feature(self, project_id: int, name: str) -> Feature | None:
        """Return the feature named exactly ``name``, or ``None``."""
        ...

    def get_environment_state(
        self, environment_key: str, feature_id: int
    ) -> FeatureEnvState | None:
        """Return the environment-default feature state, or ``None``."""
        ...

    def create_feature(self, project_id: int, name: str, initial_value: str) -> Feature:
        """Create a MULTIVARIATE feature whose control value is ``initial_value``."""
        ...

    def create_option(self, project_id: int, feature_id: int, key: str, value: str) -> MvOption:
        """Create a multivariate option with a 0% default allocation."""
        ...

    def update_option(
        self, project_id: int, feature_id: int, option: MvOption, key: str, value: str
    ) -> MvOption:
        """Set the key and string value of an existing option."""
        ...

    def delete_option(self, project_id: int, feature_id: int, option_id: int) -> None:
        """Delete an option (and its allocations in every environment)."""
        ...

    def update_environment_state(
        self,
        environment_key: str,
        state: FeatureEnvState,
        *,
        enabled: bool,
        percentages: Mapping[int, float],
    ) -> FeatureEnvState:
        """Write ``enabled`` and ``{option_id: percent}`` allocations for the environment."""
        ...

    def list_warehouses(self, environment_key: str) -> tuple[WarehouseConnection, ...]:
        """Return the environment's warehouse connections."""
        ...

    def create_warehouse(
        self,
        environment_key: str,
        warehouse_type: str,
        config: Mapping[str, Any],
        name: str,
    ) -> WarehouseConnection:
        """Create a warehouse connection."""
        ...

    def update_warehouse(
        self,
        environment_key: str,
        connection_id: int,
        warehouse_type: str,
        config: Mapping[str, Any],
    ) -> WarehouseConnection:
        """Change a connection's type and config (the server re-verifies it)."""
        ...

    def test_warehouse(self, environment_key: str, connection_id: int) -> WarehouseConnection:
        """Ask the server to verify the connection and return its new status."""
        ...

    def list_metrics(self, environment_key: str) -> tuple[Metric, ...]:
        """Return every experiment metric of the environment."""
        ...

    def create_metric(
        self,
        environment_key: str,
        name: str,
        event: str,
        aggregation: str,
        direction: str,
    ) -> Metric:
        """Create a metric over warehouse event ``event``."""
        ...

    def list_experiments(self, environment_key: str) -> tuple[Experiment, ...]:
        """Return every experiment of the environment (all statuses)."""
        ...

    def create_experiment(self, environment_key: str, spec: NewExperiment) -> Experiment:
        """Create an experiment in status ``created``."""
        ...

    def start_experiment(self, environment_key: str, experiment_id: int) -> Experiment:
        """Move ``created``/``paused`` to ``running``."""
        ...

    def complete_experiment(
        self,
        environment_key: str,
        experiment_id: int,
        decision: str,
        variant_option_id: int | None,
    ) -> Experiment:
        """Complete the experiment with a rollout decision (control, variant, disable)."""
        ...

    def get_experiment_results(
        self, environment_key: str, experiment_id: int
    ) -> ExperimentResults | None:
        """Return cached results, or ``None`` when the server has not computed any."""
        ...

    def list_environment_webhooks(self, environment_key: str) -> tuple[EnvironmentWebhook, ...]:
        """Return the environment's webhooks. ``secret`` is populated when the API sends it."""
        ...

    def create_environment_webhook(
        self, environment_key: str, url: str, secret: str, *, enabled: bool = True
    ) -> EnvironmentWebhook:
        """Create an environment webhook. ``secret`` may be empty (unsigned deliveries)."""
        ...

    def update_environment_webhook(
        self,
        environment_key: str,
        webhook_id: int,
        url: str,
        secret: str,
        *,
        enabled: bool = True,
    ) -> EnvironmentWebhook:
        """Replace an environment webhook's URL, secret and enabled flag."""
        ...


class ModelAuditStore(Protocol):
    """Reads and writes the MLflow tags that record a Flagsmith flag change.

    ``resolve_alias`` returns ``None`` when the alias is not on the model, and raises
    ``RegistryReadError`` when the registered model itself cannot be read. Tag writes
    raise ``RegistryReadError`` on failure. Tag values are strings.
    """

    def get_registered_model_tag(self, model_name: str, key: str) -> str | None:
        """Return one registered-model tag, or ``None`` when it is unset."""
        ...

    def set_registered_model_tags(self, model_name: str, tags: Mapping[str, str]) -> None:
        """Set registered-model tags. Existing tags not mentioned are left alone."""
        ...

    def set_model_version_tags(
        self, model_name: str, version: str, tags: Mapping[str, str]
    ) -> None:
        """Set tags on one model version."""
        ...

    def delete_model_version_tag(self, model_name: str, version: str, key: str) -> None:
        """Remove one model-version tag. Missing tags are not an error."""
        ...

    def resolve_alias(self, model_name: str, alias: str) -> str | None:
        """Return the version ``alias`` points at, or ``None`` if the alias is absent."""
        ...


class ExperimentLookup(Protocol):
    """Reads experiments for one feature so a flag webhook can record the cohort.

    The environment webhook on Flagsmith 2.295.2 does not carry the experiment segment
    override (see ``docs/flagsmith-webhooks.md``). Implementations raise
    ``FlagsmithAdminError`` when the admin API cannot be reached, so the webhook
    answers 500 and Flagsmith retries. A feature with no experiments returns an empty
    tuple.
    """

    def experiments_for_feature(self, feature_name: str) -> tuple[ExperimentCohort, ...]:
        """Return every experiment on ``feature_name``, active ones with their rollout."""
        ...


class FlagStateLookup(Protocol):
    """Reads the current environment-default feature state.

    An equal ``data.timestamp`` does not prove the payload body is the latest split:
    Flagsmith's timestamp is the feature-state history date, and weight-only edits do
    not advance it. The handler re-reads through this port instead of trusting that
    body. Implementations raise ``FlagsmithAdminError`` when the admin API cannot be
    read, so the webhook answers 500 and Flagsmith retries.
    """

    def environment_default(self, feature_name: str) -> EnvironmentDefault:
        """Return the environment-default state of ``feature_name``.

        Raises:
            FlagsmithAdminError: the feature or its environment-default state could
                not be read.
        """
        ...
