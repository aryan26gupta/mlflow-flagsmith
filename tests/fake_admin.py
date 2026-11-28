"""In-memory ``FlagsmithAdminPort`` that mimics the server rules verified on 2.295.2.

It records every call in ``calls`` and can inject failures with ``fail_on``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from mlflow_flagsmith.admin_models import (
    Allocation,
    EnvironmentInfo,
    EnvironmentWebhook,
    Experiment,
    ExperimentMetricRef,
    ExperimentResults,
    Feature,
    FeatureEnvState,
    Metric,
    MvOption,
    NewExperiment,
    ServerInfo,
    WarehouseConnection,
)
from mlflow_flagsmith.errors import (
    FlagsmithAdminError,
    FlagsmithConflictError,
    FlagsmithNotFoundError,
)

DB_CONFIG = {"source": "flagsmith_database"}


class FakeAdmin:
    def __init__(
        self,
        *,
        project_id: int = 1,
        environment_keys: tuple[str, ...] = ("env-key",),
    ) -> None:
        self.project_id = project_id
        self.environments = {
            key: EnvironmentInfo(i + 1, key, f"env-{i + 1}", project_id)
            for i, key in enumerate(environment_keys)
        }
        self.features: dict[int, Feature] = {}
        self.states: dict[tuple[str, int], FeatureEnvState] = {}
        self.warehouses: dict[str, list[WarehouseConnection]] = {k: [] for k in environment_keys}
        self.metrics: dict[str, list[Metric]] = {k: [] for k in environment_keys}
        self.experiments: dict[str, list[Experiment]] = {k: [] for k in environment_keys}
        self.results: dict[tuple[str, int], ExperimentResults | None] = {}
        self.webhooks: dict[str, list[EnvironmentWebhook]] = {k: [] for k in environment_keys}
        self.server_info: ServerInfo = ServerInfo("2.295.2", True, False)
        self.calls: list[str] = []
        self.fail_on: dict[str, Exception] = {}
        self._ids = 100

    def close(self) -> None:
        self.calls.append("close")

    # -- helpers --------------------------------------------------------------

    def _next_id(self) -> int:
        self._ids += 1
        return self._ids

    def _enter(self, name: str) -> None:
        self.calls.append(name)
        if name in self.fail_on:
            raise self.fail_on[name]

    def _env(self, key: str) -> EnvironmentInfo:
        if key not in self.environments:
            raise FlagsmithNotFoundError("no such environment", status_code=404)
        return self.environments[key]

    def seed_feature(
        self,
        name: str = "flag",
        *,
        options: tuple[tuple[str | None, str | None, float], ...] = (),
        control: str = "champion",
        initial: str | None = "champion",
        feature_type: str = "MULTIVARIATE",
        enabled: bool = True,
    ) -> Feature:
        """Create a feature directly. ``options`` are ``(key, value, allocation)`` triples."""
        feature_id = self._next_id()
        built = tuple(
            MvOption(self._next_id(), key, value, "unicode", 0.0) for key, value, _ in options
        )
        feature = Feature(feature_id, name, feature_type, initial, built)
        self.features[feature_id] = feature
        for env_key in self.environments:
            allocations = tuple(
                Allocation(self._next_id(), option.id, pct)
                for option, (_, _, pct) in zip(built, options, strict=True)
            )
            self.states[(env_key, feature_id)] = FeatureEnvState(
                self._next_id(), feature_id, enabled, control, allocations
            )
        return feature

    def feature_by_name(self, name: str) -> Feature:
        return next(f for f in self.features.values() if f.name == name)

    def allocations_by_key(self, feature_name: str, env_key: str = "env-key") -> dict[str, float]:
        feature = self.feature_by_name(feature_name)
        state = self.states[(env_key, feature.id)]
        keys = {o.id: o.key for o in feature.options}
        return {str(keys[a.option_id]): a.percentage for a in state.allocations}

    # -- server ---------------------------------------------------------------

    def get_server_info(self) -> ServerInfo:
        self._enter("get_server_info")
        return self.server_info

    # -- environments ---------------------------------------------------------

    def get_environment(self, environment_key: str) -> EnvironmentInfo:
        self._enter("get_environment")
        return self._env(environment_key)

    def list_environments(self, project_id: int) -> tuple[EnvironmentInfo, ...]:
        self._enter("list_environments")
        return tuple(self.environments.values())

    # -- features -------------------------------------------------------------

    def find_feature(self, project_id: int, name: str) -> Feature | None:
        self._enter("find_feature")
        return next((f for f in self.features.values() if f.name == name), None)

    def get_environment_state(
        self, environment_key: str, feature_id: int
    ) -> FeatureEnvState | None:
        self._enter("get_environment_state")
        return self.states.get((environment_key, feature_id))

    def create_feature(self, project_id: int, name: str, initial_value: str) -> Feature:
        self._enter("create_feature")
        if any(f.name == name for f in self.features.values()):
            raise FlagsmithAdminError("exists", status_code=400)
        feature = Feature(self._next_id(), name, "MULTIVARIATE", initial_value, ())
        self.features[feature.id] = feature
        for env_key in self.environments:
            self.states[(env_key, feature.id)] = FeatureEnvState(
                self._next_id(), feature.id, False, initial_value, ()
            )
        return feature

    def create_option(self, project_id: int, feature_id: int, key: str, value: str) -> MvOption:
        self._enter("create_option")
        feature = self.features[feature_id]
        if key == "control" or any(o.key == key for o in feature.options):
            raise FlagsmithAdminError("bad key", status_code=400)
        option = MvOption(self._next_id(), key, value, "unicode", 0.0)
        self.features[feature_id] = replace(feature, options=(*feature.options, option))
        for env_key in self.environments:
            state = self.states[(env_key, feature_id)]
            allocation = Allocation(self._next_id(), option.id, 0.0)
            self.states[(env_key, feature_id)] = replace(
                state, allocations=(*state.allocations, allocation)
            )
        return option

    def update_option(
        self, project_id: int, feature_id: int, option: MvOption, key: str, value: str
    ) -> MvOption:
        self._enter("update_option")
        feature = self.features[feature_id]
        updated = replace(option, key=key, value=value, option_type="unicode")
        self.features[feature_id] = replace(
            feature, options=tuple(updated if o.id == option.id else o for o in feature.options)
        )
        return updated

    def delete_option(self, project_id: int, feature_id: int, option_id: int) -> None:
        self._enter("delete_option")
        feature = self.features[feature_id]
        self.features[feature_id] = replace(
            feature, options=tuple(o for o in feature.options if o.id != option_id)
        )
        for env_key in self.environments:
            state = self.states[(env_key, feature_id)]
            self.states[(env_key, feature_id)] = replace(
                state,
                allocations=tuple(a for a in state.allocations if a.option_id != option_id),
            )

    def update_environment_state(
        self,
        environment_key: str,
        state: FeatureEnvState,
        *,
        enabled: bool,
        percentages: Mapping[int, float],
    ) -> FeatureEnvState:
        self._enter("update_environment_state")
        allocations = tuple(
            replace(a, percentage=percentages.get(a.option_id, a.percentage))
            for a in state.allocations
        )
        if sum(a.percentage for a in allocations) > 100:
            raise FlagsmithAdminError("exceeds 100%", status_code=400)
        updated = replace(state, enabled=enabled, allocations=allocations)
        self.states[(environment_key, state.feature_id)] = updated
        return updated

    # -- warehouses -----------------------------------------------------------

    def list_warehouses(self, environment_key: str) -> tuple[WarehouseConnection, ...]:
        self._enter("list_warehouses")
        self._env(environment_key)
        return tuple(self.warehouses[environment_key])

    def seed_warehouse(
        self,
        environment_key: str = "env-key",
        *,
        warehouse_type: str = "postgres",
        config: Mapping[str, Any] | None = DB_CONFIG,
        status: str = "connected",
        status_detail: str | None = None,
    ) -> WarehouseConnection:
        connection = WarehouseConnection(
            self._next_id(),
            warehouse_type,
            status,
            status_detail,
            "Flagsmith",
            None if config is None else dict(config),
        )
        self.warehouses[environment_key].append(connection)
        return connection

    @staticmethod
    def _verified(connection: WarehouseConnection) -> WarehouseConnection:
        if connection.warehouse_type == "postgres" and connection.config == DB_CONFIG:
            return replace(connection, status="connected", status_detail=None)
        return replace(connection, status="errored", status_detail="cannot connect")

    def create_warehouse(
        self,
        environment_key: str,
        warehouse_type: str,
        config: Mapping[str, Any],
        name: str,
    ) -> WarehouseConnection:
        self._enter("create_warehouse")
        if self.warehouses[environment_key]:
            raise FlagsmithConflictError("already has a connection", status_code=409)
        connection = self._verified(
            WarehouseConnection(
                self._next_id(), warehouse_type, "created", None, name, dict(config)
            )
        )
        self.warehouses[environment_key].append(connection)
        return connection

    def update_warehouse(
        self,
        environment_key: str,
        connection_id: int,
        warehouse_type: str,
        config: Mapping[str, Any],
    ) -> WarehouseConnection:
        self._enter("update_warehouse")
        items = self.warehouses[environment_key]
        index = next(i for i, c in enumerate(items) if c.id == connection_id)
        items[index] = self._verified(
            replace(items[index], warehouse_type=warehouse_type, config=dict(config))
        )
        return items[index]

    def test_warehouse(self, environment_key: str, connection_id: int) -> WarehouseConnection:
        self._enter("test_warehouse")
        items = self.warehouses[environment_key]
        index = next(i for i, c in enumerate(items) if c.id == connection_id)
        connection = items[index]
        if connection.warehouse_type == "flagsmith":
            items[index] = replace(connection, status="pending_connection")
        else:
            items[index] = self._verified(connection)
        return items[index]

    # -- metrics and experiments ----------------------------------------------

    def list_metrics(self, environment_key: str) -> tuple[Metric, ...]:
        self._enter("list_metrics")
        return tuple(self.metrics[environment_key])

    def create_metric(
        self, environment_key: str, name: str, event: str, aggregation: str, direction: str
    ) -> Metric:
        self._enter("create_metric")
        metric = Metric(self._next_id(), name, aggregation, direction, event)
        self.metrics[environment_key].append(metric)
        return metric

    def list_experiments(self, environment_key: str) -> tuple[Experiment, ...]:
        self._enter("list_experiments")
        return tuple(self.experiments[environment_key])

    def seed_experiment(
        self, feature: Feature, status: str, environment_key: str = "env-key", name: str = "exp"
    ) -> Experiment:
        experiment = Experiment(
            self._next_id(),
            name,
            feature.id,
            feature.name,
            status,
            (),
            None,
            None,
            None,
            environment_key,
        )
        self.experiments[environment_key].append(experiment)
        return experiment

    def create_experiment(self, environment_key: str, spec: NewExperiment) -> Experiment:
        self._enter("create_experiment")
        if any(
            e.feature_id == spec.feature_id and e.status != "completed"
            for e in self.experiments[environment_key]
        ):
            raise FlagsmithConflictError("active experiment exists", status_code=409)
        names = {m.id: m.name for m in self.metrics[environment_key]}
        experiment = Experiment(
            self._next_id(),
            spec.name,
            spec.feature_id,
            self.features[spec.feature_id].name,
            "created",
            tuple(
                ExperimentMetricRef(m.metric_id, names.get(m.metric_id, ""), m.expected_direction)
                for m in spec.metrics
            ),
            environment_key=environment_key,
        )
        self.experiments[environment_key].append(experiment)
        self.last_new_experiment = spec
        return experiment

    def _transition(
        self, environment_key: str, experiment_id: int, allowed: set[str], to: str
    ) -> Experiment:
        items = self.experiments[environment_key]
        index = next(i for i, e in enumerate(items) if e.id == experiment_id)
        if items[index].status not in allowed:
            raise FlagsmithAdminError("Unable to transition experiment status.", status_code=400)
        items[index] = replace(items[index], status=to)
        return items[index]

    def start_experiment(self, environment_key: str, experiment_id: int) -> Experiment:
        self._enter("start_experiment")
        return self._transition(environment_key, experiment_id, {"created", "paused"}, "running")

    def complete_experiment(
        self,
        environment_key: str,
        experiment_id: int,
        decision: str,
        variant_option_id: int | None,
    ) -> Experiment:
        self._enter("complete_experiment")
        self.last_decision = (decision, variant_option_id)
        return self._transition(environment_key, experiment_id, {"running", "paused"}, "completed")

    def get_experiment_results(
        self, environment_key: str, experiment_id: int
    ) -> ExperimentResults | None:
        self._enter("get_experiment_results")
        return self.results.get((environment_key, experiment_id))

    def list_environment_webhooks(self, environment_key: str) -> tuple[EnvironmentWebhook, ...]:
        self._enter("list_environment_webhooks")
        self._env(environment_key)
        return tuple(self.webhooks[environment_key])

    def create_environment_webhook(
        self, environment_key: str, url: str, secret: str, *, enabled: bool = True
    ) -> EnvironmentWebhook:
        self._enter("create_environment_webhook")
        self._env(environment_key)
        hook = EnvironmentWebhook(self._next_id(), url, enabled, secret)
        self.webhooks[environment_key].append(hook)
        return hook

    def update_environment_webhook(
        self,
        environment_key: str,
        webhook_id: int,
        url: str,
        secret: str,
        *,
        enabled: bool = True,
    ) -> EnvironmentWebhook:
        self._enter("update_environment_webhook")
        self._env(environment_key)
        items = self.webhooks[environment_key]
        index = next(i for i, hook in enumerate(items) if hook.id == webhook_id)
        items[index] = EnvironmentWebhook(webhook_id, url, enabled, secret)
        return items[index]


class FakeRegistryReader:
    def __init__(self, aliases: Mapping[str, str] | Exception) -> None:
        self.aliases = aliases

    def read_aliases(self, model_name: str) -> Mapping[str, str]:
        if isinstance(self.aliases, Exception):
            raise self.aliases
        return dict(self.aliases)
