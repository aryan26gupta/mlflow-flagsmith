"""Typed client for the slice of the Flagsmith Admin API that Phase 3 uses.

Every endpoint, payload and response field here was verified against a live Flagsmith
2.295.2; see ``docs/flagsmith-admin-api.md``. Credentials are sent in the
``Authorization`` header only and are scrubbed from every error message and log line.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit

import requests
import structlog
from pydantic import SecretStr

from mlflow_flagsmith.admin_models import (
    MULTIVARIATE,
    STRING_OPTION_TYPE,
    Allocation,
    EnvironmentDefault,
    EnvironmentInfo,
    EnvironmentWebhook,
    Experiment,
    ExperimentCohort,
    ExperimentMetricRef,
    ExperimentResults,
    Feature,
    FeatureEnvState,
    Metric,
    MetricResultSummary,
    MvOption,
    NewExperiment,
    ServerInfo,
    WarehouseConnection,
)
from mlflow_flagsmith.config import AdminSettings
from mlflow_flagsmith.errors import (
    ConfigurationError,
    FlagsmithAdminError,
    FlagsmithAuthError,
    FlagsmithConflictError,
    FlagsmithNotFoundError,
)

AuthScheme = Literal["api-key", "token"]
_HEADER_SCHEMES: Mapping[AuthScheme, str] = {"api-key": "Api-Key", "token": "Token"}
_MAX_DETAIL_CHARS = 300
_MAX_PAGES = 1000

T = TypeVar("T")


@dataclass(frozen=True)
class AdminCredential:
    """An ``Authorization`` header value: scheme plus a secret that never prints."""

    scheme: AuthScheme
    secret: SecretStr

    def header_value(self) -> str:
        """Return the full header value (the only place the secret is revealed)."""
        return f"{_HEADER_SCHEMES[self.scheme]} {self.secret.get_secret_value()}"


def credential_from_settings(settings: AdminSettings, scheme: AuthScheme) -> AdminCredential:
    """Pick the master key (``api-key``) or the user token (``token``) from ``settings``."""
    if scheme == "api-key":
        return AdminCredential("api-key", settings.admin_api_key)
    if settings.admin_user_token is None:
        raise ConfigurationError(
            "--auth token requires MLFLOW_FLAGSMITH_ADMIN_USER_TOKEN to be set"
        )
    return AdminCredential("token", settings.admin_user_token)


class FlagsmithAdminClient:
    """``FlagsmithAdminPort`` over ``requests``.

    The session is injectable so tests can substitute a fake; the client never mutates
    its headers. Every call passes ``timeout``.
    """

    def __init__(
        self,
        base_url: str,
        credential: AdminCredential,
        *,
        timeout_seconds: float = 10,
        session: requests.Session | None = None,
        logger: structlog.stdlib.BoundLogger | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        parts = urlsplit(self._base_url)
        self._host_root = f"{parts.scheme}://{parts.netloc}"
        self._credential = credential
        self._timeout = timeout_seconds
        self._session = session or requests.Session()
        self._owns_session = session is None
        self._log = logger or structlog.get_logger(__name__)

    @classmethod
    def from_settings(
        cls,
        settings: AdminSettings,
        scheme: AuthScheme = "api-key",
        *,
        session: requests.Session | None = None,
    ) -> FlagsmithAdminClient:
        """Build a client for ``settings`` using the chosen credential."""
        return cls(
            settings.admin_api_url,
            credential_from_settings(settings, scheme),
            timeout_seconds=settings.admin_timeout_seconds,
            session=session,
        )

    def close(self) -> None:
        """Close the session if this client created it."""
        if self._owns_session:
            self._session.close()

    # -- server -------------------------------------------------------------------

    def get_server_info(self) -> ServerInfo:
        """Read ``<host>/version/``. It lives at the host root, outside ``/api/v1``."""
        body = self._request("GET", "/version/", root=True)
        _require(isinstance(body, dict), "version response is not an object")
        return _parse_server_info(body)

    # -- environments -------------------------------------------------------------

    def get_environment(self, environment_key: str) -> EnvironmentInfo:
        return _parse_environment(self._request("GET", f"/environments/{environment_key}/"))

    def list_environments(self, project_id: int) -> tuple[EnvironmentInfo, ...]:
        body = self._request("GET", f"/projects/{project_id}/environments/")
        return tuple(_parse_environment(item) for item in _as_list(body))

    # -- features -----------------------------------------------------------------

    def find_feature(self, project_id: int, name: str) -> Feature | None:
        for item in self._paginate(f"/projects/{project_id}/features/", {"search": name}):
            if item.get("name") == name:
                return _parse_feature(item)
        return None

    def get_environment_state(
        self, environment_key: str, feature_id: int
    ) -> FeatureEnvState | None:
        items = self._paginate(
            f"/environments/{environment_key}/featurestates/", {"feature": feature_id}
        )
        for item in items:
            if item.get("identity") is None and item.get("feature_segment") is None:
                return _parse_env_state(item)
        return None

    def create_feature(self, project_id: int, name: str, initial_value: str) -> Feature:
        body = self._request(
            "POST",
            f"/projects/{project_id}/features/",
            json={"name": name, "type": MULTIVARIATE, "initial_value": initial_value},
        )
        return _parse_feature(body)

    def create_option(self, project_id: int, feature_id: int, key: str, value: str) -> MvOption:
        body = self._request(
            "POST",
            f"/projects/{project_id}/features/{feature_id}/mv-options/",
            json={
                "feature": feature_id,
                "type": STRING_OPTION_TYPE,
                "string_value": value,
                "key": key,
                "default_percentage_allocation": 0,
            },
        )
        return _parse_option(body)

    def update_option(
        self, project_id: int, feature_id: int, option: MvOption, key: str, value: str
    ) -> MvOption:
        # PUT with the full body: a PATCH without default_percentage_allocation is a
        # server 500 on 2.295.2.
        body = self._request(
            "PUT",
            f"/projects/{project_id}/features/{feature_id}/mv-options/{option.id}/",
            json={
                "feature": feature_id,
                "type": STRING_OPTION_TYPE,
                "string_value": value,
                "key": key,
                "default_percentage_allocation": option.default_percentage_allocation,
            },
        )
        return _parse_option(body)

    def delete_option(self, project_id: int, feature_id: int, option_id: int) -> None:
        self._request(
            "DELETE", f"/projects/{project_id}/features/{feature_id}/mv-options/{option_id}/"
        )

    def update_environment_state(
        self,
        environment_key: str,
        state: FeatureEnvState,
        *,
        enabled: bool,
        percentages: Mapping[int, float],
    ) -> FeatureEnvState:
        # PUT, not PATCH: PATCH returns 200 but silently ignores the nested allocations.
        # Nested items must carry their own ``id`` or the server would create duplicates.
        values = [
            {
                "id": allocation.state_value_id,
                "multivariate_feature_option": allocation.option_id,
                "percentage_allocation": percentages.get(
                    allocation.option_id, allocation.percentage
                ),
            }
            for allocation in state.allocations
        ]
        self._request(
            "PUT",
            f"/environments/{environment_key}/featurestates/{state.id}/",
            json={
                "feature": state.feature_id,
                "enabled": enabled,
                "feature_state_value": state.control_value,
                "multivariate_feature_state_values": values,
            },
        )
        refreshed = self.get_environment_state(environment_key, state.feature_id)
        if refreshed is None:
            raise FlagsmithAdminError(
                "feature state vanished after update", method="PUT", path="featurestates"
            )
        return refreshed

    # -- warehouses ---------------------------------------------------------------

    def list_warehouses(self, environment_key: str) -> tuple[WarehouseConnection, ...]:
        body = self._request(
            "GET",
            f"/environments/{environment_key}/warehouse-connections/",
            params={"exclude_event_stats": "true"},
        )
        return tuple(_parse_warehouse(item) for item in _as_list(body))

    def create_warehouse(
        self,
        environment_key: str,
        warehouse_type: str,
        config: Mapping[str, Any],
        name: str,
    ) -> WarehouseConnection:
        body = self._request(
            "POST",
            f"/environments/{environment_key}/warehouse-connections/",
            json={"warehouse_type": warehouse_type, "config": dict(config), "name": name},
        )
        return _parse_warehouse(body)

    def update_warehouse(
        self,
        environment_key: str,
        connection_id: int,
        warehouse_type: str,
        config: Mapping[str, Any],
    ) -> WarehouseConnection:
        body = self._request(
            "PATCH",
            f"/environments/{environment_key}/warehouse-connections/{connection_id}/",
            json={"warehouse_type": warehouse_type, "config": dict(config)},
        )
        return _parse_warehouse(body)

    def test_warehouse(self, environment_key: str, connection_id: int) -> WarehouseConnection:
        body = self._request(
            "POST",
            f"/environments/{environment_key}/warehouse-connections/{connection_id}"
            "/test-warehouse-connection/",
        )
        return _parse_warehouse(body)

    # -- metrics and experiments --------------------------------------------------

    def list_metrics(self, environment_key: str) -> tuple[Metric, ...]:
        items = self._paginate(f"/environments/{environment_key}/experiment-metrics/")
        return tuple(_parse_metric(item) for item in items)

    def create_metric(
        self,
        environment_key: str,
        name: str,
        event: str,
        aggregation: str,
        direction: str,
    ) -> Metric:
        body = self._request(
            "POST",
            f"/environments/{environment_key}/experiment-metrics/",
            json={
                "name": name,
                "aggregation": aggregation,
                "direction": direction,
                "definition": {"version": 1, "event": event},
            },
        )
        return _parse_metric(body)

    def list_experiments(self, environment_key: str) -> tuple[Experiment, ...]:
        items = self._paginate(f"/environments/{environment_key}/experiments/")
        return tuple(_parse_experiment(item, environment_key) for item in items)

    def create_experiment(self, environment_key: str, spec: NewExperiment) -> Experiment:
        body = self._request(
            "POST",
            f"/environments/{environment_key}/experiments/",
            json={
                "feature": spec.feature_id,
                "name": spec.name,
                "hypothesis": spec.hypothesis,
                "metrics": [
                    {"metric": m.metric_id, "expected_direction": m.expected_direction}
                    for m in spec.metrics
                ],
                "experiment_rollout": {
                    "enabled": True,
                    "rollout_percentage": spec.rollout_percentage,
                    "feature_state_value": {"type": "string", "value": spec.control_value},
                    "multivariate_feature_state_values": [
                        {"multivariate_feature_option": option_id, "percentage_allocation": pct}
                        for option_id, pct in spec.allocations.items()
                    ],
                },
            },
        )
        return _parse_experiment(body, environment_key)

    def start_experiment(self, environment_key: str, experiment_id: int) -> Experiment:
        body = self._request(
            "POST", f"/environments/{environment_key}/experiments/{experiment_id}/start/"
        )
        return _parse_experiment(body, environment_key)

    def complete_experiment(
        self,
        environment_key: str,
        experiment_id: int,
        decision: str,
        variant_option_id: int | None,
    ) -> Experiment:
        payload: dict[str, Any] = {"rollout_decision": decision}
        if variant_option_id is not None:
            payload["rollout_variant"] = variant_option_id
        body = self._request(
            "POST",
            f"/environments/{environment_key}/experiments/{experiment_id}/complete/",
            json=payload,
        )
        return _parse_experiment(body, environment_key)

    def get_experiment_results(
        self, environment_key: str, experiment_id: int
    ) -> ExperimentResults | None:
        body = self._request(
            "GET", f"/environments/{environment_key}/experiments/{experiment_id}/results/"
        )
        return _parse_results(body)

    def get_experiment_cohort(self, environment_key: str, experiment_id: int) -> ExperimentCohort:
        """Read one experiment, including ``experiment_rollout`` from the detail endpoint.

        The list endpoint omits the rollout. Detail is what carries the cohort weights
        and the enrolled percentage.
        """
        body = self._request("GET", f"/environments/{environment_key}/experiments/{experiment_id}/")
        return _parse_cohort(body, environment_key)

    # -- webhooks -----------------------------------------------------------------

    def list_environment_webhooks(self, environment_key: str) -> tuple[EnvironmentWebhook, ...]:
        body = self._request("GET", f"/environments/{environment_key}/webhooks/")
        return tuple(_parse_webhook(item) for item in _as_list(body))

    def create_environment_webhook(
        self, environment_key: str, url: str, secret: str, *, enabled: bool = True
    ) -> EnvironmentWebhook:
        body = self._request_hiding(
            secret,
            "POST",
            f"/environments/{environment_key}/webhooks/",
            json={"url": url, "secret": secret, "enabled": enabled},
        )
        return _parse_webhook(body)

    def update_environment_webhook(
        self,
        environment_key: str,
        webhook_id: int,
        url: str,
        secret: str,
        *,
        enabled: bool = True,
    ) -> EnvironmentWebhook:
        # PUT with the full body: the same preference as feature states on this server.
        body = self._request_hiding(
            secret,
            "PUT",
            f"/environments/{environment_key}/webhooks/{webhook_id}/",
            json={"url": url, "secret": secret, "enabled": enabled},
        )
        return _parse_webhook(body)

    def _request_hiding(
        self, secret: str, method: str, path: str, *, json: Mapping[str, Any]
    ) -> Any:
        try:
            return self._request(method, path, json=json)
        except FlagsmithAdminError as err:
            if secret and secret in str(err):
                message = str(err).replace(secret, "***")
                raise err.__class__(
                    message, status_code=err.status_code, method=err.method, path=err.path
                ) from err
            raise

    # -- transport ----------------------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        root: bool = False,
    ) -> Any:
        url = f"{self._host_root if root else self._base_url}{path}"
        try:
            response = self._session.request(
                method,
                url,
                json=json,
                params=params,
                headers={"Authorization": self._credential.header_value()},
                timeout=self._timeout,
            )
        except requests.RequestException as err:
            self._log.warning(
                "admin_api.transport_error", method=method, path=path, error_type=type(err).__name__
            )
            raise FlagsmithAdminError(
                f"{method} {path} failed: {type(err).__name__}", method=method, path=path
            ) from err
        if response.status_code >= 400:
            raise self._error_for(response, method, path)
        self._log.debug("admin_api.ok", method=method, path=path, status=response.status_code)
        if response.status_code == 204 or not response.content:
            return None
        try:
            return response.json()
        except ValueError as err:
            raise FlagsmithAdminError(
                f"{method} {path} returned a non-JSON body",
                status_code=response.status_code,
                method=method,
                path=path,
            ) from err

    def _error_for(
        self, response: requests.Response, method: str, path: str
    ) -> FlagsmithAdminError:
        status = response.status_code
        detail = self._redact(_error_detail(response))
        self._log.warning("admin_api.error", method=method, path=path, status=status)
        message = f"{method} {path} -> HTTP {status}: {detail}"
        kwargs: dict[str, Any] = {"status_code": status, "method": method, "path": path}
        if status in (401, 403):
            return FlagsmithAuthError(message, **kwargs)
        if status == 404:
            return FlagsmithNotFoundError(message, **kwargs)
        if status == 409:
            return FlagsmithConflictError(message, **kwargs)
        return FlagsmithAdminError(message, **kwargs)

    def _redact(self, text: str) -> str:
        secret = self._credential.secret.get_secret_value()
        return text.replace(secret, "***") if secret else text

    def _paginate(
        self, path: str, params: Mapping[str, Any] | None = None
    ) -> Iterator[Mapping[str, Any]]:
        """Yield items from a ``{count, next, results}`` endpoint, page by page."""
        for page in range(1, _MAX_PAGES + 1):
            body = self._request("GET", path, params={**(params or {}), "page": page})
            if isinstance(body, list):
                yield from body
                return
            _require(isinstance(body, dict), "paginated response is not an object")
            yield from body.get("results") or []
            if not body.get("next"):
                return
        raise FlagsmithAdminError(f"GET {path}: more than {_MAX_PAGES} pages", path=path)


# -- response parsing -------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FlagsmithAdminError(f"unexpected Admin API response: {message}")


def _parsed(parser: Callable[[Mapping[str, Any]], T], item: Any, what: str) -> T:
    _require(isinstance(item, dict), f"{what} is not an object")
    try:
        return parser(item)
    except (KeyError, TypeError, ValueError) as err:
        raise FlagsmithAdminError(
            f"unexpected Admin API response: bad {what} ({type(err).__name__}: {err})"
        ) from err


def _parse_server_info(body: Mapping[str, Any]) -> ServerInfo:
    version = body.get("image_tag")
    enabled = body.get("experimentation_enabled")
    saas = body.get("is_saas")
    return ServerInfo(
        version=version if isinstance(version, str) else None,
        experimentation_enabled=enabled if isinstance(enabled, bool) else None,
        is_saas=saas if isinstance(saas, bool) else None,
    )


def _as_list(body: Any) -> list[Any]:
    if isinstance(body, dict) and isinstance(body.get("results"), list):
        return list(body["results"])
    _require(isinstance(body, list), "expected a list")
    return list(body)


def _error_detail(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return f"{len(response.content)}-byte non-JSON body"
    if isinstance(body, dict) and "detail" in body:
        return str(body["detail"])[:_MAX_DETAIL_CHARS]
    return str(body)[:_MAX_DETAIL_CHARS]


def _parse_environment(item: Any) -> EnvironmentInfo:
    return _parsed(
        lambda d: EnvironmentInfo(
            id=int(d["id"]),
            api_key=str(d["api_key"]),
            name=str(d["name"]),
            project_id=int(d["project"]),
        ),
        item,
        "environment",
    )


def _parse_option(item: Any) -> MvOption:
    def build(d: Mapping[str, Any]) -> MvOption:
        key = d.get("key")
        value = d.get("string_value")
        return MvOption(
            id=int(d["id"]),
            key=None if key is None else str(key),
            value=None if value is None else str(value),
            option_type=str(d["type"]),
            default_percentage_allocation=float(d.get("default_percentage_allocation", 0)),
        )

    return _parsed(build, item, "multivariate option")


def _parse_feature(item: Any) -> Feature:
    def build(d: Mapping[str, Any]) -> Feature:
        initial = d.get("initial_value")
        return Feature(
            id=int(d["id"]),
            name=str(d["name"]),
            type=str(d["type"]),
            initial_value=None if initial is None else str(initial),
            options=tuple(_parse_option(o) for o in d.get("multivariate_options") or []),
        )

    return _parsed(build, item, "feature")


def _parse_env_state(item: Any) -> FeatureEnvState:
    def build(d: Mapping[str, Any]) -> FeatureEnvState:
        value = d.get("feature_state_value")
        return FeatureEnvState(
            id=int(d["id"]),
            feature_id=int(d["feature"]),
            enabled=bool(d["enabled"]),
            control_value=None if value is None else str(value),
            allocations=tuple(
                Allocation(
                    state_value_id=int(a["id"]),
                    option_id=int(a["multivariate_feature_option"]),
                    percentage=float(a["percentage_allocation"]),
                )
                for a in d.get("multivariate_feature_state_values") or []
            ),
        )

    return _parsed(build, item, "feature state")


def _parse_warehouse(item: Any) -> WarehouseConnection:
    def build(d: Mapping[str, Any]) -> WarehouseConnection:
        config = d.get("config")
        detail = d.get("status_detail")
        return WarehouseConnection(
            id=int(d["id"]),
            warehouse_type=str(d["warehouse_type"]),
            status=str(d["status"]),
            status_detail=None if detail is None else str(detail),
            name=str(d.get("name") or ""),
            config=dict(config) if isinstance(config, dict) else None,
        )

    return _parsed(build, item, "warehouse connection")


def _parse_metric(item: Any) -> Metric:
    def build(d: Mapping[str, Any]) -> Metric:
        definition = d.get("definition")
        event = definition.get("event") if isinstance(definition, dict) else None
        return Metric(
            id=int(d["id"]),
            name=str(d["name"]),
            aggregation=str(d["aggregation"]),
            direction=str(d["direction"]),
            event=None if event is None else str(event),
        )

    return _parsed(build, item, "metric")


class FlagsmithExperimentLookup:
    """``ExperimentLookup`` over :class:`FlagsmithAdminClient` for one environment.

    Active experiments are read from the detail endpoint so the cohort weights and
    ``rollout_percentage`` are present. Completed experiments are taken from the list:
    complete deletes the rollout, and the list already carries status and ``ended_at``.
    A detail 404 (the experiment disappeared between the list and the get) is reported
    as a completed cohort with no rollout, so one deleted row does not force retries.
    """

    def __init__(self, client: FlagsmithAdminClient, environment_key: str) -> None:
        self._client = client
        self._environment_key = environment_key

    def experiments_for_feature(self, feature_name: str) -> tuple[ExperimentCohort, ...]:
        found: list[ExperimentCohort] = []
        for experiment in self._client.list_experiments(self._environment_key):
            if experiment.feature_name != feature_name:
                continue
            if experiment.status == "completed":
                found.append(
                    ExperimentCohort(
                        experiment_id=experiment.id,
                        name=experiment.name,
                        feature_name=experiment.feature_name,
                        status=experiment.status,
                        rollout_percentage=None,
                        control_value=None,
                        variants=(),
                        ended_at=experiment.ended_at,
                    )
                )
                continue
            try:
                found.append(
                    self._client.get_experiment_cohort(self._environment_key, experiment.id)
                )
            except FlagsmithNotFoundError:
                found.append(
                    ExperimentCohort(
                        experiment_id=experiment.id,
                        name=experiment.name,
                        feature_name=experiment.feature_name,
                        status="completed",
                        rollout_percentage=None,
                        control_value=None,
                        variants=(),
                        ended_at=experiment.ended_at,
                    )
                )
        return tuple(found)


class FlagsmithFlagStateLookup:
    """``FlagStateLookup`` over :class:`FlagsmithAdminClient` for one environment.

    The environment-default row comes from ``featurestates`` (the same read
    ``get_environment_state`` uses). Option *values* are not on that row — it carries
    option ids — so they are joined from the feature's multivariate options. Values
    stay raw; the handler parses them with ``alias_of_value``.
    """

    def __init__(self, client: FlagsmithAdminClient, environment_key: str) -> None:
        self._client = client
        self._environment_key = environment_key

    def environment_default(self, feature_name: str) -> EnvironmentDefault:
        try:
            environment = self._client.get_environment(self._environment_key)
            feature = self._client.find_feature(environment.project_id, feature_name)
            state = (
                None
                if feature is None
                else self._client.get_environment_state(self._environment_key, feature.id)
            )
        except FlagsmithAdminError as err:
            raise FlagsmithAdminError(
                f"cannot read the environment default for {feature_name!r}: {err}",
                status_code=err.status_code,
                method=err.method,
                path=err.path,
            ) from err
        if feature is None or state is None:
            raise FlagsmithAdminError(
                f"environment default for {feature_name!r} was not found",
                method="GET",
                path="featurestates",
            )
        values = {option.id: option.value for option in feature.options}
        return EnvironmentDefault(
            enabled=state.enabled,
            control_value=state.control_value,
            variants=tuple(
                (values.get(allocation.option_id), allocation.percentage)
                for allocation in state.allocations
            ),
        )


def _parse_experiment(item: Any, environment_key: str) -> Experiment:
    def build(d: Mapping[str, Any]) -> Experiment:
        feature = d["feature"]
        # List/retrieve/start/complete nest the feature; create returns its bare id.
        feature_id = int(feature["id"] if isinstance(feature, dict) else feature)
        feature_name = str(feature["name"]) if isinstance(feature, dict) else ""
        return Experiment(
            id=int(d["id"]),
            name=str(d["name"]),
            feature_id=feature_id,
            feature_name=feature_name,
            status=str(d["status"]),
            metrics=tuple(
                ExperimentMetricRef(
                    metric_id=int(m["metric"]),
                    name=str(m.get("metric_name", "")),
                    expected_direction=str(m.get("expected_direction", "")),
                )
                for m in d.get("metrics") or []
            ),
            rollout_decision=d.get("rollout_decision"),
            started_at=d.get("started_at"),
            ended_at=d.get("ended_at"),
            environment_key=environment_key,
        )

    return _parsed(build, item, "experiment")


def _parse_cohort(item: Any, environment_key: str) -> ExperimentCohort:
    """Parse an experiment detail body, including ``experiment_rollout`` when present."""

    def build(d: Mapping[str, Any]) -> ExperimentCohort:
        experiment = _parse_experiment(d, environment_key)
        rollout = d.get("experiment_rollout")
        if not isinstance(rollout, dict):
            return ExperimentCohort(
                experiment_id=experiment.id,
                name=experiment.name,
                feature_name=experiment.feature_name,
                status=experiment.status,
                rollout_percentage=None,
                control_value=None,
                variants=(),
                ended_at=experiment.ended_at,
            )
        values = _option_values(_feature_mapping(d.get("feature")))
        variants: list[tuple[str | None, float]] = []
        for entry in rollout.get("multivariate_feature_state_values") or []:
            if not isinstance(entry, dict):
                continue
            option_id = entry.get("multivariate_feature_option")
            percentage = entry.get("percentage_allocation")
            if isinstance(percentage, bool) or not isinstance(percentage, (int, float)):
                continue
            key = option_id if isinstance(option_id, int) else None
            variants.append((values.get(key) if key is not None else None, float(percentage)))
        percentage = rollout.get("rollout_percentage")
        return ExperimentCohort(
            experiment_id=experiment.id,
            name=experiment.name,
            feature_name=experiment.feature_name,
            status=experiment.status,
            rollout_percentage=float(percentage)
            if isinstance(percentage, (int, float)) and not isinstance(percentage, bool)
            else None,
            control_value=_rollout_control(rollout.get("feature_state_value")),
            variants=tuple(variants),
            ended_at=experiment.ended_at,
        )

    return _parsed(build, item, "experiment")


def _feature_mapping(feature: Any) -> Mapping[str, Any]:
    return feature if isinstance(feature, dict) else {}


def _option_values(feature: Mapping[str, Any]) -> dict[int, str | None]:
    values: dict[int, str | None] = {}
    for option in feature.get("multivariate_options") or []:
        if not isinstance(option, dict) or not isinstance(option.get("id"), int):
            continue
        values[int(option["id"])] = _option_text(option)
    return values


def _option_text(option: Mapping[str, Any]) -> str | None:
    kind = option.get("type")
    if kind in {"bool", "boolean"}:
        return "true" if option.get("boolean_value") else "false"
    if kind in {"int", "integer"}:
        value = option.get("integer_value")
        return None if value is None else str(value)
    value = option.get("string_value")
    return None if value is None else str(value)


def _rollout_control(value: Any) -> str | None:
    if isinstance(value, dict):
        inner = value.get("value")
        return None if inner is None else str(inner)
    if value is None:
        return None
    return str(value)


def _parse_results(body: Any) -> ExperimentResults | None:
    _require(isinstance(body, dict), "results response is not an object")
    results = body.get("results")
    if results is None:
        return None

    def build(d: Mapping[str, Any]) -> ExperimentResults:
        payload = d.get("payload") or {}
        srm = payload.get("srm_p_value")
        return ExperimentResults(
            as_of=d.get("as_of"),
            is_final=bool(d.get("is_final")),
            srm_p_value=None if srm is None else float(srm),
            metrics=tuple(
                MetricResultSummary(
                    metric_id=int(m["metric_id"]),
                    variants=dict(m.get("variants") or {}),
                    inference=dict(m.get("inference") or {}),
                )
                for m in payload.get("metrics") or []
            ),
        )

    return _parsed(build, results, "results")


def _parse_webhook(item: Any) -> EnvironmentWebhook:
    def build(d: Mapping[str, Any]) -> EnvironmentWebhook:
        secret = d.get("secret")
        return EnvironmentWebhook(
            id=int(d["id"]),
            url=str(d["url"]),
            enabled=bool(d["enabled"]),
            secret="" if secret is None else str(secret),
        )

    return _parsed(build, item, "webhook")
