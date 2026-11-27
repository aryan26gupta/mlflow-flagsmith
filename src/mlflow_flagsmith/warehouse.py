"""Warehouse-connection logic for Flagsmith Experimentation's "Flagsmith database" mode.

This is the **only** module that knows how that mode is encoded; ``warehouse ensure``,
``doctor`` and any CI bootstrap must call into it instead of re-deriving the rules.

The trap it exists for (verified on Flagsmith 2.295.2, ``experimentation/warehouses/
postgres.py::is_flagsmith_database_config`` and ``SDKExperimentationEventsView``):

* "Flagsmith database" mode is ``warehouse_type: "postgres"`` with
  ``config: {"source": "flagsmith_database"}`` (no credentials).
* ``warehouse_type: "flagsmith"`` looks right but is the *managed ClickHouse* warehouse.
  The self-hosted ``POST /api/v1/events`` endpoint answers 404 unless the environment's
  connection is in the mode above, so the SDK silently drops every exposure and
  conversion event. The connection even shows ``pending_connection`` instead of an error.
* In this mode the SDK's ``events_api_url`` must be the API base ending in ``/api/``
  (the SDK appends ``v1/events``), e.g. ``http://localhost:8000/api/``, not ``/api/v1/``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

import structlog

from mlflow_flagsmith.admin_models import WarehouseConnection
from mlflow_flagsmith.errors import FlagsmithAdminError, MlflowFlagsmithError
from mlflow_flagsmith.planning import ApplyResult, Change, DriftItem, Plan, Severity, execute_plan
from mlflow_flagsmith.ports import FlagsmithAdminPort

FLAGSMITH_DATABASE_TYPE = "postgres"
FLAGSMITH_DATABASE_CONFIG: Mapping[str, str] = {"source": "flagsmith_database"}
MANAGED_WAREHOUSE_TYPE = "flagsmith"
CONNECTION_NAME = "Flagsmith database"
CONNECTED = "connected"
SDK_EVENTS_URL_SUFFIX = "/api/"


class WarehouseState(str, Enum):
    """How an environment's warehouse connection relates to "Flagsmith database" mode."""

    MISSING = "missing"
    WRONG_TYPE = "wrong_type"
    WRONG_CONFIG = "wrong_config"
    NOT_CONNECTED = "not_connected"
    OK = "ok"


class WarehouseNotConnectedError(MlflowFlagsmithError):
    """The server did not report the warehouse connection as ``connected`` after the fix."""


@dataclass(frozen=True)
class WarehouseAssessment:
    """The verdict on an environment's connections."""

    state: WarehouseState
    connection: WarehouseConnection | None
    problem: str | None

    @property
    def is_flagsmith_database_mode(self) -> bool:
        """True when the connection has the right type and config (regardless of status)."""
        return self.state in (WarehouseState.OK, WarehouseState.NOT_CONNECTED)

    @property
    def is_overwrite(self) -> bool:
        """True when fixing means overwriting a deliberate (non-managed) warehouse config."""
        return (
            self.state in (WarehouseState.WRONG_TYPE, WarehouseState.WRONG_CONFIG)
            and self.connection is not None
            and self.connection.warehouse_type != MANAGED_WAREHOUSE_TYPE
        )


def is_flagsmith_database(connection: WarehouseConnection) -> bool:
    """True when ``connection`` is in "Flagsmith database" mode (type and config only)."""
    return (
        connection.warehouse_type == FLAGSMITH_DATABASE_TYPE
        and connection.config == FLAGSMITH_DATABASE_CONFIG
    )


def assess_warehouse(connections: tuple[WarehouseConnection, ...]) -> WarehouseAssessment:
    """Classify an environment's connections (the server allows at most one)."""
    if not connections:
        return WarehouseAssessment(
            WarehouseState.MISSING, None, "no warehouse connection: SDK events have nowhere to go"
        )
    connection = next((c for c in connections if is_flagsmith_database(c)), connections[0])
    if connection.warehouse_type == MANAGED_WAREHOUSE_TYPE:
        return WarehouseAssessment(
            WarehouseState.WRONG_TYPE,
            connection,
            f"connection {connection.id} has warehouse_type 'flagsmith' (managed ClickHouse); "
            "a self-hosted server answers 404 to SDK events in that mode, so exposures and "
            "conversions are silently dropped. Self-hosted needs warehouse_type 'postgres' "
            "with config {'source': 'flagsmith_database'}",
        )
    if connection.warehouse_type != FLAGSMITH_DATABASE_TYPE:
        return WarehouseAssessment(
            WarehouseState.WRONG_TYPE,
            connection,
            f"connection {connection.id} has warehouse_type {connection.warehouse_type!r}, "
            f"not {FLAGSMITH_DATABASE_TYPE!r} in Flagsmith database mode",
        )
    if connection.config != FLAGSMITH_DATABASE_CONFIG:
        return WarehouseAssessment(
            WarehouseState.WRONG_CONFIG,
            connection,
            f"connection {connection.id} is postgres but its config is not "
            f"{dict(FLAGSMITH_DATABASE_CONFIG)}: the SDK events endpoint answers 404",
        )
    if connection.status != CONNECTED:
        detail = f": {connection.status_detail}" if connection.status_detail else ""
        return WarehouseAssessment(
            WarehouseState.NOT_CONNECTED,
            connection,
            f"connection {connection.id} status is {connection.status!r}, not 'connected'{detail}",
        )
    return WarehouseAssessment(WarehouseState.OK, connection, None)


@dataclass(frozen=True)
class EventsUrlAssessment:
    """Whether the SDK ``events_api_url`` fits the warehouse mode. ``ok`` is ``None`` if unknown."""

    ok: bool | None
    message: str


def assess_events_url(
    assessment: WarehouseAssessment, events_api_url: str | None
) -> EventsUrlAssessment:
    """Check ``events_api_url`` against the mode (only meaningful in Flagsmith database mode)."""
    if events_api_url is None:
        return EventsUrlAssessment(None, "events_api_url is not configured; skipped")
    if not assessment.is_flagsmith_database_mode:
        return EventsUrlAssessment(
            None, "warehouse is not in Flagsmith database mode; events URL not checked"
        )
    url = events_api_url.strip()
    if url.endswith(SDK_EVENTS_URL_SUFFIX):
        return EventsUrlAssessment(True, f"events_api_url ends with {SDK_EVENTS_URL_SUFFIX!r}")
    hint = ""
    if url.rstrip("/").endswith("/api/v1"):
        hint = (
            " (looks like the Admin API base: the SDK appends 'v1/events', "
            "giving /api/v1/v1/events)"
        )
    return EventsUrlAssessment(
        False,
        f"in Flagsmith database mode events_api_url must be the API base ending in "
        f"{SDK_EVENTS_URL_SUFFIX!r}, e.g. http://host:8000/api/; got {url!r}{hint}",
    )


# -- changes ----------------------------------------------------------------------


@dataclass(frozen=True)
class CreateWarehouse(Change):
    kind: ClassVar[str] = "create_warehouse"
    name: str = CONNECTION_NAME

    def describe(self) -> str:
        return (
            f"create warehouse connection {self.name!r}: type 'postgres', "
            "config {'source': 'flagsmith_database'}"
        )


@dataclass(frozen=True)
class UpdateWarehouse(Change):
    kind: ClassVar[str] = "update_warehouse"
    connection_id: int
    from_type: str
    from_config: Mapping[str, object] | None

    def describe(self) -> str:
        return (
            f"PATCH warehouse connection {self.connection_id}: type {self.from_type!r} -> "
            "'postgres', config -> {'source': 'flagsmith_database'}"
        )


@dataclass(frozen=True)
class VerifyWarehouse(Change):
    kind: ClassVar[str] = "verify_warehouse"

    def describe(self) -> str:
        return "test the connection (test-warehouse-connection) and require status 'connected'"


def plan_warehouse(assessment: WarehouseAssessment, *, allow_overwrite: bool = False) -> Plan:
    """Plan the fix for ``assessment`` (pure).

    Replacing a connection that is *not* the managed ``flagsmith`` type, or a postgres
    connection with its own config, overwrites a deliberate setup, so that is a blocker
    unless ``allow_overwrite``.
    """
    connection = assessment.connection
    changes: list[Change] = []
    blockers: list[str] = []
    drift: list[DriftItem] = []
    if assessment.state is WarehouseState.OK:
        return Plan()
    if assessment.state is WarehouseState.MISSING:
        changes.append(CreateWarehouse())
    elif assessment.state in (WarehouseState.WRONG_TYPE, WarehouseState.WRONG_CONFIG):
        if connection is None:
            raise ValueError(f"assessment {assessment.state.value} must carry a connection")
        changes.append(UpdateWarehouse(connection.id, connection.warehouse_type, connection.config))
        if assessment.is_overwrite and not allow_overwrite:
            blockers.append(
                f"connection {connection.id} is a deliberately configured "
                f"{connection.warehouse_type!r} warehouse; replacing it discards that config. "
                "Re-run with --overwrite if that is intended"
            )
    if assessment.problem:
        drift.append(DriftItem(assessment.state.value, assessment.problem, Severity.ERROR))
    changes.append(VerifyWarehouse())
    return Plan(changes=tuple(changes), drift=tuple(drift), blockers=tuple(blockers))


class WarehouseExecutor:
    """Applies a warehouse plan through the admin port."""

    def __init__(
        self,
        admin: FlagsmithAdminPort,
        environment_key: str,
        existing: WarehouseConnection | None = None,
        logger: structlog.stdlib.BoundLogger | None = None,
    ) -> None:
        self._admin = admin
        self._environment_key = environment_key
        self._connection = existing
        self._log = logger or structlog.get_logger(__name__)

    def apply(self, plan: Plan) -> ApplyResult:
        """Apply ``plan``; stops at the first failed change."""
        return execute_plan(plan, self._apply_change, self._log)

    def _apply_change(self, change: Change) -> None:
        env = self._environment_key
        if isinstance(change, CreateWarehouse):
            self._connection = self._admin.create_warehouse(
                env, FLAGSMITH_DATABASE_TYPE, FLAGSMITH_DATABASE_CONFIG, change.name
            )
        elif isinstance(change, UpdateWarehouse):
            self._connection = self._admin.update_warehouse(
                env, change.connection_id, FLAGSMITH_DATABASE_TYPE, FLAGSMITH_DATABASE_CONFIG
            )
        elif isinstance(change, VerifyWarehouse):
            self._verify()
        else:
            raise FlagsmithAdminError(f"unknown change kind {change.kind!r}")

    def _verify(self) -> None:
        if self._connection is None:
            raise FlagsmithAdminError("no warehouse connection to verify")
        tested = self._admin.test_warehouse(self._environment_key, self._connection.id)
        self._connection = tested
        if tested.status != CONNECTED:
            detail = f" ({tested.status_detail})" if tested.status_detail else ""
            raise WarehouseNotConnectedError(
                f"connection {tested.id} is {tested.status!r} after the fix{detail}"
            )


def read_assessment(admin: FlagsmithAdminPort, environment_key: str) -> WarehouseAssessment:
    """List the environment's connections and classify them."""
    return assess_warehouse(admin.list_warehouses(environment_key))
