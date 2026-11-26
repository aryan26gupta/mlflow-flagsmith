from __future__ import annotations

from typing import Any

import pytest

from mlflow_flagsmith.admin_models import WarehouseConnection
from mlflow_flagsmith.errors import FlagsmithAdminError
from mlflow_flagsmith.planning import Plan, PlanBlockedError
from mlflow_flagsmith.warehouse import (
    CreateWarehouse,
    UpdateWarehouse,
    VerifyWarehouse,
    WarehouseExecutor,
    WarehouseNotConnectedError,
    WarehouseState,
    assess_events_url,
    assess_warehouse,
    is_flagsmith_database,
    plan_warehouse,
    read_assessment,
)
from tests.fake_admin import DB_CONFIG, FakeAdmin

ENV = "env-key"


def conn(
    warehouse_type: str = "postgres",
    config: dict[str, Any] | None = DB_CONFIG,
    status: str = "connected",
    detail: str | None = None,
) -> WarehouseConnection:
    return WarehouseConnection(7, warehouse_type, status, detail, "n", config)


@pytest.mark.parametrize(
    ("connections", "state"),
    [
        ((), WarehouseState.MISSING),
        ((conn("flagsmith", None, "pending_connection"),), WarehouseState.WRONG_TYPE),
        ((conn("snowflake", {"account_identifier": "x"}),), WarehouseState.WRONG_TYPE),
        ((conn("postgres", {"host": "db", "port": 5432}),), WarehouseState.WRONG_CONFIG),
        ((conn("postgres", None),), WarehouseState.WRONG_CONFIG),
        ((conn("postgres", {"source": "other"}),), WarehouseState.WRONG_CONFIG),
        ((conn(status="errored", detail="cannot connect"),), WarehouseState.NOT_CONNECTED),
        ((conn(status="created"),), WarehouseState.NOT_CONNECTED),
        ((conn(status="pending_connection"),), WarehouseState.NOT_CONNECTED),
        ((conn(),), WarehouseState.OK),
        ((conn("flagsmith", None), conn()), WarehouseState.OK),  # prefers the right one
    ],
)
def test_assess_warehouse(
    connections: tuple[WarehouseConnection, ...], state: WarehouseState
) -> None:
    assessment = assess_warehouse(connections)
    assert assessment.state is state
    assert (assessment.problem is None) == (state is WarehouseState.OK)


def test_flagsmith_type_problem_explains_the_silent_drop() -> None:
    problem = assess_warehouse((conn("flagsmith", None, "pending_connection"),)).problem
    assert problem is not None
    assert "silently dropped" in problem and "flagsmith_database" in problem


def test_errored_problem_includes_detail() -> None:
    problem = assess_warehouse((conn(status="errored", detail="boom"),)).problem
    assert problem is not None and "boom" in problem


def test_is_flagsmith_database() -> None:
    assert is_flagsmith_database(conn())
    assert not is_flagsmith_database(conn("flagsmith", DB_CONFIG))
    assert not is_flagsmith_database(conn(config={"source": "flagsmith_database", "x": 1}))


@pytest.mark.parametrize(
    ("connections", "kinds", "blocked"),
    [
        ((), [CreateWarehouse, VerifyWarehouse], False),
        (
            (conn("flagsmith", None, "pending_connection"),),
            [UpdateWarehouse, VerifyWarehouse],
            False,
        ),
        ((conn("snowflake", {"a": 1}),), [UpdateWarehouse, VerifyWarehouse], True),
        ((conn("postgres", {"host": "db"}),), [UpdateWarehouse, VerifyWarehouse], True),
        ((conn(status="errored"),), [VerifyWarehouse], False),
        ((conn(),), [], False),
    ],
)
def test_plan_warehouse(
    connections: tuple[WarehouseConnection, ...], kinds: list[type], blocked: bool
) -> None:
    plan = plan_warehouse(assess_warehouse(connections))
    assert [type(c) for c in plan.changes] == kinds
    assert plan.is_blocked is blocked
    if blocked:
        assert "--overwrite" in plan.blockers[0]
        assert not plan_warehouse(assess_warehouse(connections), allow_overwrite=True).is_blocked


def test_plan_reports_problem_as_error_drift() -> None:
    plan = plan_warehouse(assess_warehouse((conn("flagsmith", None, "pending_connection"),)))
    assert [d.code for d in plan.drift] == ["wrong_type"]


@pytest.mark.parametrize(
    ("connections", "url", "ok"),
    [
        ((conn(),), None, None),
        ((conn(),), "http://localhost:8000/api/", True),
        ((conn(status="errored"),), "https://flag.example.com/api/", True),
        ((conn(),), "http://localhost:8000/api/v1/", False),
        ((conn(),), "http://localhost:8000/api/v1", False),
        ((conn(),), "http://localhost:8000/", False),
        ((conn(),), "https://events.api.flagsmith.com/", False),
        ((conn("flagsmith", None, "pending_connection"),), "http://localhost:8000/api/v1/", None),
        ((), "http://localhost:8000/api/v1/", None),
    ],
)
def test_assess_events_url(
    connections: tuple[WarehouseConnection, ...], url: str | None, ok: bool | None
) -> None:
    result = assess_events_url(assess_warehouse(connections), url)
    assert result.ok is ok


def test_events_url_hint_for_admin_base() -> None:
    result = assess_events_url(assess_warehouse((conn(),)), "http://h/api/v1/")
    assert "v1/v1/events" in result.message


def run(admin: FakeAdmin, *, allow_overwrite: bool = False):  # type: ignore[no-untyped-def]
    assessment = read_assessment(admin, ENV)
    plan = plan_warehouse(assessment, allow_overwrite=allow_overwrite)
    return plan, WarehouseExecutor(admin, ENV, assessment.connection).apply(plan)


def test_executor_creates_missing_connection_and_verifies() -> None:
    admin = FakeAdmin()
    _, result = run(admin)
    assert result.ok
    (connection,) = admin.warehouses[ENV]
    assert (connection.warehouse_type, connection.config, connection.status) == (
        "postgres",
        DB_CONFIG,
        "connected",
    )
    assert admin.calls[-1] == "test_warehouse"
    assert run(admin)[0].is_empty


def test_executor_fixes_wrong_flagsmith_type_to_connected() -> None:
    admin = FakeAdmin()
    admin.seed_warehouse(warehouse_type="flagsmith", config=None, status="pending_connection")
    _, result = run(admin)
    assert result.ok
    (connection,) = admin.warehouses[ENV]
    assert (connection.warehouse_type, connection.status) == ("postgres", "connected")
    assert "update_warehouse" in admin.calls and "create_warehouse" not in admin.calls


def test_executor_reverifies_errored_connection() -> None:
    admin = FakeAdmin()
    admin.seed_warehouse(status="errored", status_detail="stale")
    _, result = run(admin)
    assert result.ok and admin.warehouses[ENV][0].status == "connected"
    assert "update_warehouse" not in admin.calls


def test_executor_fails_when_not_connected_after_fix() -> None:
    admin = FakeAdmin()
    admin.seed_warehouse(warehouse_type="flagsmith", config=None, status="pending_connection")
    original = admin.test_warehouse

    def never_connects(environment_key: str, connection_id: int) -> WarehouseConnection:
        import dataclasses

        return dataclasses.replace(
            original(environment_key, connection_id), status="errored", status_detail="db down"
        )

    admin.test_warehouse = never_connects  # type: ignore[method-assign]
    _, result = run(admin)
    assert not result.ok
    assert result.failed == VerifyWarehouse()
    assert "db down" in str(result.error)


def test_executor_error_cases() -> None:
    admin = FakeAdmin()
    executor = WarehouseExecutor(admin, ENV)
    assert not executor.apply(Plan(changes=(VerifyWarehouse(),))).ok  # nothing to verify
    assert WarehouseNotConnectedError.__mro__[1].__name__ == "MlflowFlagsmithError"

    from mlflow_flagsmith.planning import Change

    class Mystery(Change):
        pass

    result = executor.apply(Plan(changes=(Mystery(),)))
    assert not result.ok and "unknown change kind" in str(result.error)


def test_executor_stops_when_create_fails() -> None:
    admin = FakeAdmin()
    admin.fail_on["create_warehouse"] = FlagsmithAdminError("403", status_code=403)
    _, result = run(admin)
    assert not result.ok and result.applied == ()
    assert "test_warehouse" not in admin.calls


def test_overwrite_blocked_plan_changes_nothing_until_allowed() -> None:
    admin = FakeAdmin()
    admin.seed_warehouse(warehouse_type="snowflake", config={"account_identifier": "x"})
    with pytest.raises(PlanBlockedError, match="overwrite"):
        run(admin)
    assert admin.warehouses[ENV][0].warehouse_type == "snowflake"
    _, result = run(admin, allow_overwrite=True)
    assert result.ok and admin.warehouses[ENV][0].warehouse_type == "postgres"
