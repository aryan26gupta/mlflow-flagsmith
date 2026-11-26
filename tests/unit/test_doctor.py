from __future__ import annotations

import json
from typing import Any

import pytest

from mlflow_flagsmith.admin_models import EnvironmentInfo, ServerInfo
from mlflow_flagsmith.config import AdminSettings
from mlflow_flagsmith.doctor import CheckStatus, DoctorReport, run_doctor
from mlflow_flagsmith.errors import (
    FlagsmithAdminError,
    FlagsmithAuthError,
    RegistryReadError,
)
from tests.fake_admin import FakeAdmin, FakeRegistryReader

ENV = "env-key"
REGISTRY = {"champion": "1", "challenger": "2", "social": "3"}
GOOD_OPTIONS = (("challenger", "challenger", 20), ("social", "social", 10))


def settings(**overrides: object) -> AdminSettings:
    base: dict[str, object] = {
        "admin_api_url": "http://x/api/v1",
        "admin_api_key": "k",
        "environment_key": ENV,
        "project_id": 1,
        "model_name": "m",
        "flag_key": "flag",
        "events_api_url": "http://localhost:8000/api/",
    }
    return AdminSettings(**{**base, **overrides})  # type: ignore[arg-type]


def healthy() -> FakeAdmin:
    admin = FakeAdmin()
    admin.seed_warehouse()
    admin.seed_feature(options=GOOD_OPTIONS)
    return admin


def statuses(report: DoctorReport) -> dict[str, CheckStatus]:
    return {c.name: c.status for c in report.checks}


def run(admin: FakeAdmin, registry: Any = REGISTRY, **overrides: object) -> DoctorReport:
    return run_doctor(admin, FakeRegistryReader(registry), settings(**overrides))


def test_healthy_setup_passes_everything() -> None:
    report = run(healthy())
    assert all(c.status is CheckStatus.PASS for c in report.checks), report.render()
    assert report.exit_code == 0
    assert {c.name for c in report.checks} >= {
        "server capability",
        "server version",
        "admin auth",
        "environment",
        "warehouse",
        "events url",
        "registry aliases",
        "feature",
        "control value",
        "option keys",
        "variants vs registry",
        "allocations",
        "flag enabled",
    }


def test_render_and_json() -> None:
    report = run(healthy())
    text = report.render()
    assert "[PASS] admin auth" in text and text.endswith("-> ok")
    document = json.loads(report.to_json())
    assert document["ok"] is True and document["exit_code"] == 0
    assert {c["status"] for c in document["checks"]} == {"pass"}


def test_auth_failure_skips_the_rest() -> None:
    admin = healthy()
    admin.fail_on["get_environment"] = FlagsmithAuthError("no", status_code=401)
    report = run(admin)
    assert report.exit_code == 1
    assert statuses(report)["admin auth"] is CheckStatus.FAIL
    independent = {"admin auth", "server capability", "server version"}  # /version/ is public
    assert all(c.status is CheckStatus.SKIP for c in report.checks if c.name not in independent)
    assert "rejected (HTTP 401)" in report.checks[0].message


def test_unreachable_admin_api_fails_auth_check() -> None:
    admin = healthy()
    admin.fail_on["get_environment"] = FlagsmithAdminError("down")
    report = run(admin)
    assert statuses(report)["admin auth"] is CheckStatus.FAIL
    assert "unreachable" in report.checks[0].message


def test_unknown_environment_passes_auth_but_fails_environment() -> None:
    report = run(healthy(), environment_key="nope")
    s = statuses(report)
    assert s["admin auth"] is CheckStatus.PASS and s["environment"] is CheckStatus.FAIL


def test_environment_in_other_project_fails() -> None:
    admin = healthy()
    admin.environments[ENV] = EnvironmentInfo(1, ENV, "e", 99)
    assert statuses(run(admin))["environment"] is CheckStatus.FAIL


@pytest.mark.parametrize(
    ("setup", "expected"),
    [
        (lambda a: a.warehouses[ENV].clear(), "no warehouse connection"),
        (
            lambda a: (
                a.warehouses[ENV].clear(),
                a.seed_warehouse(
                    warehouse_type="flagsmith", config=None, status="pending_connection"
                ),
            ),
            "silently dropped",
        ),
        (lambda a: (a.warehouses[ENV].clear(), a.seed_warehouse(config={"source": "x"})), "config"),
        (
            lambda a: (
                a.warehouses[ENV].clear(),
                a.seed_warehouse(status="errored", status_detail="down"),
            ),
            "down",
        ),
    ],
)
def test_warehouse_failures(setup, expected: str) -> None:  # type: ignore[no-untyped-def]
    admin = healthy()
    setup(admin)
    report = run(admin)
    check = next(c for c in report.checks if c.name == "warehouse")
    assert check.status is CheckStatus.FAIL and expected in check.message
    assert report.exit_code == 1


@pytest.mark.parametrize(
    ("url", "status"),
    [
        ("http://localhost:8000/api/", CheckStatus.PASS),
        ("http://localhost:8000/api/v1/", CheckStatus.WARN),
        (None, CheckStatus.SKIP),
    ],
)
def test_events_url_check(url: str | None, status: CheckStatus) -> None:
    report = run(healthy(), events_api_url=url)
    assert statuses(report)["events url"] is status
    assert report.exit_code == 0  # warn/skip never fail


def test_events_url_not_checked_when_warehouse_wrong() -> None:
    admin = healthy()
    admin.warehouses[ENV].clear()
    report = run(admin, events_api_url="http://h/api/v1/")
    assert statuses(report)["events url"] is CheckStatus.SKIP


def test_warehouse_listing_error() -> None:
    admin = healthy()
    admin.fail_on["list_warehouses"] = FlagsmithAdminError("500", status_code=500)
    report = run(admin)
    s = statuses(report)
    assert s["warehouse"] is CheckStatus.FAIL and s["events url"] is CheckStatus.SKIP


@pytest.mark.parametrize(
    ("registry", "message"),
    [
        ({"challenger": "2"}, "default alias"),
        (RegistryReadError("cannot read"), "cannot read"),
    ],
)
def test_registry_failures(registry: Any, message: str) -> None:
    report = run(healthy(), registry)
    check = next(c for c in report.checks if c.name == "registry aliases")
    assert check.status is CheckStatus.FAIL and message in check.message
    assert statuses(report)["variants vs registry"] is CheckStatus.SKIP


def test_missing_settings_skip_checks() -> None:
    report = run(healthy(), model_name=None, flag_key=None, project_id=None)
    s = statuses(report)
    assert s["registry aliases"] is CheckStatus.SKIP and s["feature"] is CheckStatus.SKIP
    assert report.exit_code == 0


def test_feature_missing_and_wrong_type() -> None:
    admin = FakeAdmin()
    admin.seed_warehouse()
    assert statuses(run(admin))["feature"] is CheckStatus.FAIL
    admin.seed_feature(feature_type="STANDARD")
    report = run(admin)
    assert "STANDARD" in next(c for c in report.checks if c.name == "feature").message


def test_feature_lookup_error() -> None:
    admin = healthy()
    admin.fail_on["find_feature"] = FlagsmithAdminError("boom")
    assert statuses(run(admin))["feature"] is CheckStatus.FAIL


def test_state_errors() -> None:
    admin = healthy()
    admin.fail_on["get_environment_state"] = FlagsmithAdminError("boom")
    report = run(admin)
    assert statuses(report)["control value"] is CheckStatus.FAIL
    admin = healthy()
    admin.states.clear()
    assert statuses(run(admin))["control value"] is CheckStatus.FAIL


def test_control_value_mismatch_and_initial_value_warning() -> None:
    admin = FakeAdmin()
    admin.seed_warehouse()
    admin.seed_feature(options=GOOD_OPTIONS, control="challenger")
    assert statuses(run(admin))["control value"] is CheckStatus.FAIL
    admin = FakeAdmin()
    admin.seed_warehouse()
    admin.seed_feature(options=GOOD_OPTIONS, initial="stale")
    assert statuses(run(admin))["control value"] is CheckStatus.WARN


def test_missing_option_key_fails() -> None:
    admin = FakeAdmin()
    admin.seed_warehouse()
    admin.seed_feature(options=((None, "challenger", 0), ("social", "social", 0)))
    report = run(admin)
    check = next(c for c in report.checks if c.name == "option keys")
    assert check.status is CheckStatus.FAIL and "silently dropped" in check.message


@pytest.mark.parametrize(
    ("options", "status", "fragment"),
    [
        ((("challenger", "challenger", 0),), CheckStatus.FAIL, "without an option: ['social']"),
        ((*GOOD_OPTIONS, ("legacy", "legacy", 0)), CheckStatus.WARN, "['legacy']"),
        ((("challenger", "wrong", 0), ("social", "social", 0)), CheckStatus.FAIL, "does not route"),
        ((("challenger", "challenger", 0), ("social", "social", 0)), CheckStatus.PASS, "match"),
    ],
)
def test_variants_vs_registry(options: tuple[Any, ...], status: CheckStatus, fragment: str) -> None:
    admin = FakeAdmin()
    admin.seed_warehouse()
    admin.seed_feature(options=options)
    report = run(admin)
    check = next(c for c in report.checks if c.name == "variants vs registry")
    assert check.status is status
    assert fragment in check.message


def test_allocation_overflow_and_disabled_flag() -> None:
    admin = FakeAdmin()
    admin.seed_warehouse()
    admin.seed_feature(
        options=(("challenger", "challenger", 80), ("social", "social", 40)), enabled=False
    )
    s = statuses(run(admin))
    assert s["allocations"] is CheckStatus.FAIL and s["flag enabled"] is CheckStatus.WARN


# -- server capability / version --------------------------------------------------


@pytest.mark.parametrize(
    ("info", "capability", "version", "exit_code"),
    [
        (ServerInfo("2.295.2", True, False), CheckStatus.PASS, CheckStatus.PASS, 0),
        (ServerInfo("2.295.2", False, False), CheckStatus.FAIL, CheckStatus.PASS, 1),
        (ServerInfo("2.290.0", True, False), CheckStatus.PASS, CheckStatus.WARN, 0),
        (ServerInfo("2.300.0", True, False), CheckStatus.PASS, CheckStatus.WARN, 0),
        (ServerInfo("latest", True, False), CheckStatus.PASS, CheckStatus.WARN, 0),
        (ServerInfo(None, None, None), CheckStatus.WARN, CheckStatus.WARN, 0),
    ],
)
def test_server_checks(
    info: ServerInfo, capability: CheckStatus, version: CheckStatus, exit_code: int
) -> None:
    admin = healthy()
    admin.server_info = info
    report = run(admin)
    found = statuses(report)
    assert (found["server capability"], found["server version"]) == (capability, version)
    assert report.exit_code == exit_code


def test_unreachable_version_endpoint_only_warns() -> None:
    admin = healthy()
    admin.fail_on["get_server_info"] = FlagsmithAdminError("HTTP 404")
    report = run(admin)
    found = statuses(report)
    assert found["server capability"] is CheckStatus.WARN
    assert found["server version"] is CheckStatus.WARN
    assert report.exit_code == 0
    assert "SaaS" in report.render()


def test_server_checks_run_even_when_auth_fails() -> None:
    admin = healthy()
    admin.fail_on["get_environment"] = FlagsmithAuthError("no", status_code=401)
    found = statuses(run(admin))
    assert found["server capability"] is CheckStatus.PASS
    assert found["admin auth"] is CheckStatus.FAIL
