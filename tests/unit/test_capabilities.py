from __future__ import annotations

import pytest

from mlflow_flagsmith.admin_models import ServerInfo
from mlflow_flagsmith.capabilities import (
    Level,
    assess_experimentation,
    assess_version,
    experimentation_blocker,
    parse_version,
)
from mlflow_flagsmith.errors import FlagsmithAdminError
from tests.fake_admin import FakeAdmin


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("2.295.2", (2, 295, 2)),
        ("v2.295.2", (2, 295, 2)),
        ("2.295.2-rc1", (2, 295, 2)),
        ("2.291", (2, 291, 0)),
        ("latest", None),
        ("", None),
        (None, None),
        ("main-abc123", None),
    ],
)
def test_parse_version(tag: str | None, expected: tuple[int, int, int] | None) -> None:
    assert parse_version(tag) == expected


@pytest.mark.parametrize(
    ("tag", "level", "fragment"),
    [
        ("2.295.2", Level.OK, "verified series"),
        ("v2.295.9", Level.OK, "2.295.9"),
        ("2.291.0", Level.WARN, "verified only on 2.295"),
        ("2.290.9", Level.WARN, "older than 2.291.0"),
        ("1.9.0", Level.WARN, "older than 2.291.0"),
        ("2.296.0", Level.WARN, "verified only on 2.295"),
        ("3.0.0", Level.WARN, "verified only on 2.295"),
        ("latest", Level.WARN, "not a release number"),
        (None, Level.WARN, "not a release number"),
    ],
)
def test_assess_version(tag: str | None, level: Level, fragment: str) -> None:
    result = assess_version(tag)
    assert result.level is level
    assert fragment in result.message
    if level is Level.WARN:
        assert "docs/flagsmith-admin-api.md" in result.message


@pytest.mark.parametrize(
    ("flag", "level"), [(True, Level.OK), (False, Level.FAIL), (None, Level.WARN)]
)
def test_assess_experimentation(flag: bool | None, level: Level) -> None:
    assert assess_experimentation(ServerInfo("2.295.2", flag, False)).level is level


def test_experimentation_blocker_cases() -> None:
    admin = FakeAdmin()
    assert experimentation_blocker(admin) is None
    admin.server_info = ServerInfo("2.295.2", False, False)
    assert "disabled" in (experimentation_blocker(admin) or "")
    admin.server_info = ServerInfo(None, None, None)
    assert experimentation_blocker(admin) is None
    admin.fail_on["get_server_info"] = FlagsmithAdminError("down")
    assert experimentation_blocker(admin) is None  # unreachable /version/ never blocks
