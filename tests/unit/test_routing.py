from __future__ import annotations

import pytest

from mlflow_flagsmith.errors import InvalidFlagValueError
from mlflow_flagsmith.routing import FallbackReason, RouteConfig, RouteSource, parse_flag_value


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("champion", RouteConfig(alias="champion")),
        ("42", RouteConfig(alias="42")),
        ("  social  ", RouteConfig(alias="social")),
        ('"challenger"', RouteConfig(alias="challenger")),
        ('{"alias": "challenger"}', RouteConfig(alias="challenger")),
        (
            '{"alias": "social", "min_confidence": 0.7, "params": {"k": [1, {"a": null}]}}',
            RouteConfig(alias="social", min_confidence=0.7, params={"k": [1, {"a": None}]}),
        ),
        (
            {"alias": "champion", "min_confidence": 1},
            RouteConfig(alias="champion", min_confidence=1),
        ),
        ({"alias": "champion"}, RouteConfig(alias="champion")),
    ],
)
def test_parse_valid(raw: object, expected: RouteConfig) -> None:
    assert parse_flag_value(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "{not json",
        "[1, 2]",
        "[",
        '{"min_confidence": 0.5}',
        '{"alias": ""}',
        '{"alias": "  "}',
        '{"alias": 5}',
        {"alias": 5},
        {"alias": None},
        {"alias": "a", "min_confidence": 1.5},
        {"alias": "a", "min_confidence": -0.1},
        {"alias": "a", "extra": 1},
        {"alias": "a", "params": "nope"},
        None,
        5,
        True,
        ["champion"],
    ],
)
def test_parse_invalid(raw: object) -> None:
    with pytest.raises(InvalidFlagValueError):
        parse_flag_value(raw)


def test_route_config_is_frozen() -> None:
    route = RouteConfig(alias="a")
    with pytest.raises(ValueError, match="frozen"):
        route.alias = "b"  # type: ignore[misc]


def test_enums_are_str_compatible() -> None:
    assert FallbackReason.UNKNOWN_ALIAS == "unknown_alias"
    assert RouteSource.FLAG_DISABLED == "flag_disabled"
    assert {member.value for member in FallbackReason} == {
        "evaluation_error",
        "invalid_flag_value",
        "unknown_alias",
    }
