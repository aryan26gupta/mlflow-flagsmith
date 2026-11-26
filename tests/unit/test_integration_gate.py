import pytest

from tests._integration_gate import integration_requested


@pytest.mark.parametrize(
    ("markexpr", "env", "expected"),
    [
        ("", {}, False),
        (None, {}, False),
        ("integration", {}, True),
        ("integration or slow", {}, True),
        ("slow and integration", {}, True),
        ("not integration", {}, False),
        ("slow and not integration", {}, False),
        ("slow", {}, False),
        ("not integration", {"RUN_INTEGRATION": "1"}, True),
        ("", {"RUN_INTEGRATION": "1"}, True),
        ("", {"RUN_INTEGRATION": "0"}, False),
    ],
)
def test_integration_requested(markexpr: str | None, env: dict[str, str], expected: bool) -> None:
    assert integration_requested(markexpr, env) is expected
