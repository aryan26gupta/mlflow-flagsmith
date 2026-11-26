"""Integration tests are skipped unless explicitly requested."""

import os

import pytest


def _integration_requested(config: pytest.Config) -> bool:
    if os.environ.get("RUN_INTEGRATION") == "1":
        return True
    return "integration" in (config.getoption("markexpr") or "")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if "tests/integration" in item.nodeid.replace(os.sep, "/"):
            item.add_marker(pytest.mark.integration)
    if _integration_requested(config):
        return
    skip = pytest.mark.skip(reason="integration test: use -m integration or RUN_INTEGRATION=1")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)
