"""Unit-test isolation from the developer's ambient environment."""

from __future__ import annotations

import os

import pytest

_PREFIX = "MLFLOW_FLAGSMITH_"


@pytest.fixture(autouse=True)
def isolate_ambient_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every ``MLFLOW_FLAGSMITH_*`` variable so unit tests only see what they set.

    Sourcing ``integration.env`` (the documented integration workflow) exports these
    variables into the shell; without this the settings defaults the unit tests assert on
    would be overridden. The settings classes do not read a ``.env`` file (no ``env_file``
    in their ``model_config``), so the process environment is the only ambient input.
    """
    for name in list(os.environ):
        if name.startswith(_PREFIX):
            monkeypatch.delenv(name)
    # The integration gate is evaluated at collection time, so unit tests never need it.
    monkeypatch.delenv("RUN_INTEGRATION", raising=False)
