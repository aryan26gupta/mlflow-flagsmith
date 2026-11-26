"""Decision logic for whether integration tests should run."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

_INTEGRATION_MARK = re.compile(r"(?<!not )\bintegration\b")


def integration_requested(markexpr: str | None, env: Mapping[str, str] | None = None) -> bool:
    """Return True if RUN_INTEGRATION=1 or the -m expression selects integration tests."""
    environ = os.environ if env is None else env
    if environ.get("RUN_INTEGRATION") == "1":
        return True
    return bool(_INTEGRATION_MARK.search(markexpr or ""))
