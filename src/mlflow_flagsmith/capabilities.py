"""Server version and capability assessment (pure; shared by ``doctor`` and the CLI guards).

Maintainer policy: a *missing capability* is a failure, a *version* we have not verified
is only a warning (Flagsmith may well keep working on other versions).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from mlflow_flagsmith.admin_models import ServerInfo
from mlflow_flagsmith.errors import FlagsmithAdminError
from mlflow_flagsmith.ports import FlagsmithAdminPort

MIN_EXPERIMENTATION_VERSION = (2, 291, 0)
VERIFIED_SERIES = (2, 295)
DOCS_POINTER = "docs/flagsmith-admin-api.md"

_VERSION = re.compile(r"^v?(\d+)\.(\d+)(?:\.(\d+))?")


class Level(str, Enum):
    OK = "ok"
    WARN = "warn"
    FAIL = "fail"


@dataclass(frozen=True)
class Assessment:
    level: Level
    message: str


def parse_version(tag: str | None) -> tuple[int, int, int] | None:
    """Parse ``2.295.2`` / ``v2.295.2`` / ``2.295.2-rc1`` to a tuple; ``None`` if not a version."""
    if not tag:
        return None
    match = _VERSION.match(tag.strip())
    if match is None:
        return None
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch or 0)


def assess_version(version: str | None) -> Assessment:
    """Warn when the version is unknown, below the Experimentation minimum, or unverified."""
    parsed = parse_version(version)
    minimum = ".".join(map(str, MIN_EXPERIMENTATION_VERSION))
    verified = ".".join(map(str, VERIFIED_SERIES))
    if parsed is None:
        return Assessment(
            Level.WARN,
            f"server version {version!r} is not a release number, so it cannot be compared with "
            f"the Experimentation minimum {minimum}; this tool was verified on {verified}.x "
            f"(see {DOCS_POINTER})",
        )
    shown = ".".join(map(str, parsed))
    if parsed < MIN_EXPERIMENTATION_VERSION:
        return Assessment(
            Level.WARN,
            f"server {shown} is older than {minimum}, the minimum with Experimentation "
            f"(see {DOCS_POINTER})",
        )
    if parsed[:2] != VERIFIED_SERIES:
        return Assessment(
            Level.WARN,
            f"server {shown}: the Admin API contract was verified only on {verified}.x; "
            f"other versions may differ (see {DOCS_POINTER})",
        )
    return Assessment(Level.OK, f"server {shown} (verified series {verified}.x)")


def assess_experimentation(info: ServerInfo) -> Assessment:
    """FAIL when the server says Experimentation is off; WARN if it does not say."""
    if info.experimentation_enabled is False:
        return Assessment(
            Level.FAIL,
            "Experimentation is disabled on this server (experimentation_enabled=false); "
            "events and experiments cannot work",
        )
    if info.experimentation_enabled is None:
        return Assessment(Level.WARN, "server did not report experimentation_enabled")
    return Assessment(Level.OK, "Experimentation is enabled")


def experimentation_blocker(admin: FlagsmithAdminPort) -> str | None:
    """Return a blocker message if the server reports Experimentation disabled.

    An unreachable or unparsable ``/version/`` (for example SaaS) is not a blocker.
    """
    try:
        info = admin.get_server_info()
    except FlagsmithAdminError:
        return None
    assessment = assess_experimentation(info)
    return assessment.message if assessment.level is Level.FAIL else None
