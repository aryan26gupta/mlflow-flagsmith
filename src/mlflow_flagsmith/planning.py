"""Shared plan vocabulary for every mutating command (no I/O except logging).

A ``Plan`` is an immutable list of typed ``Change`` objects plus report-only drift items
and blockers. Planners (``sync``, ``warehouse``, ``experiments``) build one from current
and desired state; ``execute_plan`` applies it with stop-on-first-failure semantics.

Exit codes (shared by all mutating commands):

* ``0`` nothing to do, or ``--apply`` succeeded;
* ``1`` error (bad input, API failure, partial apply);
* ``2`` blocked: the plan has blockers and nothing was changed;
* ``3`` dry run: changes are pending and ``--apply`` was not given.

A distinct pending code lets CI gate on "is the registry in sync?" without parsing text.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, ClassVar

import structlog

from mlflow_flagsmith.errors import MlflowFlagsmithError

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_BLOCKED = 2
EXIT_PENDING = 3


class Severity(str, Enum):
    """How serious a drift item is."""

    INFO = "info"
    WARN = "warn"
    ERROR = "error"


@dataclass(frozen=True)
class Change:
    """One planned mutation. Subclasses set ``kind`` and implement ``describe``."""

    kind: ClassVar[str] = "change"

    def describe(self) -> str:
        """Return a one-line human description."""
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict including ``kind`` and ``description``."""
        return {"kind": self.kind, "description": self.describe(), **asdict(self)}


@dataclass(frozen=True)
class DriftItem:
    """A report-only difference that the plan does not (or not yet) fix."""

    code: str
    message: str
    severity: Severity = Severity.WARN


@dataclass(frozen=True)
class Plan:
    """What a command would do. ``drift`` is informational; ``blockers`` stop ``--apply``."""

    changes: tuple[Change, ...] = ()
    drift: tuple[DriftItem, ...] = ()
    blockers: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default=())

    @property
    def is_blocked(self) -> bool:
        return bool(self.blockers)

    @property
    def is_empty(self) -> bool:
        """True when there is nothing to apply and nothing blocking."""
        return not self.changes and not self.blockers

    def to_dict(self) -> dict[str, Any]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "drift": [
                {"code": d.code, "message": d.message, "severity": d.severity.value}
                for d in self.drift
            ],
            "blockers": list(self.blockers),
            "notes": list(self.notes),
        }


class PlanBlockedError(MlflowFlagsmithError):
    """``execute_plan`` was asked to apply a plan that has blockers."""


@dataclass(frozen=True)
class ApplyResult:
    """Outcome of ``execute_plan``: what was applied and, if it stopped, why."""

    applied: tuple[Change, ...] = ()
    failed: Change | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.failed is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": [change.to_dict() for change in self.applied],
            "failed": None if self.failed is None else self.failed.to_dict(),
            "error": self.error,
        }


def execute_plan(
    plan: Plan,
    apply_change: Callable[[Change], None],
    logger: structlog.stdlib.BoundLogger | None = None,
) -> ApplyResult:
    """Apply ``plan.changes`` in order, stopping at the first failure.

    ``apply_change`` raises on failure. Domain errors (``MlflowFlagsmithError``) are
    captured in the result; anything else is a bug and propagates.

    Raises:
        PlanBlockedError: if the plan has blockers; nothing is applied.
    """
    log = logger or structlog.get_logger(__name__)
    if plan.is_blocked:
        raise PlanBlockedError("refusing to apply a blocked plan: " + "; ".join(plan.blockers))
    applied: list[Change] = []
    for change in plan.changes:
        try:
            apply_change(change)
        except MlflowFlagsmithError as err:
            log.error("plan.change_failed", kind=change.kind, error_type=type(err).__name__)
            return ApplyResult(tuple(applied), failed=change, error=str(err))
        log.info("plan.change_applied", kind=change.kind)
        applied.append(change)
    return ApplyResult(tuple(applied))


def exit_code(plan: Plan, *, apply: bool, result: ApplyResult | None) -> int:
    """Map a plan (and apply outcome, if any) to the shared exit-code scheme."""
    if plan.is_blocked:
        return EXIT_BLOCKED
    if result is not None and not result.ok:
        return EXIT_ERROR
    if plan.changes and not apply:
        return EXIT_PENDING
    return EXIT_OK


def render_text(title: str, plan: Plan, result: ApplyResult | None = None, *, apply: bool) -> str:
    """Render a plan (and optional apply outcome) as human-readable text."""
    lines = [title]
    if plan.is_empty:
        lines.append("  No changes: already in sync.")
    for change in plan.changes:
        marker = "+" if result is None else _marker(change, result)
        lines.append(f"  {marker} {change.describe()}")
    for blocker in plan.blockers:
        lines.append(f"  ! BLOCKED: {blocker}")
    for item in plan.drift:
        lines.append(f"  ~ [{item.severity.value}] {item.message}")
    for note in plan.notes:
        lines.append(f"  . {note}")
    if result is not None and not result.ok:
        lines.append(f"  x FAILED: {result.error}")
        lines.append(
            f"    applied {len(result.applied)} of {len(plan.changes)} change(s) before stopping."
        )
    elif plan.is_blocked:
        lines.append("  Nothing was changed.")
    elif plan.changes and result is None and not apply:
        lines.append("  Dry run: re-run with --apply to make these changes.")
    elif result is not None:
        lines.append(f"  Applied {len(result.applied)} change(s).")
    return "\n".join(lines)


def _marker(change: Change, result: ApplyResult) -> str:
    if change in result.applied:
        return "applied"
    if change == result.failed:
        return "FAILED "
    return "skipped"


def render_json(command: str, plan: Plan, result: ApplyResult | None, *, apply: bool) -> str:
    """Render the plan and apply outcome as a single JSON document."""
    document = {
        "command": command,
        "mode": "apply" if apply else "dry-run",
        "plan": plan.to_dict(),
        "result": None if result is None else result.to_dict(),
        "exit_code": exit_code(plan, apply=apply, result=result),
    }
    return json.dumps(document, indent=2, sort_keys=True)
