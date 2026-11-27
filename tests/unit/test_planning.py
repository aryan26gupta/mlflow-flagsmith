from __future__ import annotations

import json
from dataclasses import dataclass
from typing import ClassVar

import pytest

from mlflow_flagsmith.errors import FlagsmithAdminError
from mlflow_flagsmith.planning import (
    EXIT_BLOCKED,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_PENDING,
    ApplyResult,
    Change,
    DriftItem,
    Plan,
    PlanBlockedError,
    Severity,
    execute_plan,
    exit_code,
    render_json,
    render_text,
)


@dataclass(frozen=True)
class Step(Change):
    kind: ClassVar[str] = "step"
    name: str

    def describe(self) -> str:
        return f"do {self.name}"


def test_base_change_requires_describe() -> None:
    with pytest.raises(NotImplementedError):
        Change().describe()


def test_execute_plan_applies_in_order() -> None:
    seen: list[str] = []
    plan = Plan(changes=(Step("a"), Step("b")))
    result = execute_plan(plan, lambda c: seen.append(c.describe()))
    assert result.ok and seen == ["do a", "do b"]
    assert result.applied == plan.changes


def test_execute_plan_stops_on_first_domain_error() -> None:
    def apply(change: Change) -> None:
        if change == Step("b"):
            raise FlagsmithAdminError("nope")

    plan = Plan(changes=(Step("a"), Step("b"), Step("c")))
    result = execute_plan(plan, apply)
    assert not result.ok
    assert result.applied == (Step("a"),)
    assert result.failed == Step("b")
    assert result.error == "nope"


def test_execute_plan_propagates_bugs() -> None:
    def apply(change: Change) -> None:
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError):
        execute_plan(Plan(changes=(Step("a"),)), apply)


def test_execute_plan_refuses_blocked_plan() -> None:
    seen: list[Change] = []
    with pytest.raises(PlanBlockedError, match="why"):
        execute_plan(Plan(changes=(Step("a"),), blockers=("why",)), seen.append)
    assert seen == []


@pytest.mark.parametrize(
    ("plan", "apply", "result", "expected"),
    [
        (Plan(), False, None, EXIT_OK),
        (Plan(drift=(DriftItem("x", "y"),)), False, None, EXIT_OK),
        (Plan(changes=(Step("a"),)), False, None, EXIT_PENDING),
        (Plan(changes=(Step("a"),)), True, ApplyResult((Step("a"),)), EXIT_OK),
        (Plan(changes=(Step("a"),)), True, ApplyResult((), Step("a"), "e"), EXIT_ERROR),
        (Plan(changes=(Step("a"),), blockers=("b",)), False, None, EXIT_BLOCKED),
        (Plan(changes=(Step("a"),), blockers=("b",)), True, None, EXIT_BLOCKED),
    ],
)
def test_exit_codes(plan: Plan, apply: bool, result: ApplyResult | None, expected: int) -> None:
    assert exit_code(plan, apply=apply, result=result) == expected


def test_render_text_dry_run() -> None:
    plan = Plan(
        changes=(Step("a"),),
        drift=(DriftItem("d", "something drifted", Severity.ERROR),),
        notes=("a note",),
    )
    text = render_text("Title", plan, apply=False)
    assert text.splitlines()[0] == "Title"
    assert "+ do a" in text
    assert "[error] something drifted" in text
    assert ". a note" in text
    assert "Dry run: re-run with --apply" in text


def test_render_text_empty_blocked_and_applied() -> None:
    assert "No changes" in render_text("T", Plan(), apply=False)
    blocked = render_text("T", Plan(changes=(Step("a"),), blockers=("nope",)), apply=True)
    assert "! BLOCKED: nope" in blocked and "Nothing was changed." in blocked
    plan = Plan(changes=(Step("a"),))
    done = render_text("T", plan, ApplyResult((Step("a"),)), apply=True)
    assert "applied do a" in done and "Applied 1 change(s)." in done


def test_render_text_partial_failure() -> None:
    plan = Plan(changes=(Step("a"), Step("b"), Step("c")))
    text = render_text("T", plan, ApplyResult((Step("a"),), Step("b"), "kaput"), apply=True)
    assert "applied do a" in text and "FAILED  do b" in text and "skipped do c" in text
    assert "x FAILED: kaput" in text and "applied 1 of 3" in text


def test_render_json_round_trips() -> None:
    plan = Plan(changes=(Step("a"),), drift=(DriftItem("d", "m"),), blockers=(), notes=("n",))
    document = json.loads(render_json("sync", plan, None, apply=False))
    assert document["command"] == "sync"
    assert document["mode"] == "dry-run"
    assert document["exit_code"] == EXIT_PENDING
    assert document["plan"]["changes"] == [{"kind": "step", "description": "do a", "name": "a"}]
    assert document["plan"]["drift"] == [{"code": "d", "message": "m", "severity": "warn"}]
    assert document["result"] is None
    applied = json.loads(render_json("sync", plan, ApplyResult(plan.changes), apply=True))
    assert applied["mode"] == "apply" and applied["result"]["failed"] is None
    failed = json.loads(render_json("sync", plan, ApplyResult((), Step("a"), "e"), apply=True))
    assert failed["result"]["failed"]["name"] == "a" and failed["exit_code"] == EXIT_ERROR
