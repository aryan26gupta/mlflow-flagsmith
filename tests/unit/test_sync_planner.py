from __future__ import annotations

from typing import Any

import pytest

from mlflow_flagsmith.admin_models import Allocation, Feature, FeatureEnvState, MvOption
from mlflow_flagsmith.errors import InvalidSyncInputError
from mlflow_flagsmith.planning import Severity
from mlflow_flagsmith.sync import (
    CreateFeature,
    CreateOption,
    CurrentState,
    DeleteOption,
    DesiredState,
    ExperimentRef,
    SetAllocations,
    SetEnabled,
    UpdateOption,
    parse_weights,
    plan_sync,
)

ENV = "env-key"
ALIASES = {"champion": "1", "challenger": "2", "social": "3"}


def desired(**kwargs: Any) -> DesiredState:
    base: dict[str, Any] = {
        "feature_name": "flag",
        "default_alias": "champion",
        "aliases": ALIASES,
    }
    return DesiredState(**{**base, **kwargs})


def option(
    oid: int, key: str | None, value: str | None, *, option_type: str = "unicode"
) -> MvOption:
    return MvOption(oid, key, value, option_type, 0.0)


def current(
    options: tuple[MvOption, ...] = (),
    *,
    allocations: dict[int, float] | None = None,
    control: str | None = "champion",
    initial: str | None = "champion",
    feature_type: str = "MULTIVARIATE",
    enabled: bool = True,
    experiments: tuple[ExperimentRef, ...] = (),
    feature: bool = True,
    state: bool = True,
) -> CurrentState:
    if not feature:
        return CurrentState(ENV, None, None, experiments)
    alloc = allocations or {}
    env_state = FeatureEnvState(
        50,
        1,
        enabled,
        control,
        tuple(Allocation(100 + o.id, o.id, alloc.get(o.id, 0.0)) for o in options),
    )
    return CurrentState(
        ENV,
        Feature(1, "flag", feature_type, initial, options),
        env_state if state else None,
        experiments,
    )


IN_SYNC = (option(10, "challenger", "challenger"), option(11, "social", "social"))


def exp(status: str, env: str = ENV, eid: int = 7) -> ExperimentRef:
    return ExperimentRef(eid, "exp", status, env, f"name-of-{env}")


def kinds(plan: Any) -> list[type]:
    return [type(c) for c in plan.changes]


def test_new_feature_creates_everything() -> None:
    plan = plan_sync(desired(), current(feature=False))
    assert kinds(plan) == [CreateFeature, CreateOption, CreateOption]
    assert plan.changes[0] == CreateFeature("flag", "champion")
    assert [c.alias for c in plan.changes[1:]] == ["challenger", "social"]  # type: ignore[attr-defined]
    assert [d.code for d in plan.drift] == ["flag_disabled"]
    assert not plan.is_blocked


def test_new_feature_with_enable_and_weights() -> None:
    plan = plan_sync(
        desired(enable=True, weights={"challenger": 20, "social": 10}), current(feature=False)
    )
    assert kinds(plan) == [CreateFeature, CreateOption, CreateOption, SetAllocations, SetEnabled]
    alloc = plan.changes[3]
    assert isinstance(alloc, SetAllocations)
    assert alloc.percentages == {"challenger": 20, "social": 10}
    assert alloc.control == 70
    assert plan.drift == ()


def test_in_sync_is_empty() -> None:
    plan = plan_sync(desired(), current(IN_SYNC))
    assert plan.is_empty
    assert plan.changes == ()


def test_in_sync_with_json_values_is_accepted() -> None:
    options = (option(10, "challenger", '{"alias": "challenger"}'), option(11, "social", "social"))
    assert plan_sync(desired(), current(options)).is_empty


@pytest.mark.parametrize(
    ("opts", "expected"),
    [
        # missing key, value identifies alias -> set key, flagged as error-level drift
        (
            (option(10, None, "challenger"), option(11, "social", "social")),
            [UpdateOption(10, "challenger", None, "challenger", True, False)],
        ),
        # key right, value wrong
        (
            (option(10, "challenger", "other"), option(11, "social", "social")),
            [UpdateOption(10, "challenger", "challenger", "other", False, True)],
        ),
        # key right, value missing
        (
            (option(10, "challenger", None), option(11, "social", "social")),
            [UpdateOption(10, "challenger", "challenger", None, False, True)],
        ),
        # non-string option type
        (
            (
                option(10, "challenger", "challenger", option_type="int"),
                option(11, "social", "social"),
            ),
            [UpdateOption(10, "challenger", "challenger", "challenger", False, True)],
        ),
        # value is JSON route for another alias
        (
            (option(10, "challenger", '{"alias": "social"}'), option(11, "social", "social")),
            [UpdateOption(10, "challenger", "challenger", '{"alias": "social"}', False, True)],
        ),
    ],
)
def test_option_updates(opts: tuple[MvOption, ...], expected: list[UpdateOption]) -> None:
    plan = plan_sync(desired(), current(opts))
    assert list(plan.changes) == expected
    assert not plan.is_blocked


def test_missing_key_is_error_drift() -> None:
    plan = plan_sync(
        desired(), current((option(10, None, "challenger"), option(11, "social", "social")))
    )
    (item,) = [d for d in plan.drift if d.code == "missing_key"]
    assert item.severity is Severity.ERROR
    assert "dropped" in item.message


def test_missing_alias_option_is_created() -> None:
    plan = plan_sync(desired(), current((option(10, "challenger", "challenger"),)))
    assert list(plan.changes) == [CreateOption("social")]


def test_extra_variant_reported_not_deleted_without_prune() -> None:
    options = (*IN_SYNC, option(12, "legacy", "legacy"))
    plan = plan_sync(desired(), current(options))
    assert plan.changes == ()
    assert [d.code for d in plan.drift] == ["variant_not_in_registry"]
    assert "--prune" in plan.drift[0].message
    assert plan.is_empty  # drift alone is not a pending change


def test_extra_variant_deleted_with_prune() -> None:
    options = (*IN_SYNC, option(12, "legacy", "legacy"), option(13, None, None))
    plan = plan_sync(desired(prune=True), current(options))
    assert list(plan.changes) == [DeleteOption(12, "legacy"), DeleteOption(13, "id 13")]
    assert plan.drift == ()


def test_option_with_default_alias_key_is_an_extra() -> None:
    options = (*IN_SYNC, option(12, "champion", "champion"))
    plan = plan_sync(desired(prune=True), current(options))
    assert list(plan.changes) == [DeleteOption(12, "champion")]


def test_duplicate_alias_option_is_an_extra() -> None:
    options = (*IN_SYNC, option(12, None, "social"))
    plan = plan_sync(desired(prune=True), current(options))
    assert list(plan.changes) == [DeleteOption(12, "social")]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"feature_type": "STANDARD"}, "not MULTIVARIATE"),
        ({"state": False}, "no state in this environment"),
        ({"control": "challenger"}, "control value"),
        ({"control": None}, "control value"),
    ],
)
def test_structural_blockers(kwargs: dict[str, Any], message: str) -> None:
    plan = plan_sync(desired(), current(IN_SYNC, **kwargs))
    assert plan.is_blocked
    assert message in plan.blockers[0]
    assert plan.changes == ()


def test_initial_value_mismatch_is_drift_only() -> None:
    plan = plan_sync(desired(), current(IN_SYNC, initial="other"))
    assert plan.is_empty
    assert [d.code for d in plan.drift] == ["initial_value_mismatch"]


@pytest.mark.parametrize(
    ("alias", "message"),
    [("control", "reserved"), ("has space", "variant key"), ("dot.name", "variant key")],
)
def test_unusable_aliases_block(alias: str, message: str) -> None:
    plan = plan_sync(desired(aliases={"champion": "1", alias: "2"}), current(feature=False))
    assert any(message in b for b in plan.blockers)


def test_default_alias_may_contain_any_characters() -> None:
    plan = plan_sync(
        desired(default_alias="my champ", aliases={"my champ": "1"}), current(feature=False)
    )
    assert not plan.is_blocked


@pytest.mark.parametrize(
    ("weights", "alloc", "expected"),
    [
        # explicit weights
        ({"challenger": 20, "social": 10}, {}, ({"challenger": 20, "social": 10}, 70)),
        # omitted alias keeps its current allocation
        ({"challenger": 20}, {11: 10}, ({"challenger": 20, "social": 10}, 70)),
        ({"social": 5}, {10: 30, 11: 10}, ({"challenger": 30, "social": 5}, 65)),
        # explicit zero clears
        ({"challenger": 0}, {10: 30}, ({"challenger": 0, "social": 0}, 100)),
        # exactly 100
        ({"challenger": 60, "social": 40}, {}, ({"challenger": 60, "social": 40}, 0)),
    ],
)
def test_weights_produce_allocation_change(
    weights: dict[str, float], alloc: dict[int, float], expected: tuple[dict[str, float], float]
) -> None:
    plan = plan_sync(desired(weights=weights), current(IN_SYNC, allocations=alloc))
    (change,) = plan.changes
    assert isinstance(change, SetAllocations)
    assert dict(change.percentages) == expected[0]
    assert change.control == expected[1]


def test_weights_equal_to_current_is_a_no_op() -> None:
    plan = plan_sync(
        desired(weights={"challenger": 20, "social": 10}),
        current(IN_SYNC, allocations={10: 20, 11: 10}),
    )
    assert plan.is_empty


def test_no_weights_leaves_allocations_alone() -> None:
    assert plan_sync(desired(), current(IN_SYNC, allocations={10: 20})).is_empty


@pytest.mark.parametrize(
    ("weights", "alloc", "message"),
    [
        ({"challenger": 80, "social": 30}, {}, "sum to 110"),
        ({"challenger": 80}, {11: 30}, "sum to 110"),  # omitted alias keeps 30
        ({"nope": 5}, {}, "not being synced"),
        ({"champion": 5}, {}, "default alias"),
    ],
)
def test_invalid_weights_raise(
    weights: dict[str, float], alloc: dict[int, float], message: str
) -> None:
    with pytest.raises(InvalidSyncInputError, match=message):
        plan_sync(desired(weights=weights), current(IN_SYNC, allocations=alloc))


def test_weights_for_pruned_alias_are_rejected_as_unknown() -> None:
    options = (*IN_SYNC, option(12, "legacy", "legacy"))
    with pytest.raises(InvalidSyncInputError, match="not being synced"):
        plan_sync(desired(weights={"legacy": 5}, prune=True), current(options))


def test_kept_extra_allocation_counts_toward_total() -> None:
    options = (*IN_SYNC, option(12, "legacy", "legacy"))
    with pytest.raises(InvalidSyncInputError, match="options not in the registry"):
        plan_sync(
            desired(weights={"challenger": 80}),
            current(options, allocations={12: 30}),
        )


def test_pruning_frees_the_extra_allocation() -> None:
    options = (*IN_SYNC, option(12, "legacy", "legacy"))
    plan = plan_sync(
        desired(weights={"challenger": 80}, prune=True), current(options, allocations={12: 30})
    )
    assert [type(c) for c in plan.changes] == [DeleteOption, SetAllocations]


def test_new_option_starts_at_zero_when_weights_given() -> None:
    plan = plan_sync(
        desired(weights={"challenger": 20}), current((option(10, "challenger", "challenger"),))
    )
    assert kinds(plan) == [CreateOption, SetAllocations]
    assert dict(plan.changes[1].percentages) == {"challenger": 20, "social": 0}  # type: ignore[attr-defined]


def test_disabled_flag_is_drift_without_enable_and_change_with_it() -> None:
    quiet = plan_sync(desired(), current(IN_SYNC, enabled=False))
    assert quiet.is_empty and [d.code for d in quiet.drift] == ["flag_disabled"]
    loud = plan_sync(desired(enable=True), current(IN_SYNC, enabled=False))
    assert list(loud.changes) == [SetEnabled(True)]


@pytest.mark.parametrize("status", ["created", "running", "paused"])
def test_active_experiment_blocks_option_changes(status: str) -> None:
    plan = plan_sync(
        desired(), current((option(10, "challenger", "challenger"),), experiments=(exp(status),))
    )
    assert plan.is_blocked
    assert f"experiment 7 ('exp') is {status}" in plan.blockers[0]
    assert "feature-wide" in plan.blockers[0]
    assert kinds(plan) == [CreateOption]  # still listed, never applied


@pytest.mark.parametrize("status", ["created", "running", "paused"])
def test_active_experiment_blocks_weight_changes(status: str) -> None:
    plan = plan_sync(
        desired(weights={"challenger": 20}), current(IN_SYNC, experiments=(exp(status),))
    )
    assert plan.is_blocked
    assert "re-bucket" in plan.blockers[0]


def test_completed_experiment_does_not_block() -> None:
    plan = plan_sync(
        desired(weights={"challenger": 20}), current(IN_SYNC, experiments=(exp("completed"),))
    )
    assert not plan.is_blocked


def test_experiment_in_other_environment_blocks_options_but_not_weights() -> None:
    other = (exp("running", env="other-env"),)
    weights = plan_sync(desired(weights={"challenger": 20}), current(IN_SYNC, experiments=other))
    assert not weights.is_blocked
    options = plan_sync(
        desired(), current((option(10, "challenger", "challenger"),), experiments=other)
    )
    assert options.is_blocked
    assert "name-of-other-env" in options.blockers[0]


def test_running_experiment_with_nothing_to_change_is_not_blocking() -> None:
    plan = plan_sync(desired(), current(IN_SYNC, experiments=(exp("running"),)))
    assert plan.is_empty


def test_each_active_experiment_is_reported() -> None:
    plan = plan_sync(
        desired(),
        current(
            (option(10, "challenger", "challenger"),),
            experiments=(exp("running", eid=7), exp("paused", env="o", eid=8)),
        ),
    )
    assert len(plan.blockers) == 2


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (None, {}),
        ("", {}),
        ("  ", {}),
        ("challenger=20", {"challenger": 20.0}),
        (" challenger = 20 , social=12.5 ", {"challenger": 20.0, "social": 12.5}),
        ("a=0,b=100", {"a": 0.0, "b": 100.0}),
    ],
)
def test_parse_weights_ok(text: str | None, expected: dict[str, float]) -> None:
    assert parse_weights(text) == expected


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("challenger", "alias=percent"),
        ("=5", "alias=percent"),
        ("a=x", "not a number"),
        ("a=-1", "between 0 and 100"),
        ("a=101", "between 0 and 100"),
        ("a=nan", "between 0 and 100"),
        ("a=inf", "between 0 and 100"),
        ("a=1,a=2", "more than once"),
        ("a=1,,b=2", "alias=percent"),
    ],
)
def test_parse_weights_errors(text: str, message: str) -> None:
    with pytest.raises(InvalidSyncInputError, match=message):
        parse_weights(text)


def test_change_descriptions_are_readable() -> None:
    plan = plan_sync(
        desired(enable=True, prune=True, weights={"challenger": 20}),
        current(
            (
                option(10, None, "challenger"),
                option(12, "legacy", "legacy"),
                option(13, "social", "x"),
            ),
            allocations={10: 5},
            enabled=False,
        ),
    )
    text = "\n".join(c.describe() for c in plan.changes)
    assert "key None -> 'challenger'" in text
    assert "value 'x' -> 'social'" in text
    assert "delete option 12 (legacy)" in text
    assert "challenger=20% (was 5%)" in text
    assert "control=80% (remainder)" in text
    assert "enable the flag" in text
    data = plan.to_dict()
    assert data["changes"][0]["kind"] == "update_option"
    assert data["blockers"] == []
