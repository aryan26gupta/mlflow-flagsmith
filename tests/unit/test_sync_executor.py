from __future__ import annotations

import pytest

from mlflow_flagsmith.config import AdminSettings
from mlflow_flagsmith.errors import (
    AliasNotFoundError,
    ConfigurationError,
    FlagsmithAdminError,
    FlagsmithNotFoundError,
)
from mlflow_flagsmith.planning import PlanBlockedError
from mlflow_flagsmith.sync import (
    SyncExecutor,
    build_desired_state,
    load_desired_aliases,
    plan_sync,
    read_current_state,
    render_desired_summary,
)
from tests.fake_admin import FakeAdmin, FakeRegistryReader

ENV = "env-key"
REGISTRY = {"champion": "1", "challenger": "2", "social": "3"}


def settings(**overrides: object) -> AdminSettings:
    base: dict[str, object] = {
        "admin_api_url": "http://x/api/v1",
        "admin_api_key": "k",
        "environment_key": ENV,
        "project_id": 1,
        "model_name": "m",
        "flag_key": "flag",
    }
    return AdminSettings(**{**base, **overrides})  # type: ignore[arg-type]


def sync(
    admin: FakeAdmin,
    *,
    weights: dict[str, float] | None = None,
    prune: bool = False,
    enable: bool = False,
    registry: dict[str, str] | None = None,
):  # type: ignore[no-untyped-def]
    desired = build_desired_state(
        settings(),
        FakeRegistryReader(registry or REGISTRY),
        weights=weights or {},
        prune=prune,
        enable=enable,
    )
    current = read_current_state(admin, 1, ENV, "flag")
    plan = plan_sync(desired, current)
    executor = SyncExecutor(admin, project_id=1, environment_key=ENV, feature_name="flag")
    return plan, executor.apply(plan), desired


def test_apply_from_scratch_then_replan_is_empty() -> None:
    admin = FakeAdmin()
    plan, result, desired = sync(admin, weights={"challenger": 20, "social": 10}, enable=True)
    assert result.ok and len(result.applied) == len(plan.changes) == 5
    feature = admin.feature_by_name("flag")
    assert {o.key: o.value for o in feature.options} == {
        "challenger": "challenger",
        "social": "social",
    }
    assert admin.allocations_by_key("flag") == {"challenger": 20, "social": 10}
    assert admin.states[(ENV, feature.id)].enabled is True
    again, _, _ = sync(admin, weights={"challenger": 20, "social": 10}, enable=True)
    assert again.is_empty
    assert "challenger=v2" in render_desired_summary(desired)


def test_apply_fixes_keys_values_and_prunes() -> None:
    admin = FakeAdmin()
    admin.seed_feature(
        options=((None, "challenger", 5), ("social", "wrong", 5), ("legacy", "legacy", 20))
    )
    _plan, result, _ = sync(admin, prune=True)
    assert result.ok
    options = {o.key: o.value for o in admin.feature_by_name("flag").options}
    assert options == {"challenger": "challenger", "social": "social"}
    assert admin.allocations_by_key("flag") == {"challenger": 5, "social": 5}
    assert sync(admin, prune=True)[0].is_empty


def test_weight_change_only_touches_allocations() -> None:
    admin = FakeAdmin()
    admin.seed_feature(options=(("challenger", "challenger", 5), ("social", "social", 5)))
    _, result, _ = sync(admin, weights={"challenger": 30})
    assert result.ok
    assert admin.allocations_by_key("flag") == {"challenger": 30, "social": 5}
    assert not any(c in admin.calls for c in ("create_option", "update_option", "delete_option"))


def test_stops_on_first_failure_and_reports_progress() -> None:
    admin = FakeAdmin()
    admin.fail_on["create_option"] = FlagsmithAdminError("boom", status_code=500)
    _plan, result, _ = sync(admin, weights={"challenger": 20})
    assert not result.ok
    assert [c.kind for c in result.applied] == ["create_feature"]
    assert result.failed is not None and result.failed.kind == "create_option"
    assert "boom" in str(result.error)
    assert admin.calls.count("create_option") == 1  # never continued past the failure
    assert "update_environment_state" not in admin.calls


def test_blocked_plan_cannot_be_applied() -> None:
    admin = FakeAdmin()
    feature = admin.seed_feature(options=(("challenger", "challenger", 0),))
    admin.seed_experiment(feature, "running")
    with pytest.raises(PlanBlockedError):
        sync(admin)  # needs the social option -> blocked
    assert "create_option" not in admin.calls


def test_blocked_by_experiment_in_another_environment() -> None:
    admin = FakeAdmin(environment_keys=(ENV, "other"))
    feature = admin.seed_feature(options=(("challenger", "challenger", 0), ("social", "social", 0)))
    admin.seed_experiment(feature, "paused", environment_key="other")
    desired = build_desired_state(
        settings(),
        FakeRegistryReader(REGISTRY),
        weights={"challenger": 5},
        prune=False,
        enable=False,
    )
    plan = plan_sync(desired, read_current_state(admin, 1, ENV, "flag"))
    assert not plan.is_blocked  # weights are per-environment
    assert read_current_state(admin, 1, ENV, "flag").experiments[0].environment_key == "other"


def test_completed_experiments_are_ignored_when_reading_state() -> None:
    admin = FakeAdmin()
    feature = admin.seed_feature(options=(("challenger", "challenger", 0), ("social", "social", 0)))
    admin.seed_experiment(feature, "completed")
    assert read_current_state(admin, 1, ENV, "flag").experiments == ()


def test_read_current_state_without_feature() -> None:
    state = read_current_state(FakeAdmin(), 1, ENV, "flag")
    assert state.feature is None and state.env_state is None


def test_read_current_state_rejects_foreign_project() -> None:
    admin = FakeAdmin(project_id=9)
    with pytest.raises(FlagsmithAdminError, match="belongs to project 9"):
        read_current_state(admin, 1, ENV, "flag")


def test_read_current_state_unknown_environment() -> None:
    with pytest.raises(FlagsmithNotFoundError):
        read_current_state(FakeAdmin(), 1, "nope", "flag")


def test_executor_errors_when_option_disappears() -> None:
    admin = FakeAdmin()
    admin.seed_feature(options=((None, "challenger", 0), ("social", "social", 0)))
    desired = build_desired_state(
        settings(), FakeRegistryReader(REGISTRY), weights={}, prune=False, enable=False
    )
    plan = plan_sync(desired, read_current_state(admin, 1, ENV, "flag"))
    admin.features[admin.feature_by_name("flag").id] = admin.feature_by_name("flag").__class__(
        admin.feature_by_name("flag").id, "flag", "MULTIVARIATE", "champion", ()
    )
    result = SyncExecutor(admin, project_id=1, environment_key=ENV, feature_name="flag").apply(plan)
    assert not result.ok and "no longer exists" in str(result.error)


def test_executor_errors_when_feature_missing_for_option_changes() -> None:
    admin = FakeAdmin()
    executor = SyncExecutor(admin, project_id=1, environment_key=ENV, feature_name="flag")
    from mlflow_flagsmith.planning import Plan
    from mlflow_flagsmith.sync import CreateOption

    result = executor.apply(Plan(changes=(CreateOption("social"),)))
    assert not result.ok and "does not exist" in str(result.error)


@pytest.mark.parametrize(
    ("registry", "only", "message"),
    [
        ({"challenger": "2"}, None, "default alias 'champion'"),
        (REGISTRY, ["champion", "ghost"], r"\['ghost'\]"),
    ],
)
def test_load_desired_aliases_errors(
    registry: dict[str, str], only: list[str] | None, message: str
) -> None:
    with pytest.raises(AliasNotFoundError, match=message):
        load_desired_aliases(FakeRegistryReader(registry), "m", "champion", only)


def test_load_desired_aliases_filters() -> None:
    result = load_desired_aliases(
        FakeRegistryReader(REGISTRY), "m", "champion", ["champion", "social"]
    )
    assert result == {"champion": "1", "social": "3"}


def test_build_desired_state_requires_model_and_flag() -> None:
    with pytest.raises(ConfigurationError, match="MODEL_NAME"):
        build_desired_state(
            settings(model_name=None),
            FakeRegistryReader(REGISTRY),
            weights={},
            prune=False,
            enable=False,
        )
